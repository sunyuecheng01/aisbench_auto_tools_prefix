import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from custom_dataset import prepare_custom_rounds, prepare_fresh_suffix_rounds
from named_dataset import bind_dataset, dataset_directory, read_binding


class CustomDatasetTest(unittest.TestCase):
    def test_named_dataset_rejects_overwritten_input_and_keeps_names_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "requests.jsonl"
            source.write_text('{"question":"abcdefgh"}', encoding="utf-8")
            original_stat = source.stat()
            first_dir = dataset_directory(tmp, "v1")
            first = bind_dataset(first_dir, "v1", source, 0.5, 2)
            self.assertEqual(read_binding(first_dir), first)
            self.assertEqual(bind_dataset(first_dir, "v1", source, 0.5, 2), first)
            with self.assertRaisesRegex(ValueError, "prefix_num=2"):
                bind_dataset(first_dir, "v1", source, 0.5, 1)
            source.write_text('{"question":"ABCDEFGH"}', encoding="utf-8")
            os.utime(source, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
            with self.assertRaisesRegex(ValueError, "新的 --nic_name"):
                bind_dataset(first_dir, "v1", source, 0.5, 2)
            second = bind_dataset(dataset_directory(tmp, "v2"), "v2", source, 0.5, 2)
            self.assertNotEqual(first["sha256"], second["sha256"])
            self.assertEqual(read_binding(first_dir), first)

    def test_layout_cache_skips_source_tokenization_and_tracks_inputs(self):
        class Tokenizer:
            name_or_path = "demo"
            is_fast = True

            def __init__(self, vocab):
                self.backend_tokenizer = self
                self.vocab = vocab
                self.batch_calls = []

            def to_str(self):
                return self.vocab

            def encode(self, text, **kwargs):
                return list(map(ord, text))

            def __call__(self, text, **kwargs):
                if isinstance(text, list):
                    self.batch_calls.append((len(text), kwargs.get("return_offsets_mapping", False)))
                    encodings = [self(item, **kwargs) for item in text]
                    return {key: [item[key] for item in encodings] for key in encodings[0]}
                return {"input_ids": self.encode(text), "offset_mapping": [(i, i+1) for i in range(len(text))]}

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp, "source.jsonl")
            src.write_text('\n'.join(json.dumps({"question": q, "id": i}) for i, q in
                                     enumerate(["x" * 32, "y" * 40, "z" * 48, "w" * 32])), encoding="utf-8")
            def prepare(ratio=0.5, groups=2, vocab="one", tokenizer=None):
                return prepare_fresh_suffix_rounds(src, tmp, ratio, 1, tokenizer or Tokenizer(vocab), 42, groups, 1)

            tokenizer = Tokenizer("one")
            warm, first = prepare(tokenizer=tokenizer)
            expected = Path(next(first)).read_bytes()
            self.assertEqual(tokenizer.batch_calls, [(4, True), (4, False)])
            with patch("custom_dataset._build_layout", side_effect=AssertionError("re-tokenized input")):
                warm_cached, second = prepare()
                self.assertEqual(Path(warm_cached).read_bytes(), Path(warm).read_bytes())
                self.assertEqual(Path(next(second)).read_bytes(), expected)
            prepare(ratio=0.75)
            prepare(groups=1)
            prepare(vocab="two")
            with src.open("a", encoding="utf-8") as f:
                f.write('\n{"question":"another input"}\n')
            prepare()
            self.assertEqual(len(list(Path(tmp).glob("fresh-layout-*.json"))), 5)

    def test_independent_invocations_warm_once_and_replace_complete_suffixes(self):
        class CharacterTokenizer:
            def encode(self, text, **kwargs):
                return list(map(ord, text))

            def __call__(self, text, **kwargs):
                return {"input_ids": self.encode(text),
                        "offset_mapping": [(i, i + 1) for i in range(len(text))]}

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp, "inputs.jsonl")
            questions = ["A" * 64, "B" * 64, "C" * 32]
            src.write_text("\n".join(json.dumps({"question": q, "id": i}) for i, q in enumerate(questions)),
                           encoding="utf-8")
            def prepare(seed, copies):
                return prepare_fresh_suffix_rounds(src, tmp, 0.5, 1, CharacterTokenizer(), seed,
                                                   warmup_copies=copies)

            warm, _ = prepare(0, 2)
            warm_rows = [json.loads(line)["question"] for line in Path(warm).read_text().splitlines()]
            self.assertEqual(warm_rows, ["A" * 32] * 2 + ["A" * 16] * 2)
            observed = set()
            for seed in (20, 21):
                warm, datasets = prepare(seed, 0)
                self.assertEqual(warm, "")
                rows = [json.loads(line) for line in Path(next(datasets)).read_text().splitlines()]
                for i, row in enumerate(rows):
                    text = row["question"]
                    n = len(questions[i])
                    self.assertEqual((row["id"], len(text), text[:n // 2]), (i, n, "A" * (n // 2)))
                    suffix = text[n // 2:]
                    self.assertNotIn(suffix, observed)
                    self.assertNotEqual(suffix[3:], questions[i][n // 2 + 3:])
                    observed.add(suffix)

    def test_ratio_and_explicit_span_preserve_both_sides_across_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp, "source.jsonl")
            records = [
                {"question": "公共前缀ABC后文", "answer": "A", "id": 1},
                {"question": "公共前缀old-marker后文", "answer": "B", "prefix_marker_span": [4, 14]},
            ]
            src.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
            original = src.read_bytes()
            def tokenize(text, **kwargs):
                # Four tokens; the third starts at character 4, not character 2.
                return {"offset_mapping": [(0, 2), (2, 4), (4, 7), (7, 9)]}

            warm, paths = prepare_custom_rounds(src, tmp, 0.5, 4, lambda: tokenize, 42, 2)
            self.assertEqual([json.loads(line)["question"] for line in
                              Path(warm).read_text(encoding="utf-8").splitlines()], ["公共前缀"] * 2)
            used = {"ABC"}
            for path in paths:
                rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
                self.assertEqual([row["answer"] for row in rows], ["A", "B"])
                self.assertEqual(rows[0]["id"], 1)
                for row in rows:
                    self.assertEqual(row["prefix_marker_span"], [4, 7])
                    question = row["question"]
                    self.assertEqual((question[:4], question[7:]), ("公共前缀", "后文"))
                    self.assertRegex(question[4:7], r"^[A-Za-z0-9]{3}$")
                    self.assertNotIn(question[4:7], used)
                    used.add(question[4:7])
            self.assertEqual(len(used), 9)
            self.assertEqual(src.read_bytes(), original)

    def test_short_marker_reports_source_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp, "short.jsonl")
            src.write_text('\n{"question":"abc"}\n', encoding="utf-8")
            def tokenize(text, **kwargs):
                return {"offset_mapping": [(0, 1), (1, 2), (2, 3)]}
            with self.assertRaisesRegex(ValueError, r"short.jsonl:2:"):
                prepare_custom_rounds(src, tmp, 0.9, 1, lambda: tokenize, None)
