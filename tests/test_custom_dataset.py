import json
from pathlib import Path
import tempfile
import unittest

from custom_dataset import prepare_custom_rounds, prepare_fresh_suffix_rounds


class CustomDatasetTest(unittest.TestCase):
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
