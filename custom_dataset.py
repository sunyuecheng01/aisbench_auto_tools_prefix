"""Prepare benchmark rounds from a user-supplied GSM8K-style JSONL file."""

import hashlib
import json
import random
import re
import string
from pathlib import Path
from tempfile import mkdtemp

ALPHABET = string.ascii_letters + string.digits


def prepare_fresh_suffix_rounds(source, output_dir, ratio, rounds, tokenizer, seed,
                                prefix_count=1, warmup_copies=0):
    """Keep one common token prefix per group and generate a fresh token-length-matched tail."""
    if prefix_count < 1:
        raise ValueError("--prefix_num must be positive")
    rows = []
    # Equal-length requests in a group share one prefix. Shorter requests use its leading tokens.
    templates = {}
    with Path(source).open(encoding="utf-8-sig") as src:
        for line_no, line in enumerate(src, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.pop("question")
            row.pop("prefix_marker_span", None)
            tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            length = len(tokens["input_ids"])
            split = int(length * ratio)
            if not 0 < split < length:
                raise ValueError(f"{source}:{line_no}: 请求过短，无法按比例分成前缀和后缀")
            group = len(rows) % prefix_count
            if group not in templates or length > len(templates[group][1]["input_ids"]):
                templates[group] = (text, tokens)
            rows.append((row, group, length, split))
    if not rows:
        raise ValueError(f"数据集为空: {source}")

    prefixes = {}
    for _, group, _, split in rows:
        key = (group, split)
        if key in prefixes:
            continue
        text, tokens = templates[group]
        target = tokens["input_ids"][:split]
        # Cutting through a multi-token Unicode character can require backing up a token.
        end = tokens["offset_mapping"][split - 1][1]
        prefix = text[:end]
        ids = tokenizer.encode(prefix, add_special_tokens=False)
        while ids and ids != target[:len(ids)]:
            prefix = prefix[:-1]
            ids = tokenizer.encode(prefix, add_special_tokens=False)
        if not ids:
            raise ValueError("无法在指定比例处保留有效的公共 token 前缀")
        prefixes[key] = (prefix, ids)

    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="fresh-suffix-", dir=root))
    warm_path = run_dir / "warm.jsonl"
    if warmup_copies:
        with warm_path.open("w", encoding="utf-8") as out:
            for prefix in dict.fromkeys(text for text, _ in prefixes.values()):
                entry = json.dumps({"question": prefix, "answer": "none"}, ensure_ascii=False)
                out.write((entry + "\n") * warmup_copies)

    def measurements():
        # Sample with replacement; a warmup-only invocation never reads this corpus.
        words = set()
        with Path(__file__).with_name("GSM8K.jsonl").open(encoding="utf-8") as corpus:
            for line in corpus:
                if line.strip():
                    words.update(re.findall(r"[A-Za-z]+", json.loads(line)["question"]))
        vocabulary = sorted(words)
        rng = random.Random(seed)
        seen = set()
        path = run_dir / "measurement.jsonl"
        for _ in range(rounds):
            with path.open("w", encoding="utf-8") as out:
                for row, group, length, split in rows:
                    prefix, prefix_ids = prefixes[group, split]
                    for attempt in range(32):
                        words_needed = length - len(prefix_ids) + 4
                        separator = "" if prefix[-1].isspace() else " "
                        if attempt:
                            separator = rng.choice(("", " ", "\n"))
                        candidate = prefix + separator + " ".join(rng.choices(vocabulary, k=words_needed))
                        tokens = tokenizer(candidate, add_special_tokens=False, return_offsets_mapping=True)
                        ids = tokens["input_ids"]
                        if len(ids) < length or ids[:len(prefix_ids)] != prefix_ids:
                            continue
                        question = candidate[:tokens["offset_mapping"][length - 1][1]]
                        if tokenizer.encode(question, add_special_tokens=False) != ids[:length]:
                            continue
                        digest = hashlib.sha256(question.encode("utf-8")).digest()
                        if digest not in seen:
                            seen.add(digest)
                            break
                    else:
                        raise ValueError(f"无法为 {length} token 请求生成新的等长后缀，请检查 tokenizer 和输入长度")
                    out.write(json.dumps(dict(row, question=question), ensure_ascii=False) + "\n")
            yield str(path)

    return str(warm_path) if warmup_copies else "", measurements()


def _marker_span(row, tokenizer, ratio):
    question = row["question"]
    if not isinstance(question, str):
        raise ValueError("question 必须是字符串")
    if "prefix_marker_span" in row:
        start, end = row["prefix_marker_span"]
        if not (type(start) is int and type(end) is int and 0 <= start < end <= len(question)):
            raise ValueError("prefix_marker_span 必须是有效的字符区间 [start, end)")
        return start, end

    offsets = tokenizer(question, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    if not offsets:
        raise ValueError("question 没有可定位的 token")
    start = offsets[int(len(offsets) * ratio)][0]
    if start + 3 > len(question):
        raise ValueError("前缀边界之后不足三个字符，请检查 --repeat_rate 或提供 prefix_marker_span")
    return start, start + 3


def prepare_custom_rounds(source, output_dir, ratio, rounds, tokenizer_loader, seed, warmup_copies=0):
    """Resolve marker boundaries once. Materialize only the current measurement file."""
    source = Path(source)
    output_dir = Path(output_dir).resolve()
    rows = []
    used_by_prefix = {}
    tokenizer = None
    with source.open(encoding="utf-8-sig") as src:
        for line_no, line in enumerate(src, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if "prefix_marker_span" not in row and tokenizer is None:
                    tokenizer = tokenizer_loader()
                start, end = _marker_span(row, tokenizer, ratio)
            except (ValueError, TypeError, KeyError, NotImplementedError) as exc:
                raise ValueError(f"{source}:{line_no}: {exc}") from exc
            question = row["question"]
            prefix = question[:start]
            used = used_by_prefix.setdefault(prefix, set())
            original = question[start:end]
            if len(original) == 3 and all(c in ALPHABET for c in original):
                used.add(original)
            rows.append((row, start, end, used))
    if not rows:
        raise ValueError(f"数据集为空: {source}")

    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="custom-prefix-", dir=output_dir))
    warm_path = run_dir / "warm.jsonl"
    if warmup_copies:
        with warm_path.open("w", encoding="utf-8") as out:
            for prefix in used_by_prefix:
                entry = json.dumps({"question": prefix, "answer": "none"}, ensure_ascii=False)
                out.write((entry + "\n") * warmup_copies)

    def measurements():
        rng = random.Random(seed)
        path = run_dir / "measurement.jsonl"
        for _ in range(rounds):
            with path.open("w", encoding="utf-8") as out:
                for row, start, end, used in rows:
                    if len(used) >= len(ALPHABET) ** 3:
                        raise ValueError("同一前缀下的三字符标记已用尽")
                    marker = "".join(rng.choices(ALPHABET, k=3))
                    while marker in used:
                        marker = "".join(rng.choices(ALPHABET, k=3))
                    used.add(marker)
                    question = row["question"]
                    updated = dict(row, question=question[:start] + marker + question[end:])
                    updated["prefix_marker_span"] = [start, start + len(marker)]
                    out.write(json.dumps(updated, ensure_ascii=False) + "\n")
            yield str(path)

    return str(warm_path) if warmup_copies else "", measurements()
