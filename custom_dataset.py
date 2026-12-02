"""Prepare benchmark rounds from a user-supplied GSM8K-style JSONL file."""

import hashlib
import json
import logging
import os
import random
import re
import string
from array import array
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

ALPHABET = string.ascii_letters + string.digits
SUFFIX_BATCH_SIZE = 8


def _token_digest(ids):
    return hashlib.sha256(array("I", ids).tobytes()).hexdigest()


def _report_progress(stage, done, total, last):
    now = monotonic()
    if done == total or now - last >= 5:
        logging.info("%s: %d/%d", stage, done, total)
        return now
    return last


def _read_row(src, offset):
    src.seek(offset)
    return json.loads(src.readline())


def _tokenize_batch(tokenizer, texts, field, **kwargs):
    if getattr(tokenizer, "is_fast", False):
        return tokenizer(texts, add_special_tokens=False, **kwargs)[field]
    return [tokenizer(text, add_special_tokens=False, **kwargs)[field] for text in texts]


def _sample_tail(rng, vocabulary, length, separator):
    return separator + " ".join(rng.choices(vocabulary, k=length + 4))


def _validate_suffix(question, ids, length, prefix_len, prefix_digest, seen):
    if len(ids) != length or _token_digest(ids[:prefix_len]) != prefix_digest:
        return False
    digest = hashlib.sha256(question.encode("utf-8")).digest()
    if digest in seen:
        return False
    seen.add(digest)
    return True


def _retry_suffix(prefix, length, prefix_len, prefix_digest, first_tail, rng, vocabulary, tokenizer, seen):
    tail = first_tail
    for _ in range(32):
        # Resolve the suffix cut in context when tokenization changes at the join.
        candidate = prefix + tail
        offsets = tokenizer(candidate, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        if len(offsets) >= length:
            question = candidate[:offsets[length - 1][1]]
            ids = tokenizer.encode(question, add_special_tokens=False)
            if _validate_suffix(question, ids, length, prefix_len, prefix_digest, seen):
                return question
        separator = rng.choice(("", " ", "\n"))
        tail = _sample_tail(rng, vocabulary, length - prefix_len, separator)
    raise ValueError(f"无法为 {length} token 请求生成新的等长后缀，请检查 tokenizer 和输入长度")


def _build_layout(source, ratio, prefix_count, tokenizer):
    # Store byte positions, so at most one group's longest tokenizer output is retained.
    groups, rows, prefixes = {}, [], []
    with source.open("rb") as src:
        offset = 0
        for line_no, line in enumerate(src, 1):
            if not line.isspace():
                group = len(rows) % prefix_count
                groups.setdefault(group, []).append((len(rows), line_no, offset))
                rows.append(None)
            offset += len(line)
        if not rows:
            raise ValueError(f"数据集为空: {source}")
        logging.info("正在分析 %d 条输入、%d 个前缀组", len(rows), len(groups))
        last = monotonic()
        done = 0
        for group_rows in groups.values():
            longest = -1
            splits = {}
            for index, line_no, offset in group_rows:
                row = _read_row(src, offset)
                text = row["question"]
                tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
                length = len(tokens["input_ids"])
                split = int(length * ratio)
                if not 0 < split < length:
                    raise ValueError(f"{source}:{line_no}: 请求过短，无法按比例分成前缀和后缀")
                if length > longest:
                    longest, template_offset, template, encoding = length, offset, text, tokens
                prefix_index = splits.setdefault(split, len(prefixes) + len(splits))
                rows[index] = (offset, prefix_index, length)
                done += 1
                last = _report_progress("输入分词", done, len(rows), last)
            for split in splits:
                end = encoding["offset_mapping"][split - 1][1]
                target = encoding["input_ids"][:split]
                ids = tokenizer.encode(template[:end], add_special_tokens=False)
                while ids and ids != target[:len(ids)]:
                    end -= 1
                    ids = tokenizer.encode(template[:end], add_special_tokens=False)
                if not ids:
                    raise ValueError("无法在指定比例处保留有效的公共 token 前缀")
                prefixes.append((template_offset, end, len(ids), _token_digest(ids)))
    return rows, prefixes


def _fresh_layout(source, root, run_dir, ratio, prefix_count, tokenizer, source_digest):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return _build_layout(source, ratio, prefix_count, tokenizer)
    if source_digest is None:
        stat = source.stat()
        source_digest = (str(source), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
    identity = (2, source_digest, ratio, prefix_count,
                type(tokenizer).__name__, getattr(tokenizer, "name_or_path", ""),
                hashlib.sha256(backend.to_str().encode()).hexdigest())
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    cache = root / f"fresh-layout-{key}.json"
    if cache.is_file():
        with cache.open(encoding="utf-8") as f:
            layout = json.load(f)
        logging.info("复用前缀布局，跳过原始数据集分词: %s", cache)
        return layout
    layout = _build_layout(source, ratio, prefix_count, tokenizer)
    tmp = run_dir / "layout.tmp"
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(layout, f, separators=(",", ":"))
    os.replace(tmp, cache)
    logging.info("已缓存前缀布局: %s", cache)
    return layout


def prepare_fresh_suffix_rounds(source, output_dir, ratio, rounds, tokenizer, seed,
                                prefix_count=1, warmup_copies=0, source_digest=None):
    """Keep one common token prefix per group and generate a fresh token-length-matched tail."""
    if prefix_count < 1:
        raise ValueError("--prefix_num must be positive")
    source = Path(source).resolve()
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="fresh-suffix-", dir=root))
    rows, prefixes = _fresh_layout(source, root, run_dir, ratio, prefix_count, tokenizer, source_digest)
    warm_path = run_dir / "warm.jsonl"
    if warmup_copies:
        written = set()
        with source.open("rb") as src, warm_path.open("w", encoding="utf-8") as out:
            for prefix_index in dict.fromkeys(row[1] for row in rows):
                offset, end, _, _ = prefixes[prefix_index]
                prefix = _read_row(src, offset)["question"][:end]
                digest = hashlib.sha256(prefix.encode()).digest()
                if digest not in written:
                    written.add(digest)
                    entry = json.dumps({"question": prefix, "answer": "none"}, ensure_ascii=False)
                    out.write((entry + "\n") * warmup_copies)

    def measurements():
        # Sample with replacement; a warmup-only invocation never reads this corpus.
        logging.info("正在加载后缀生成语料")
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
            logging.info("开始生成本轮 %d 条完整新后缀", len(rows))
            last = monotonic()
            with source.open("rb") as src, path.open("w", encoding="utf-8") as out:
                for start in range(0, len(rows), SUFFIX_BATCH_SIZE):
                    batch, tails = [], []
                    for offset, prefix_index, length in rows[start:start + SUFFIX_BATCH_SIZE]:
                        row = _read_row(src, offset)
                        row.pop("prefix_marker_span", None)
                        template_offset, end, prefix_len, prefix_digest = prefixes[prefix_index]
                        template = row if offset == template_offset else _read_row(src, template_offset)
                        prefix = template["question"][:end]
                        batch.append((row, prefix, length, prefix_len, prefix_digest))
                        separator = "" if prefix[-1].isspace() else " "
                        tails.append(_sample_tail(rng, vocabulary, length - prefix_len, separator))

                    tail_offsets = _tokenize_batch(tokenizer, tails, "offset_mapping", return_offsets_mapping=True)
                    questions = []
                    for (_, prefix, length, prefix_len, _), tail, offsets in zip(batch, tails, tail_offsets):
                        tail_len = length - prefix_len
                        cut = tail
                        if len(offsets) >= tail_len:
                            cut = tail[:offsets[tail_len - 1][1]]
                        questions.append(prefix + cut)

                    token_rows = _tokenize_batch(tokenizer, questions, "input_ids")
                    for request, tail, question, ids in zip(batch, tails, questions, token_rows):
                        row, prefix, length, prefix_len, prefix_digest = request
                        if not _validate_suffix(question, ids, length, prefix_len, prefix_digest, seen):
                            question = _retry_suffix(prefix, length, prefix_len, prefix_digest, tail,
                                                     rng, vocabulary, tokenizer, seen)
                        out.write(json.dumps(dict(row, question=question), ensure_ascii=False) + "\n")
                    last = _report_progress("正式请求已生成", start + len(batch), len(rows), last)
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
