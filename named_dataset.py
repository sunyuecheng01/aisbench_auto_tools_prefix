"""Bind a benchmark dataset name to its content and prefix configuration."""

import hashlib
import json
import logging
import re
from pathlib import Path
from tempfile import TemporaryDirectory


def dataset_directory(root, name):
    if not name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("--nic_name 需要 1–64 个字母、数字、短横线或下划线，并以字母或数字开头")
    return Path(root).resolve() / "named-datasets" / f"dataset-{name}"


def read_binding(directory):
    try:
        return json.loads((directory / "dataset.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def bind_dataset(directory, name, source, ratio, prefix_count):
    binding = read_binding(directory)
    source = Path(source).resolve(strict=True)
    if source.name.startswith("prefix-GSM8K-"):
        raise ValueError("请绑定全量 GSM8K JSONL，prefix-GSM8K 文件只含预热前缀")
    logging.info("校验数据集 %s 的 SHA-256: %s", name, source)
    hasher = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    current = {
        "name": name, "source": str(source), "sha256": hasher.hexdigest(),
        "repeat_rate": ratio, "prefix_num": prefix_count,
    }
    directory.mkdir(parents=True, exist_ok=True)
    if binding is None:
        with TemporaryDirectory(dir=directory) as temp:
            pending = Path(temp) / "dataset.json"
            pending.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            try:
                (directory / "dataset.json").hardlink_to(pending)
            except FileExistsError:
                binding = read_binding(directory)
    if binding is not None and current != binding:
        raise ValueError(
            f"--nic_name {name!r} 已绑定 {binding['source']}，"
            f"repeat_rate={binding['repeat_rate']}，prefix_num={binding['prefix_num']}。"
            "数据集路径、内容或前缀配置不一致，变更时请使用新的 --nic_name。"
        )
    return current
