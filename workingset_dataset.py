"""生成"固定唯一工作集 + K 轮随机重排"数据集，用于 A/B 对比缓存框架稳态命中率。

R 条互不相同请求构成工作集（唯一 KV 总量 W = R × input_len × KV字节每token）；
round_0.jsonl 为预热/基线轮（全量首算、写满缓存），round_1..K 为测量轮
（每轮对同一工作集做种子固定的随机重排，两框架必须使用同一批文件、同序执行）。

用法:
  python3 workingset_dataset.py --input_len 4096 --req_num 320 --rounds 6 --seed 11 --case w2c

产物:
  <DATASET_PATH>/ws_<case>/round_0.jsonl ... round_{K-1}.jsonl

测量轮随机方式(--order):
  sample        每轮有放回随机抽取 R 条(iid)——纯 LRU 稳态命中 ≈ φ = 有效容量/W(主判据模式)
  permutation   每轮随机重排、每条恰好一次——对 LRU 苛刻: 命中只挤在轮首 φ·R 个位置,
                h ≈ φ + (1−φ)·ln(1−φ)(如 W=2C 时 ≈11% 而非 42%)

注意:
  - 行内容必须唯一（重复行会自我命中，污染稳态命中率），脚本已去重
  - 语料池唯一文本上限约 1319 条：R 过大时增大 --input_len 以减少所需条数
  - 只生成数据，不发送任何请求；冷行不消耗 picked_ids.txt
"""
import argparse
import json
import os
import random

from config import DATASET_PATH, MODEL_PATH
from generate_dataset import create_dataset


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for q in rows:
            f.write(json.dumps({"question": q, "answer": "none"}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_len", type=int, default=4096, help="单条输入 token 长度")
    ap.add_argument("--req_num", type=int, default=320,
                    help="工作集请求数 R；唯一 KV 总量 W = R×input_len×B")
    ap.add_argument("--rounds", type=int, default=6, help="总轮数(含 round_0 预热轮)")
    ap.add_argument("--seed", type=int, default=11, help="各轮重排的随机种子(可复现)")
    ap.add_argument("--case", default="w2c", help="容量梯度标识，仅用于输出目录名")
    ap.add_argument("--order", choices=("sample", "permutation"), default="sample",
                    help="测量轮随机方式: sample=有放回随机抽取(iid, 命中≈C/W); "
                         "permutation=每轮随机重排(每条恰好一次, 命中≈φ+(1−φ)ln(1−φ), 对 LRU 更苛刻)")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(DATASET_PATH, f"ws_{args.case}")
    os.makedirs(out_dir, exist_ok=True)

    # 唯一工作集：随机语料填充到 input_len 后去重
    pool_size = min(1319, max(args.req_num * 2, args.req_num + 64))
    pool = create_dataset(MODEL_PATH, args.input_len, pool_size, 0)
    if not pool:
        raise SystemExit("语料生成失败：检查 GSM8K.jsonl 与 tokenizer 路径")
    rows, seen = [], set()
    for text in pool:
        if text in seen:
            continue
        seen.add(text)
        rows.append(text)
        if len(rows) == args.req_num:
            break
    if len(rows) < args.req_num:
        raise SystemExit(f"唯一请求不足 {len(rows)}/{args.req_num}："
                         f"增大 --input_len 减少所需条数，或减小 --req_num")

    rng = random.Random(args.seed)
    for r in range(args.rounds):
        if r == 0:
            order = list(rows)  # round_0 预热：工作集全量首算（基础序）
        elif args.order == "permutation":
            order = list(rows)
            rng.shuffle(order)  # 每轮随机重排：每条恰好出现一次
        else:
            order = [rng.choice(rows) for _ in range(len(rows))]  # iid 有放回抽样
        write_jsonl(os.path.join(out_dir, f"round_{r}.jsonl"), order)

    print(f"[完成] 工作集 {len(rows)} 条 × {args.input_len} tok，目录: {out_dir}")
    print(f"[完成] 共 {args.rounds} 轮文件（round_0=预热，round_1..{args.rounds - 1}=测量轮，"
          f"seed={args.seed}，order={args.order}）")
    print(f"[提示] 唯一 KV 总量 W = {len(rows)} × {args.input_len} × B；"
          f"按 W/C 对照 DRAM 容量确认梯度档位（如 W=2C → 纯 LRU 稳态命中理论上限 ≈ 50%）")


if __name__ == "__main__":
    main()
