"""生成"自然多会话"混合数据集：回访会话请求(90% 命中) + 新会话请求(0% 命中)。

场景画像（模拟真实多轮对话流量，无共享前缀）：
  热行 = 某会话的完整历史(输入的 90%) + 3 随机隔离 token + 新一轮内容(10%)
         会话取自 prefix_num 个【互不相同】的前缀（各自独立的对话历史/文档）
  冷行 = 全新会话首条请求（整条唯一文本，去重），0% 命中
  按 seed 随机交错 → 第二轮综合命中率 = hot_num × repeat_rate / (hot_num + cold_num)

会话热度分布:
  uniform  每个会话回访概率相同（默认；稳定 50% 的验收模式）
  zipf     头部会话更热、长尾稀疏（真实流量画像；叠加 DRAM 打爆时长尾会被
           LRU 淘汰——命中随时间演化，用于观测淘汰策略对热/冷会话的区分能力）

默认参数(hot:cold=5:4, L=8320, repeat_rate=0.9)综合命中率恰为 50.0%。

用法:
  python3 mix_dataset.py --input_len 8320 --hot_num 500 --cold_num 400 \
      --prefix_num 16 --session_dist uniform --seed 7

产物:
  <DATASET_PATH>/mixed_50pct.jsonl     第二轮重放用
  <DATASET_PATH>/warm_prefixes.jsonl   第一轮预埋用（每会话前缀 dp 份）

注意:
  - input_len 取 320 的倍数（repeat_rate=0.9 时前缀长为 32 的倍数，块对齐零损耗）
  - 每个会话前缀消耗 1 条语料池记录(picked_ids.txt)；冷行不消耗
  - 只生成数据，不发送任何请求
"""
import argparse
import json
import os
import random

from config import DATASET_PATH, MODEL_PATH
from generate_dataset import create_dataset, generate_unique_tokens


def zipf_sessions(rng, n, p, s):
    """有放回 Zipf 采样：会话 i(0 起) 的权重为 1/(i+1)^s"""
    cum, acc = [], 0.0
    for i in range(p):
        acc += 1.0 / ((i + 1) ** s)
        cum.append(acc)
    out = []
    for _ in range(n):
        r = rng.random() * acc
        lo, hi = 0, p - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cum[mid] < r:
                lo = mid + 1
            else:
                hi = mid
        out.append(lo)
    return out


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for q in rows:
            f.write(json.dumps({"question": q, "answer": "none"}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_len", type=int, default=8320,
                    help="单条输入 token 长度；repeat_rate=0.9 时取 320 的倍数保证块对齐")
    ap.add_argument("--hot_num", type=int, default=500, help="回访会话请求数(90% 命中)")
    ap.add_argument("--cold_num", type=int, default=400, help="新会话请求数(0% 命中)")
    ap.add_argument("--repeat_rate", type=float, default=0.9, help="热行会话历史占比")
    ap.add_argument("--prefix_num", type=int, default=16,
                    help="会话(互异前缀)个数；约束: prefix_num×前缀长×B ≤ 20%%×DRAM容量")
    ap.add_argument("--session_dist", choices=("uniform", "zipf"), default="uniform",
                    help="会话热度分布: uniform=回访均匀(稳定50%), zipf=头部热长尾稀疏(观测型)")
    ap.add_argument("--zipf_exp", type=float, default=1.0, help="zipf 指数 s(越大头部越集中)")
    ap.add_argument("--dp", type=int, default=1, help="预埋文件每会话前缀 dp 份")
    ap.add_argument("--seed", type=int, default=7, help="会话分配与交错顺序随机种子(可复现)")
    ap.add_argument("--out", default=None, help="混合集输出路径, 默认 DATASET_PATH/mixed_50pct.jsonl")
    args = ap.parse_args()

    os.makedirs(DATASET_PATH, exist_ok=True)
    prefix_len = int(args.input_len * args.repeat_rate)
    suffix_len = args.input_len - prefix_len - 3
    if suffix_len < 1:
        raise SystemExit("repeat_rate 过大，后缀长度不足")

    # 1) 会话前缀池：互不相同的会话历史，从未用语料中选取
    prefix_pool = create_dataset(MODEL_PATH, prefix_len, args.prefix_num, 1)
    if not prefix_pool:
        raise SystemExit("会话前缀生成失败(语料池耗尽?)：--reset_corpus 后重试")

    # 2) 每行 3 个隔离随机 token + 后缀池
    uniq = generate_unique_tokens(MODEL_PATH, args.seed, 3, args.hot_num)
    suffix_pool = create_dataset(MODEL_PATH, suffix_len, args.hot_num, 0)
    if not suffix_pool or len(uniq) < args.hot_num:
        raise SystemExit("热行原料(隔离token/后缀)生成失败")

    # 3) 会话分配 + 拼接热行（拼接方式与 generate_dataset.py 完全一致: 纯文本串接）
    rng = random.Random(args.seed)
    if args.session_dist == "zipf":
        sessions = zipf_sessions(rng, args.hot_num, len(prefix_pool), args.zipf_exp)
    else:
        sessions = [rng.randrange(len(prefix_pool)) for _ in range(args.hot_num)]
    hot_rows = [prefix_pool[sessions[i]] + uniq[i] + suffix_pool[i] for i in range(args.hot_num)]

    # 4) 冷行：唯一整条文本（重复行会自我命中，必须去重）
    cold_pool = create_dataset(MODEL_PATH, args.input_len, args.cold_num * 3, 0) or []
    hot_set = set(hot_rows)
    cold_rows, seen = [], set()
    for text in cold_pool:
        if text in seen or text in hot_set:
            continue
        seen.add(text)
        cold_rows.append(text)
        if len(cold_rows) == args.cold_num:
            break
    if len(cold_rows) < args.cold_num:
        raise SystemExit(f"唯一冷行不足 {len(cold_rows)}/{args.cold_num}，"
                         f"语料池最多约 1319 条唯一文本，请减小 cold_num")

    # 5) 预埋文件：每会话前缀 dp 份（第一轮发送，把全部会话历史写入缓存）
    warm_rows = []
    for p in prefix_pool:
        warm_rows.extend([p] * args.dp)

    # 6) 随机交错（seed 固定可复现）
    rows = hot_rows + cold_rows
    rng.shuffle(rows)

    out = args.out or os.path.join(DATASET_PATH, "mixed_50pct.jsonl")
    warm = os.path.join(DATASET_PATH, "warm_prefixes.jsonl")
    write_jsonl(out, rows)
    write_jsonl(warm, warm_rows)

    # 7) 统计与预期
    cnt = [0] * len(prefix_pool)
    for s in sessions:
        cnt[s] += 1
    top5 = sorted(cnt, reverse=True)[:5]
    expected = len(hot_rows) * prefix_len / (len(rows) * args.input_len)
    print(f"[完成] 会话数 {len(prefix_pool)}；热行 {len(hot_rows)} 条"
          f"(每条命中 {prefix_len}/{args.input_len} = {args.repeat_rate:.0%})")
    print(f"[完成] 会话回访次数 top5 = {top5}，最少 {min(cnt)} 次({args.session_dist} 分布)")
    print(f"[完成] 冷行 {len(cold_rows)} 条(0% 命中)")
    print(f"[完成] 混合数据集: {out}(共 {len(rows)} 行, seed={args.seed})")
    print(f"[完成] 第一轮预埋文件: {warm}({len(warm_rows)} 行 = 会话数×dp)")
    print(f"[预期] 第二轮综合命中率 = {len(hot_rows)}x{prefix_len} / "
          f"({len(rows)}x{args.input_len}) = {expected:.2%}")


if __name__ == "__main__":
    main()
