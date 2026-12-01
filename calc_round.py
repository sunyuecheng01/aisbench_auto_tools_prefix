"""计算一轮重放前后的 prefix cache 指标差值（口径与 cal_prefix_hit_rate.py 一致）。

用法:
  python3 calc_round.py before.prom after.prom

输入为测试前后各保存一份的 /metrics 原始文本（curl -s .../metrics > before.prom）。
输出：engine 本地命中 / external 外部缓存命中两列的计数器增量与命中率。
"""
import sys


def totals(path, metric):
    """按行累加，先判 external 再判 engine，避免 external 指标被 engine 关键字子串误匹配。"""
    engine, external = 0.0, 0.0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "model_name" not in line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                value = float(parts[-1])
            except ValueError:
                continue
            if f"external_prefix_cache_{metric}" in line:
                external += value
            elif f"vllm:prefix_cache_{metric}" in line:
                engine += value
    return engine, external


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    before, after = sys.argv[1], sys.argv[2]

    eng_q0, ext_q0 = totals(before, "queries")
    eng_q1, ext_q1 = totals(after, "queries")
    eng_h0, ext_h0 = totals(before, "hits")
    eng_h1, ext_h1 = totals(after, "hits")

    d = {
        "engine_queries": eng_q1 - eng_q0,
        "engine_hits": eng_h1 - eng_h0,
        "external_queries": ext_q1 - ext_q0,
        "external_hits": ext_h1 - ext_h0,
    }
    for name, value in d.items():
        print(f"{name:20s} {value:>12.0f}")
    if d["engine_queries"] > 0:
        print(f"engine_hit_rate      {d['engine_hits'] / d['engine_queries']:>11.2%}")
    if d["external_queries"] > 0:
        print(f"external_hit_rate    {d['external_hits'] / d['external_queries']:>11.2%}")
    if d["engine_queries"] > 0:
        print(f"avoid_recompute      {(d['engine_hits'] + d['external_hits']) / d['engine_queries']:>11.2%}"
              f"   (近似: 本轮查询 token 中免于重算的比例)")


if __name__ == "__main__":
    main()
