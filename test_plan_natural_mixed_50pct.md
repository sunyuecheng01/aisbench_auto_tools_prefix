# 测试方案：自然多会话场景——多前缀混合命中，综合 50%

> 目标：**不用共享前缀**的自然流量画像。回访会话请求（各自命中所属会话历史的 90%）
> + 新会话请求（0% 命中），随机交错，第二轮综合命中率 ≈ 50%。
> 使用升级版 [mix_dataset.py](mix_dataset.py)（v2：多会话 + Zipf 热度），发压仍用 `aisbench_test.py`。
> 前序方案：[混合 90/0 方案（共享前缀版）](test_plan_mixed_random_50pct.md)、
> [DRAM 打爆方案](test_plan_dram_overflow_50pct.md)。

---

## 0. 结论速览

```bash
# ① 生成（不发请求）：16 个互异会话前缀，热:冷 = 5:4，随机交错
python3 mix_dataset.py --input_len 8320 --hot_num 500 --cold_num 400 \
    --prefix_num 16 --session_dist uniform --seed 7

# ② 第一轮：预埋全部 16 个会话历史（warm_prefixes.jsonl = 会话数×dp 行）
python3 aisbench_test.py --dataset <DATASET_PATH>/warm_prefixes.jsonl \
    --output_len 1 --concurrency 16 --request_rate 0
curl -s http://{ip}:{port}/metrics | grep -E "prefix_cache_(hits|queries)"   # 记基线

# ③ 第二轮：自然混合重放 → 收尾再 curl 一次
python3 aisbench_test.py --dataset <DATASET_PATH>/mixed_50pct.jsonl \
    --output_len 1 --concurrency 32 --request_rate 0
# 命中率 = Δhits / Δqueries ≈ 50%
```

---

## 1. 自然场景画像

模拟真实多轮对话服务的流量构成：

| 流量成分 | 占比 | 行为 | 命中 |
| --- | --- | --- | --- |
| 回访会话请求 | 56%（500 条） | 携带所属会话的完整历史（输入的 90%）+ 新一轮内容（10%） | 命中该会话历史 **90%** |
| 新会话首条请求 | 44%（400 条） | 全新整条文本（生成后去重） | **0%** |

```
综合命中率 = 5/9 × 90% + 4/9 × 0% = 50.0%（精确：500×7488 / 900×8320）
```

**与共享前缀版的本质区别**：

| | 共享前缀版（上一方案） | 自然多会话版（本方案） |
| --- | --- | --- |
| 命中来源 | 1 条人工大前缀，所有热行命中同一条 | **16 条互异会话历史**，命中分散在各自会话上 |
| LRU 保护机制 | 每条请求都刷新同一前缀（极强保护） | 每条回访请求刷新**所属**会话前缀（间歇性保护） |
| 真实感 | 人工构造 | 接近真实"多用户多会话+新会话流入"画像 |
| 50% 精确性约束 | 几乎无条件成立 | 需满足会话前缀驻留条件（§4） |

**自然性来源**（全部 seed 可复现）：
- 会话间请求**随机交错**（`--seed` 控制 shuffle）；
- 16 个会话热度可选 **uniform**（回访均匀，验收型）或 **zipf**（头部热/长尾稀疏，观测型，`--zipf_exp` 控制集中度）；
- 每条热行 3 个隔离随机 token + 随机语料后缀；冷行随机语料去重。

生成脚本打屏输出会话回访次数统计（如 zipf top5 = 167/67/55/30/28，最少 6），
可直观确认热度画像符合预期。

> 关于 3 个随机隔离 token：这是工具的隔离带机制，防止后缀意外续接命中。真实多轮流量中
> 新一轮 token 直接跟在历史后面（会链式命中略多于 90%）；如需"真·链式多轮"变体，去掉
> 隔离带即可（命中变为路径依赖的 ≥90%，50% 不再精确，适合观测型而非验收型）。

---

## 2. mix_dataset.py v2 用法

```bash
python3 mix_dataset.py --input_len 8320 --hot_num 500 --cold_num 400 \
    --prefix_num 16 --session_dist uniform --seed 7
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--prefix_num` | 16 | 会话（互异前缀）个数。**容量约束见 §4**，上限 ≈ 20%×DRAM容量/(前缀长×B) |
| `--session_dist` | uniform | `uniform`=回访均匀（稳定 50%）；`zipf`=头部热长尾稀疏（观测型） |
| `--zipf_exp` | 1.0 | Zipf 指数 s，越大头部越集中 |
| 其余参数 | 同上一方案 | `--input_len/--hot_num/--cold_num/--repeat_rate/--dp/--seed/--out` |

产物与消耗：
- `mixed_50pct.jsonl`（900 行，随机交错）+ `warm_prefixes.jsonl`（会话数×dp 行）；
- 语料池消耗 **16 条**（每会话前缀 1 条；冷行不消耗）；
- 只生成数据、不发请求；拼接方式与 `generate_dataset.py` 完全一致（纯文本串接）。

---

## 3. 执行三步（同前框架）

| 步骤 | 命令 | 说明 |
| --- | --- | --- |
| ① 生成 | §0 命令 | 记下打屏输出的两个文件路径与预期命中率 |
| ② 预埋 | `--dataset warm_prefixes.jsonl --output_len 1 --concurrency 16` | 16 条（×dp）会话历史请求，全部写入缓存；dp>1 时 `--concurrency` ≥ dp 保证路由到各域 |
| 基线 | curl 记 `prefix_cache_{hits,queries}`（及 `external_*`） | 预埋轮自身命中不计入 |
| ③ 重放 | `--dataset mixed_50pct.jsonl --output_len 1 --concurrency 32` | 收尾 curl → **Δhits/Δqueries ≈ 50%** |

`--dataset` 模式注意（同前）：不带 `--prefix_test`；命中率手算差值。

---

## 4. 精确 50% 的驻留条件（本方案新增的关键约束）

共享前缀版里热前缀每条请求都被刷新，几乎无条件安全；多会话版里**会话前缀是间歇性刷新**
（回访间隔 ≈ 2P 行），精确 50% 要求全部会话前缀在第二轮全程驻留：

```
命中集体积 = prefix_num × prefix_len × B ≤ 20% × DRAM 容量 C     （① 体积约束）
回访间隔内洪泛插入 ≪ 淘汰波深度                                  （② 刷新约束）
```

- **①体积**：示例（B=64 KiB/tok，C=40 GiB）：16×7488×64KiB ≈ 7.9 GB = 19.6%×C ✓；
  P 上限公式 `P ≤ 0.2C/(prefix_len×B)`，P 越大越自然，但受容量压制；
- **②刷新**：默认淘汰参数（high=90/low=80）一波最多削 21% 的池内容物；
  会话回访平均间隔 2P=32 行（uniform）远小于一波深度对应的时间跨度，前缀安全；
  保守做法：memcache `evict_threshold_low` 调高至 85 → 每波仅削 ~5%；
- 打爆洪泛照旧来自冷行+热行后缀（唯一数据 ≥ 2×C 定标，同打爆方案 §4），
  会话前缀受"回访即刷新"的 LRU 保护，与洪泛互不干扰。

---

## 5. zipf 模式：自然压力观测（不承诺精确 50%）

`--session_dist zipf --zipf_exp 1.0` 生成头部集中的会话热度（示例 16 会话：
167/67/55/30/28/…/6 次回访）。叠加 DRAM 打爆后的预期动态：

- **头部会话**：回访频繁 → 恒被刷新 → 持续命中；
- **长尾会话**：回访稀疏 → 淘汰波在间隔内到达 → 前缀被逐 → 其后续回访 miss；
- **综合命中率随时间从 50% 缓慢下探**，稳定在"驻留会话集合"决定的水平。

这不是测试失败，而是 **LRU 淘汰策略在真实热度分布下的本征行为**，观测价值：
1. 命中率-时间曲线（衰减速率 = 长尾淘汰速度）；
2. **热会话保持率** = 实际 Δhits / 预期 Δhits（500×7488）——衡量淘汰是否正确区分冷热；
3. 对照 memcache `evict_operations_total` 增长，可定位"淘汰了不该淘汰的头部会话"这类缺陷。

**模式选择**：验收精确 50% → `uniform`（±1%）；评估淘汰策略质量 → `zipf + 打爆`（观测型）。

---

## 6. 验收与排查

| 项 | 标准 |
| --- | --- |
| 综合命中率（uniform） | 49%~51%（模板 token 稀释 ~0.2% + 冷行偶发模板块 ~0.1%） |
| 综合命中率（zipf+打爆） | 记录曲线 + 热会话保持率，无固定阈值 |
| 打爆（叠加时） | allocated/total ≥ 90% 持续 + evict 递增（同打爆方案） |

| 现象 | 判读 |
| --- | --- |
| uniform 下命中率随时间衰减 | 某会话前缀被淘汰：①违反 §4 体积/刷新约束 → 降 P 或调高 evict_threshold_low；②若约束满足仍衰减 → LRU 刷新/淘汰缺陷信号 |
| 命中率偏高（>51%） | 冷行重复（自我命中）→ 重跑生成，确认打屏"冷行 400 条(去重)" |
| 头部会话也 miss（zipf） | 淘汰策略未保护高频数据 → 缺陷记录 |
| 预埋后命中率 ≈ 0 | 预埋 16 条请求未成功；dp 路由未覆盖；引擎未开 prefix caching |

---

## 7. 执行清单

- [ ] config.py 就绪；服务开启 prefix caching；`/metrics` 有 prefix_cache_* 指标
- [ ] ① 生成：确认打屏"会话数 16、热 500、冷 400、预期 50.00%"及会话回访统计
- [ ] ② 预埋轮 16×dp 条请求全部成功
- [ ] 基线 curl → ③ 混合重放 → 收尾 curl → Δhits/Δqueries ∈ 49%~51%（uniform）
- [ ] （叠加打爆）allocated/total ≥ 90% + evict 递增；命中率全程不衰减
- [ ] （zipf 观测）记录命中率-时间曲线、热会话保持率、evict 计数对应关系
- [ ] 归档：两份 metrics 快照、生成 seed、会话热度统计、`aisbench.log`/`aisbench_result.csv`
