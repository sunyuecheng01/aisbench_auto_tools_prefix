# 测试方案：随机混合场景——90% 命中请求 + 0% 命中请求，综合 50%

> **注**：`mix_dataset.py` 已升级为 v2 多会话版本（`--prefix_num`/`--session_dist`，默认不再依赖单条共享前缀），
> 自然场景请以 [test_plan_natural_mixed_50pct.md](test_plan_natural_mixed_50pct.md) 为准；
> 本文的配比数学、执行框架与 `--dataset` 模式注意事项对 v2 同样适用。

> 目标：比"均匀 50% 前缀"更真实的**混合命中分布**——部分请求 90% 命中（90% token 来自共享前缀）、
> 其余请求 0% 命中（完全唯一冷数据），随机交错发送，**第二轮综合命中率 ≈ 50%**。
> 承接 [DRAM 打爆方案](test_plan_dram_overflow_50pct.md)：冷行天然就是打爆洪泛通道。
> 新增旁路脚本 [mix_dataset.py](mix_dataset.py)（复用工具生成模块，不修改 `aisbench_test.py`）。

---

## 0. 结论速览

```bash
# ① 生成混合数据集（不发请求；热:冷 = 5:4）
python3 mix_dataset.py --input_len 8320 --hot_num 500 --cold_num 400 --seed 7

# ② 第一轮：预埋热前缀（发送前缀文件，输出 1 token）
python3 aisbench_test.py --dataset <打屏输出的prefix文件路径> \
    --output_len 1 --concurrency 1 --request_rate 0
curl -s http://{ip}:{port}/metrics | grep -E "prefix_cache_(hits|queries)"   # 记基线

# ③ 第二轮：随机混合重放 → 收尾再 curl 一次
python3 aisbench_test.py --dataset <DATASET_PATH>/mixed_50pct.jsonl \
    --output_len 1 --concurrency 32 --request_rate 0
# 命中率 = Δhits / Δqueries ≈ 50%
```

---

## 1. 混合原理与配比数学

设热行占比 `f`、每条热行命中 `r_hot = 90%`，冷行 0%：

```
综合命中率 = f × r_hot + (1−f) × 0 = 0.5
→ f = 0.5 / 0.9 = 5/9 ≈ 55.6%   即  热行 : 冷行 = 5 : 4
```

**默认整数解（精确 50.0%）**：

| 量 | 值 |
| --- | --- |
| input_len L | 8320（= 320×26，保证 90% 前缀块对齐零损耗） |
| 热行前缀长 | int(8320×0.9) = 7488（= 32×234，整块） |
| 热行 / 冷行 | 500 / 400（5:4） |
| 第二轮命中 | 500 × 7488 = 3,744,000 tokens（仅热行） |
| 第二轮查询 | 900 × 8320 = 7,488,000 tokens |
| **综合命中率** | **= 3,744,000 / 7,488,000 = 恰好 50.0%** |

其他混合目标通用公式：`f = 目标命中率 / r_hot`。例：目标 50% + 热行 80% 命中 → f = 62.5%（热:冷 = 5:3）；
热行 95% → f ≈ 52.6%（热:冷 ≈ 10:9）。

**随机性来源**（全部可复现）：

1. 冷热行**交错顺序**随机（`--seed` 控制 shuffle）；
2. 每条热行的 3 个隔离随机 token（`create_multi_prefix_dataset` 内部 seed 控制）；
3. 冷行内容随机取自语料池（生成后**去重**，保证 0 命中）；
4. 可选增强：给 `mix_dataset.py` 加 `--length_mean/--length_std` 变长参数
   （工具的变长分支逐条保持 `common_len = round(rl × repeat_rate)`，热行比例不受影响）。

---

## 2. 为什么需要旁路脚本

`aisbench_test.py` 的 `repeat_rate` 是**全数据集统一**的（每条请求同比例、同一组前缀循环），
无法表达"部分请求 90%、部分 0%"。`mix_dataset.py` 直接调用工具的
`generate_dataset.py::create_multi_prefix_dataset / create_dataset` 生成两份原料后去重、交错合并：

- **热行** = 共享前缀(7488) + 3 随机 token + 唯一后缀(829)——第一轮只预埋**前缀**，
  第二轮每条热行命中 7488（90%），后缀因 3 随机 token 隔离永不误命中；
- **冷行** = 唯一整条文本，每条只出现一次 → 0% 命中（去重是硬要求：重复冷行会自我命中，
  每对重复约 +0.1% 命中率，400 行不去重可偏差数个百分点）；
- 消耗语料池仅 1 条（热前缀），冷行不占用 `picked_ids.txt`。

若希望工具原生支持（如新增 `--hot_ratio` 参数），可后续给 `generate_dataset.py` 提小补丁；
当前旁路方案零侵入，与 dsv4 套件"不改核心代码"的约定一致。

---

## 3. 执行流程（两轮 + 指标差值）

| 步骤 | 命令/操作 | 说明 |
| --- | --- | --- |
| ① 生成 | `mix_dataset.py`（见 §0） | 只生成文件，不发请求；打屏输出预埋文件与混合文件路径 |
| ② 第一轮预埋 | `aisbench_test.py --dataset <prefix文件> --output_len 1 --concurrency 1` | 发送热前缀（dp>1 时前缀文件含 dp 行，`--concurrency` 设为 dp） |
| 基线 | `curl /metrics` 记 `prefix_cache_{hits,queries}`（及 `external_*`） | 差值法的起点，预埋轮自身命中不计入 |
| ③ 第二轮测试 | `aisbench_test.py --dataset mixed_50pct.jsonl --output_len 1 --concurrency 32` | 随机混合重放；收尾再 curl → **Δhits/Δqueries ≈ 50%** |

**`--dataset` 模式的三个注意**（源码核实）：

1. **不能带 `--prefix_test`**——指定数据集时无前缀文件可预热，会直接出错；
2. 该模式**不自动打屏命中率**，必须用 curl 差值手算（FAQ 方法）；
3. 两轮用 `--dataset` 指定文件不会触发"数据集每次重新生成"的坑（绕过了重新生成路径），
   这是 `--dataset` 相比 `--prefix_test` 的优势。

---

## 4. 与"DRAM 打爆"组合（推荐叠加）

本混合构造天然就是打爆场景的升级版，两条通道比之前更清晰：

```
热行(56%)：每条 Get 共享前缀 → 热前缀恒 MRU → 命中通道（不被淘汰波伤到）
冷行(44%)：每条唯一 8320 tok 全量回写 → 洪泛通道 → DRAM 越过 90% 高水位持续打爆
```

**打爆 sizing**（承上一方案 §2）：

```
唯一数据总量 = hot_num × (L − prefix_len − 3) + cold_num × L
            = 500 × 832 + 400 × 8320 ≈ 3.75M tokens（示例参数）
需 ≥ 2 × DRAM容量(tokens)   →   不足时按比例放大 hot/cold（保持 5:4 配比，综合仍 50%）
```

打爆验收同上一方案：测试轮期间 memcache `allocated/total{medium="dram"} ≥ 90%` 且
`evict_operations_total` 单调递增；命中率验收见 §5。

---

## 5. 验收与误差预算

| 项 | 预期 | 误差来源与量级 |
| --- | --- | --- |
| 综合命中率 | **50.0% ± 1%**（验收带 49%~51%） | chat 模板 token 稀释分母 ~0.2%；冷行可能命中 1 个模板块 ~0.1%；热行块对齐零损耗 |
| 热行单条命中 | 90.0%（7488/8320） | 聚合指标无逐请求数据；如需验证分布，可抽 10 条热行单独重放测 Δhits |
| 冷行命中 | ≈ 0 | 已去重；若明显 >0 检查冷行重复（§6） |
| 打爆（叠加时） | 见 §4 | 同上一方案 |

**混合分布 vs 均匀 50% 的判别价值**：混合场景下若命中率随测试进行**衰减**
（热行后期 miss），说明热前缀被淘汰——LRU 热数据保护失效的信号，记录衰减拐点与当时 evict 计数。

---

## 6. 排查表

| 现象 | 原因与处置 |
| --- | --- |
| 命中率整体偏高（如 52%+） | 冷行有重复（自我命中）→ 重跑 `mix_dataset.py`（换 seed），确认打屏"冷行 400 条"已去重 |
| 命中率偏低（<49%） | ① 热前缀被驱逐（衰减型偏低 → 淘汰保护缺陷信号）；② 预埋未生效（检查预埋轮请求成功、dp 路由）；③ 基线 curl 与第二轮之间有其他流量污染差值 |
| 热行生成失败 / 语料耗尽 | `picked_ids.txt` 满 → `--reset_corpus`（注意会释放全部历史前缀供重选） |
| 命中率 ≈ 0% | 引擎未开 prefix caching；预埋文件路径抄错（以 `mix_dataset.py` 打屏输出为准） |
| `--prefix_test` 报错 | `--dataset` 模式忘删 `--prefix_test`（见 §3 注意 1） |
| 打爆不成立 | 洪泛量不足（§4 sizing）或唯一数据不回写 DRAM（见上一方案 §2.2 探针自检） |

---

## 7. 执行清单

- [ ] 确认 config.py（MODEL_PATH 的 tokenizer 在本机可加载）、服务开启 prefix caching
- [ ] ① 生成：记下打屏输出的 prefix 文件与 mixed 文件路径、预期命中率 50.00%
- [ ] ② 预埋轮：1 条（或 dp 条）前缀请求成功返回
- [ ] 基线 curl → ③ 混合重放完成 → 收尾 curl → Δhits/Δqueries ∈ 49%~51%
- [ ] （叠加打爆时）测试轮期间 allocated/total ≥ 90% 且 evict 递增；命中率不随时间衰减
- [ ] 归档：两次 metrics 快照、计算式、`aisbench.log`、`aisbench_result.csv`、生成文件的 seed
