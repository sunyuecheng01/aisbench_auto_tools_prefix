# 测试方案：第二轮 50% 前缀命中率（aisbench_auto_tools_prefix）

> 目标：第一轮**预埋**前缀，第二轮发送同样请求，**保证第二轮 prefix cache 命中率 ≈ 50%**。
> 基于本仓库 `aisbench_test.py` 源码（master）设计，所有行为均已对照代码核实。

---

## 0. 结论速览（TL;DR）

```bash
python3 aisbench_test.py \
    --input_len 2048 --output_len 16 \
    --data_num 160 --concurrency 40 --request_rate 10 \
    --dataset_type prefix_cache --repeat_rate 0.5 \
    --prefix_num 1 --prefix_test --dp 1
```

- **第一轮（预埋）** = `--prefix_test` 触发的预热阶段：工具自动以 `concurrency=prefix_num`、`request_rate=0`、`output_len=1` 把前缀文件（`prefix-*.jsonl`，共 `dp×prefix_num` 行）发一遍，写入缓存；
- **第二轮（测试）** = 随后的全量数据集阶段：每条请求 = 共享前缀(1024 tok) + 3 随机 token + 唯一后缀(1021 tok)；
- **预期结果**：打屏第二张命中率表 `hbm_hit_rate ≈ 50%`（部署了外部缓存时 `external_hit_rate` 同理），验收带 **48% ~ 52%**。

---

## 1. 目标与口径

| 项 | 说明 |
| --- | --- |
| 两轮划分 | 一次工具调用内的两个阶段：预热阶段（预埋）→ 全量阶段（测试命中） |
| 命中率口径 | **token 级**：`Δhits / Δqueries`，取自 vllm `/metrics` 的 `vllm:prefix_cache_{hits,queries}_total` 前后差值（`cal_prefix_hit_rate.py`） |
| 输出列 | `hbm_hit_rate`（引擎内 KV 前缀缓存）、`external_hit_rate`（外部前缀缓存，如 memcache）——按被测对象取对应列 |
| 50% 的语义 | **每条请求命中其前 50% 的 token**（前缀部分命中、后缀部分必然 miss），全部 160 条请求一致 |

---

## 2. 核心原理：为什么 `repeat_rate=0.5` 精确等于 50%

数据集生成逻辑（`generate_dataset.py::create_multi_prefix_dataset`，定长分支）：

```
prefix_len = int(input_len × repeat_rate)          # 2048 × 0.5 = 1024
每条请求   = prefix_data[i % prefix_num]           # 共享前缀，1024 tok
           + uniq_token_set[i]                     # 3 个随机隔离 token（seed 控制）
           + suffix_dataset[i]                     # 唯一后缀，1021 tok
```

预热阶段把 `prefix_data` 原文写入缓存后，第二轮每条请求：

| 量 | 值 | 说明 |
| --- | --- | --- |
| queries（每请求） | ≈ 2048 + chat 模板 token | 模板开销约 10~20 tok |
| hits（每请求） | ≈ 1024 | 前缀整段命中；1024 = 64×16，正好 vllm block 整块，**零块损耗** |
| 命中率 | 1024 / ≈2060 ≈ **49.7%** | |

三个设计要点保证确定性：

1. **`prefix_num=1` 最稳**：所有请求共享同一前缀，每条请求都重新命中它 → LRU 下恒为热数据，不会被中途驱逐，命中率不会被压低；
2. **3 个随机 token 是隔离带**：保证后缀永远不会"顺带"命中前缀的尾块；
3. **`input_len` 取 2048（= 2 × 1024，均为 block_size=16 的整数倍）**：前缀命中无块对齐损耗。

> 注意：`prefix_num > 1` 时要求引擎 KV 缓存容量 ≥ `prefix_num × prefix_len`，否则循环访问 + LRU 驱逐会拉低命中率（极端情况见 README"回文数据集"说明，可加 `--reverse_dataset` 缓解）。

---

## 3. 前置条件

1. **config.py**（工具目录下）按部署填写：
   - `DATASET_PATH`（数据集输出目录，绝对路径）、`WORK_PATH`（aisbench 的 benchmark 目录）、`MODEL_NAME` / `MODEL_PATH`（取 tokenizer）、`HOST_IP` / `HOST_PORT`；
   - PD 分离或多节点：`POD_INFO = ["ip:port", ...]`（每个 P 节点/dp 域各一项），否则默认只用 `HOST_IP:HOST_PORT`；
   - 只做命中率验证时 `DEFAULT_PERFORMANCE_TEST` 保持 `default_perf` 即可。
2. **服务侧**：vllm 开启 prefix caching，且 `curl -s http://{ip}:{port}/metrics | grep prefix` 能看到 `vllm:prefix_cache_queries` / `vllm:prefix_cache_hits`（否则工具取不到指标，命中率表为空）。
3. **`--dp` 必须等于部署的 dp 域数**：预热文件每个前缀复制 `dp` 份，保证每个 dp 域都预埋到。
4. **语料池**：每次运行消耗 `prefix_num` 条未使用的 GSM8K 语料（池共 1319 行，记录在 `picked_ids.txt`）。耗尽会直接失败，届时加 `--reset_corpus`。
5. 关闭代理（取 metrics 需要）：`unset http_proxy https_proxy`。

---

## 4. 主方案（推荐）：`--prefix_test` + `repeat_rate 0.5`

### 4.1 命令

```bash
# 纯命中率验证轮（output_len=16，快速跑完；命中率只统计输入 token，与输出长度无关）
python3 aisbench_test.py \
    --input_len 2048 --output_len 16 \
    --data_num 160 --concurrency 40 --request_rate 10 \
    --dataset_type prefix_cache --repeat_rate 0.5 \
    --prefix_num 1 --prefix_test --dp 1
```

同时要采性能数据时，把 `--output_len` 换成目标值（如 2048）即可，命中率结论不变。

### 4.2 两轮与工具内部阶段的对应

| 你的两轮 | 工具阶段 | 实际行为（`aisbench_test.py`） |
| --- | --- | --- |
| 第一轮：预埋 | 预热阶段 | 指标快照① → 发送 `prefix-*.jsonl`（`concurrency=prefix_num`、`rate=0`、`out_len=1`）→ 指标快照② → **打屏第 1 张命中率表** → 存 CSV |
| 第二轮：测试命中 | 全量阶段 | 指标快照③ → 发送全量数据集（你指定的 `concurrency/output_len/request_rate`）→ 指标快照④ → **打屏第 2 张命中率表** |

> **为什么必须一次调用内完成**：`prefix_cache` 类型数据集**每次运行都重新生成**，且前缀选取会排除 `picked_ids.txt` 已用行——分两次调用等于两套不同前缀，第二轮必然 0 命中。`--prefix_test` 在同一次调用里共享同一份生成数据，这是唯一正确的两轮结构。

### 4.3 预期输出与验收

打屏两张表（`Prefix cache hit summary`）：

- **第 1 张（预埋轮）**：`hbm_hit_rate ≈ 0%`（冷写入）。dp>1 时预热请求之间互相命中，出现 30%~50% 属正常现象（`dp` 份相同前缀，第 2 份起命中第 1 份），不影响第二轮差值；
- **第 2 张（测试轮）**：`hbm_hit_rate ≈ 50%`。

**验收标准：48% ~ 52%**（偏差来源：chat 模板 token 稀释 ~0.5%、block 对齐残余、指标采样时延）。

结果留档：

- 打屏即命中率；明细在 `aisbench.log` / `aisbench_all.log`（每 POD×engine 一行）；
- 性能数据：`aisbench_result.csv`；
- 生成的数据集与预热文件在 `DATASET_PATH` 下（文件名含 `repeatRate0.5`，可直接复核 token 结构）。

### 4.4 复核与精确化

**手工复核**（不依赖打屏，前后 curl 差值）：

```bash
curl -s http://{ip}:{port}/metrics | grep prefix_cache   # 第二轮发送前、后各一次
# hit rate = (hits_after - hits_before) / (queries_after - queries_before)
```

**要钉死 50.00%**（补偿模板稀释）：按 `新 repeat_rate ≈ 0.5 × (0.5 / 实测值)` 迭代一次。例：实测 49.6% → `repeat_rate 0.504`（`prefix_len = int(2048×0.504) = 1032`，1032 为 16 的倍数，仍零块损耗）→ 重跑即 ≈50.0%。

---

## 5. 备选方案：请求级 50%（"一半前缀不在缓存"语义）

主方案的 50% 是"**每条请求命中一半**"；若你要的语义是"**50% 的请求全命中、50% 全不命中**"（模拟一半前缀被淘汰 / 未预埋），用半预热构造：

1. 生成全前缀数据集（`repeat_rate=1.0`，每个前缀是整条请求）：

```bash
python3 aisbench_test.py --input_len 2048 --output_len 16 \
    --data_num 100 --concurrency 20 \
    --dataset_type prefix_cache --repeat_rate 1.0 --prefix_num 50 --seed 1
```

关键约束：**`data_num = prefix_num`**（每个文本只出现一次），否则冷文本会在第二轮内部自我命中，命中率远超 50%（如 160 条 4 前缀循环 → 98.75%）。

2. **第一轮预埋一半**：从 `DATASET_PATH/prefix-GSM8K-in2048-num50-*.jsonl` 取前 25 行存为 `warm_half.jsonl`，发送：

```bash
python3 aisbench_test.py --dataset <DATASET_PATH>/warm_half.jsonl \
    --output_len 16 --concurrency 8
```

> 注意：`--dataset` 方式**不要带 `--prefix_test`**（此时无前缀文件可用），命中率需用 4.4 的 curl 差值手算。

3. **第二轮全量**：发送步骤 1 生成的全量数据集文件，curl 差值 → 前一半全命中、后一半全 miss → **≈ 50%**。

约束与风险：引擎缓存容量需 ≥ 全部 50 条 × 2048 tok（否则第二轮中冷前缀的分配会驱逐热前缀，命中率下滑）；前缀消耗 50 条语料/次，池深 1319。

---

## 6. 排查与调参速查

| 现象 | 原因与处置 |
| --- | --- |
| 第二轮命中率 ≈ 0% | vllm 未开 prefix caching；`/metrics` 无 `prefix_cache_*` 指标；`--dp` 与部署 dp 数不符（部分 dp 域没预埋到） |
| 第二轮命中率明显 < 48% | 中途驱逐：`prefix_num>1` 且缓存容量不足 → 改 `prefix_num 1`，或加 `--reverse_dataset`，或降 `--concurrency` / `--request_rate` |
| 第二轮命中率 > 52% | 后缀互相命中（数据集复用了旧文件且语料重复）→ 确认本次运行新生成的数据集；校验文件名 `repeatRate0.5` 与行数 |
| 前缀池生成失败 / 任务退出 | `picked_ids.txt` 语料耗尽 → `--reset_corpus` 重跑 |
| 命中率表为空 / `No valid prefix cache metrics` | `POD_INFO` 配错；代理未关（`unset http_proxy https_proxy`）；八类指标 engine_id 不一致（跳过的 POD 会列在表下） |
| tokenizer 加载报错 | transformers 版本不适配模型（见 README FAQ 2） |
| `--num-warmups` 报错 | aisbench 版本旧，删 `aisbench_test.py` 里的 `--num-warmups 0`（FAQ 3） |

---

## 7. 参数速查（主方案）

| 参数 | 取值 | 作用 |
| --- | --- | --- |
| `--dataset_type` | `prefix_cache` | 启用前缀数据集 + 两阶段结构 |
| `--prefix_test` | 开 | 第一轮预埋（预热）+ 命中率打屏（不开则不打屏、无预热轮） |
| `--repeat_rate` | `0.5` | **命中率目标值**：每条请求命中前 50% |
| `--prefix_num` | `1` | 共享前缀种数；1 最抗驱逐 |
| `--input_len` | `2048` | 建议取 2×block_size 的偶数倍，prefix_len 整块零损耗 |
| `--output_len` | `16`（验证）/ 目标值（性能） | 不影响命中率 |
| `--data_num` / `--concurrency` / `--request_rate` | 160 / 40 / 10 | 载荷规模；过高引发驱逐时下调 |
| `--dp` | 部署 dp 数 | 预热文件每前缀 dp 份 |
| `--seed` | 1 | 随机隔离 token 的种子 |
| `--reset_corpus` | 按需 | 语料耗尽时清理 `picked_ids.txt` |

---

## 附：验证清单（执行时逐项勾选）

- [ ] config.py 填好，`unset http_proxy https_proxy`
- [ ] `curl /metrics | grep prefix` 有指标
- [ ] `--dp` = 部署 dp 数；PD 分离已配 `POD_INFO`
- [ ] 执行主方案命令（一次调用内完成两轮）
- [ ] 第 1 张表 ≈ 0%（预埋为冷写；dp>1 时非零属正常）
- [ ] 第 2 张表在 48%~52% 内；不达标按 4.4 微调 `repeat_rate` 重跑
- [ ] 结果归档：打屏截图 / `aisbench.log` / `aisbench_result.csv`
