# 测试方案：DRAM 打爆场景 + 第二轮 50% 前缀命中

> 目标：构造一个 **memcache DRAM 池持续越过 90% 高水位（淘汰波持续运行）** 的压力场景，
> 同时第二轮 prefix cache 命中率稳定在 **≈50%**。
> 使用 `aisbench_auto_tools_prefix` 工具发压；基于 memcache 淘汰机制（分层 LRU + 高低水位）
> 与工具源码设计。前置阅读：[test_plan_50pct_prefix_hit.md](test_plan_50pct_prefix_hit.md)（基础方案）。

---

## 0. 结论速览

```bash
# L=8192，repeat_rate=0.5 → 共享前缀 4096 tok / 唯一后缀 4093 tok
# data_num 按 DRAM 容量定标（见 §2），示例按 40 GiB 池、64 KiB/tok 给出 N=512
python3 aisbench_test.py \
    --input_len 8192 --output_len 1 \
    --data_num 512 --concurrency 32 --request_rate 0 \
    --dataset_type prefix_cache --repeat_rate 0.5 \
    --prefix_num 1 --prefix_test --dp 1
```

| 验收项 | 标准 | 观测位置 |
| --- | --- | --- |
| DRAM 打爆 | round 2 期间 `allocated/total ≥ 90%`（高水位）且持续；`evict_operations_total` 单调增长 | memcache 指标（§4.2） |
| 前缀命中 | aisbench 第二张表 `hbm_hit_rate`（或 external 列）在 **48%~52%** | aisbench 打屏 |
| 热数据保护 | 命中率不随打爆时长衰减（全程稳定 50%） | 打屏 + `aisbench.log` |

---

## 1. 核心构造：两个目标解耦到两条数据通道

```
                       ┌────────────── 请求 i ──────────────┐
                       │  共享前缀(4096) │ 3随机 │ 唯一后缀(4093) │
                       └───────┬────────┴───────┴───────┬──────┘
                               │                        │
                     每条请求都 Get ──────────┐  └── 每条请求都是新写入 ──┐
                               │              │                          │
                     ┌─────────▼─────────┐  ┌─▼──────── DRAM 池 ────────▼──────┐
                     │ 热前缀：恒为 MRU   │  │ 唯一后缀洪泛：总量 ≥ 2× 容量      │
                     │ LRU 尾部淘汰轮不到 │  │ → 使用率钉在 ≥90% 高水位         │
                     │ → 100% 请求命中    │  │ → 淘汰波持续取 LRU 尾（冷洪泛）  │
                     └───────────────────┘  └──────────────────────────────────┘
                     命中率 = 4096/8192 = 50%   "打爆"状态贯穿整个测试轮
```

**为什么打爆不伤命中**（对应 memcache 源码行为，`mmc_meta_container_lru.cpp`）：

1. 每条请求的外部缓存查询 = 对共享前缀的 `Get` → `Promote/UpdateLRU` 把它刷到本层 MRU 端——它**永远不在 LRU 尾部**；
2. 淘汰波 `EvictOneLeastRecentlyUsed` 只取链表**尾部**（最久未访问）→ 受害者只能是早期写入、之后无人访问的**唯一后缀**（冷洪泛）；
3. 新写入（洪泛）`push_front` 即 MRU，也短期安全，随时间沉向尾部成为下一批受害者。

因此：**命中率由数据集结构（repeat_rate）决定，打爆由容量 sizing 决定，两者互不干扰**——这是确定性的构造，不依赖淘汰行为"恰好"配合。

> 本测试同时是 memcache 淘汰策略的验证用例：若打爆期间命中率跌破 48%，说明
> ① 洪泛数据进入了命中集，或 ② 查询未刷新 LRU（热数据保护失效）——都是需要报告的缺陷信号。

---

## 2. 参数定标（最关键的一步）

### 2.1 读出 DRAM 池容量 C

从 memcache 侧指标直接读（不要按配置估算，以实际挂载为准）：

```bash
# REST 摘要行：keys=.. evict=.. hbm_used=.. dram_used=已用/总量
curl -s http://{memcache_meta_ip}:{port}/stats_summary
# 或 Prometheus 格式
curl -s http://{memcache_meta_ip}:{port}/metrics | grep -E "memcache_(total|allocated)_capacity.*dram"
# → memcache_total_capacity_bytes{medium="dram"} = C（字节）
```

> 若 memcache 同时挂了 HBM 层：热前缀大概率驻留 HBM 层，洪泛把 DRAM 打爆——两个介质各自
> 独立判定水位（`GetNeedEvictList` 按介质扫描），验收时分别核对两列 allocated/total。

### 2.2 定标 KV 每 token 字节数 B

两种方法，推荐经验法（把 tokenizer 差异、块对齐、元数据开销一次全吃进去）：

- **公式法**：`B = 2 (K+V) × num_layers × num_kv_heads × head_size × dtype 字节数`（按模型配置算）
- **经验法**：发一小轮探针（如 `--data_num 64`，其余参数同主命令），从基线差值算：
  `B = Δmemcache_allocated_bytes / (64 × 4093)`（探针量远小于容量时无淘汰干扰，线性可算）

### 2.3 计算 data_num N

打爆条件（含 2 倍余量，保证越过 90% 高水位后**持续**处于打爆态而非只碰一下）：

```
每请求净写入  v = (input_len − prefix_len − 3) × B ≈ 4093 × B
N ≥ 2 × C / v
```

**示例**（按实际值替换）：

| 参数 | 值 |
| --- | --- |
| DRAM 池容量 C | 40 GiB = 42.95 GB |
| input_len / repeat_rate | 8192 / 0.5 → 前缀 4096（=128×32，块对齐零损耗），后缀 4093 |
| B（示例，按模型定） | 64 KiB/token |
| 每请求净写入 v | 4093 × 64 KiB ≈ 268 MB |
| N ≥ 2×42.95 GB / 268 MB | ≈ 320 → **取 512**（3.2× 容量余量） |

> 探针自检（强烈建议，10 分钟）：正式跑前先 `--data_num 64` 发一轮，确认
> ① memcache `allocated_bytes{medium="dram"}` 随请求**增长**（唯一后缀确实回写了 DRAM）；
> ② aisbench 第二张表 ≈ 50%（无压力下基准成立）。若 ① 不成立（洪泛不落 DRAM），走 §6 变体 B。

---

## 3. 执行流程（两轮 = 一次调用内）

| 你的两轮 | 工具阶段 | 本场景下发生的事 |
| --- | --- | --- |
| 第一轮：预埋 | `--prefix_test` 预热阶段 | 发送 1 条 4096-token 前缀请求（`dp×1` 行，输出 1）→ 共享前缀写入各级缓存 |
| 第二轮：测试 | 全量阶段 | 512 条请求：每条命中前缀 4096（贡献 50% 命中）+ 回写 4093 唯一后缀（贡献洪泛）→ 约在 `C/v` 条请求处越过 90% 高水位，此后**全程打爆**、淘汰波持续 |

打屏输出两张命中率表：第 1 张（预埋轮，冷写 ≈0%）+ 第 2 张（测试轮，**验收对象 ≈50%**）。

运行时长注意：总量 = 512 × 8192 tok 输入 + 极小输出。`--output_len 1` 只验证命中与打爆；
若要同时采打爆态下的性能数据，换成目标输出长度重跑一次即可（命中率结论不变）。

---

## 4. 验证与验收

### 4.1 命中率 50%

- aisbench 第二张表 `hbm_hit_rate` ∈ 48%~52%（误差源：chat 模板 token 稀释、块对齐残余）；
- **看哪一列**：引擎本地 HBM 前缀缓存开启时命中优先走 `hbm` 列（external 列可能为 0，属正常）；
  要专测 memcache DRAM 服务命中（external 列 = 50%），需引擎本地前缀缓存关闭或受限
  （参照 dsv4 套件 8900/8901 双端口的做法：本地缓存关闭的实例 + 共享外部缓存）。

### 4.2 DRAM 打爆证据（测试轮进行中持续观测）

```bash
# 打爆判据（两条同时满足且持续）：
# 1) 使用率钉在高水位：allocated_bytes{medium="dram"} / total_capacity_bytes{medium="dram"} ≥ 0.9
# 2) 淘汰在跑：memcache_evict_operations_total 单调递增（打屏摘要行 evict= 亦可）
watch -n 5 'curl -s http://{ip}:{port}/metrics | grep -E "memcache_(allocated|total).*dram|evict_operations"'
```

对照预期（纯 DRAM、未挂 SSD 部署）：淘汰 = 直接删除（`EvictCallBackFunction` → REMOVE），
冷洪泛被删、热前缀存活，使用率在水位线上下锯齿波动——这是"打爆但命中稳定"的正常形态。

### 4.3 失败判读表

| 现象 | 判读 |
| --- | --- |
| 命中率 < 48% 且随时间下滑 | 热前缀被驱逐：查询未刷新 LRU / 淘汰非严格 LRU / 命中集被污染 —— **淘汰策略缺陷信号** |
| 命中率 ≈ 50% 但 allocated 不涨、evict=0 | 洪泛没落 DRAM（回写路径不通）→ §6 变体 B |
| allocated 涨但停在 ~50% | 定标低估 B 或容量读错 → 重跑 §2.2 经验法，加大 N |
| 命中率 ≈ 0% | 预热没生效 / dp 不匹配 / 引擎未开 prefix caching（同基础方案 §6 排查表） |
| 第二轮中途个别请求失败 | 打爆态下分配失败重试路径——记录，属被测行为 |

---

## 5. 参数速查

| 参数 | 取值 | 作用 |
| --- | --- | --- |
| `--repeat_rate` | `0.5` | 命中率目标：每请求命中前 50% |
| `--prefix_num` | `1` | **必须为 1**：共享前缀每请求重命中 → LRU 保护；多前缀在容量不足时会互相驱逐 |
| `--input_len` | `8192`（=2×4096，块对齐） | 前缀 4096 / 唯一后缀 4093 |
| `--data_num` | `⌈2C/v⌉` 上取整加余量 | **打爆强度**：唯一数据总量 ≥ 2× DRAM 容量 |
| `--prefix_test` | 开 | 第一轮预埋 + 命中率打屏（两轮必须同一次调用，数据集每次重新生成） |
| `--output_len` | `1`（验证）/ 目标值（性能） | 不影响命中率与打爆判据 |
| `--concurrency` / `--request_rate` | 32 / 0 | 打爆态压力；过高会同时打爆引擎 HBM，注意区分瓶颈层 |
| `--dp` | 部署 dp 数 | 预热文件每前缀 dp 份 |

---

## 6. 变体 B：唯一数据不回写 DRAM 的部署

若 §2.2 探针发现唯一后缀不进入 memcache（只有被命中的前缀块落缓存），洪泛通道失效，
改用**手工半热交错数据集**（两次调用 + 手工拼接，绕开"每次重新生成"问题）：

1. 用工具生成两份数据（各跑一次生成，记下文件路径）：
   - 热行来源：`--dataset_type prefix_cache --repeat_rate 1.0 --prefix_num 1 --input_len 8192`
     （全量文件 = 同一条 8192-token 文本的重复行）
   - 冷行来源：`--input_len 8192`（normal，每行唯一）
2. 手工交错合并：热行 1 条、冷行 1 条交替，总行数 N（冷行总量 ≥ 2C 定洪泛强度）；
   存为 `mixed.jsonl`（gsm8k 格式：`{"question": ..., "answer": "none"}`）。
3. 第一轮预埋：`--dataset` 只发热行文件（把热文本写进各级缓存）。
4. 第二轮测试：`--dataset mixed.jsonl` → 热行全命中（8192/8192）、冷行全 miss
   → token 命中率 = 50%，冷行洪泛打爆 DRAM。

> 注意：变体 B 依赖"冷行 KV 会回写缓存"；若连冷行都不回写（只有命中块落缓存），
> 则该部署下"打爆 + 50%" 无法用本工具确定性构造——打爆只能靠预埋量超过容量，
> 命中率退化为容量比控制（不精确），此时建议改用 `--repeat_rate 1.0 --prefix_num` 大数量
> 预埋 + `--reverse_dataset` 回文序（工具为该场景提供的专用旋钮，见 README）近似构造。

---

## 7. 执行清单

- [ ] §2.1 读出 DRAM 容量 C（memcache 指标，勿用估算值）
- [ ] §2.2 探针定标 B（64 条小轮，确认洪泛回写 DRAM + 无压力命中 50%）
- [ ] 计算 N；确认 `input_len ≤ 服务 max_model_len`、`--dp` 与部署一致
- [ ] 主命令一次调用跑完两轮（勿分两次）
- [ ] 测试轮期间持续采样 memcache 指标：allocated/total ≥ 90% + evict 递增（§4.2）
- [ ] 第二张表 48%~52% 且全程不衰减
- [ ] 结果归档：打屏两张表、memcache 指标曲线、`aisbench.log`、`aisbench_result.csv`
- [ ] 若命中率衰减 → 按缺陷记录（热数据保护失效证据：衰减拐点 + 当时 evict 计数）
