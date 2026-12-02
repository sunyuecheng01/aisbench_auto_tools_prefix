# 一次预热，手动调整并发测试 50% 前缀命中

本例在同一个 vLLM 服务上先预热公共前缀，再分两次测并发 8 和 32。每条命令独立执行，两次测量可以相隔一段时间。以等长的 8192-token 输入为例，脚本让请求共享前 4096 个 token，每次为后 4096 个 token 重新生成内容，并用模型 tokenizer 校验长度。

## 准备服务和输入

1. 在装有 AISBench 的压测容器中进入本工具目录。确认服务已启用要评估的前缀缓存。测 MemCache 时，保持 vLLM 和 MemCache 在各次测量间持续运行。
2. 在 `config.py` 中填写 `MODEL_PATH`（与服务一致且支持 fast tokenizer）、`MODEL_NAME`、`HOST_IP`、`HOST_PORT`、`WORK_PATH` 和可写的 `DATASET_PATH`。需要汇总多个 DP 时，将对应指标端点逐一填入 `POD_INFO`；PD 分离部署填写 Prefill 端点。
3. 给数据集指定一个 `--nic_name`，例如 `prefix50-8k-v1`。脚本可以自动生成，也可以在首次预热命令中加 `--dataset /data/requests.jsonl` 绑定已有的 GSM8K 格式全量文件。正式测量每行发一个请求。

下面沿用默认的一个公共前缀。脚本用最长输入的开头作为模板，保留每条原始输入的 token 总数。等长请求共享同一段前缀；变长请求从同一模板取各自输入长度的约一半。全量后缀用 GSM8K 词汇有放回采样，因此多次测试不会耗尽前缀语料编号。

## 第一次只做预热

```bash
python3 aisbench_test.py --nic_name prefix50-8k-v1 --warmup_only \
  --repeat_rate 0.5 --input_len 8192 --data_num 160 --prefix_num 1 --dp 2
```

看到日志中的「预热结束」再开始测量。此例按 DP=2 将每个不同的预热前缀发送两份；实际落在哪个 DP 取决于服务端路由。单 DP 可以省略 `--dp`。

## 每次手动测一个并发

准备好后，单独执行并发 8 的测量：

```bash
python3 aisbench_test.py --nic_name prefix50-8k-v1 \
  --fresh_suffix --concurrency 8 --output_len 16
```

查看本轮结果后，需要测并发 32 时再执行：

```bash
python3 aisbench_test.py --nic_name prefix50-8k-v1 \
  --fresh_suffix --concurrency 32 --output_len 16
```

后续每次只改 `--concurrency`。脚本按 `--nic_name` 找到已绑定的 JSONL、`--repeat_rate` 和 `--prefix_num`。每次读取完整文件计算 SHA-256，任何内容变化，包括同名文件被覆盖，都会阻止旧名称复用。换数据集、前缀比例或前缀数时，使用新的 `--nic_name`。保持 tokenizer 与预热时一致，省略 `--seed` 可让每次独立启动重新随机生成整个后缀。

**缓存位置。** 以 `prefix50-8k-v1` 为例，绑定记录是 `DATASET_PATH/named-datasets/dataset-prefix50-8k-v1/dataset.json`。分词布局与生成的测量文件也放在该目录下。已有数据集请绑定全量 JSONL，例如 `GSM8K-…-repeatRate0.9.jsonl`。仅含预热文本的 `prefix-GSM8K-…jsonl` 无法绑定到这个流程。

首次使用全量文件时，脚本按组分词并保存前缀布局。后续只改并发时仍会校验文件内容，匹配后日志会提示「复用前缀布局，跳过原始数据集分词」。若要强制重新分词，删除该名称目录下的 `fresh-layout-*.json`。每轮仍会生成新后缀并校验请求的 token 数，「正式请求已生成」显示进度。

## 读取本轮结果

- 在终端的 `Prefix cache hit summary` 查看 `ALL_PODS` 行。脚本用本轮起止时刻的计数差计算命中率。`hbm_hit_rate` 和 `external_hit_rate` 各有自己的 hit/query 分母，应分别解读。
- 在 `aisbench_result.csv` 对比各并发档位的吞吐和时延。预热也会产生一条结果，比较性能时选择正式测量的记录。每次启动会刷新 `aisbench.log`，跨次对照可以查阅追加写入的 `aisbench_all.log`。
- 50% 指构造出的共享输入 token 比例。聊天模板、KV 块对齐、DP 路由，以及两次测量之间的缓存淘汰都会影响实测值。若低于预期，先确认预热和测量使用同一服务、同一数据集，并核对各 Prefill 端点的命中增量。
