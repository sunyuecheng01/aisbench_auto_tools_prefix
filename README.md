# aisbench_auto_tools_prefix

# 最新更新（2026/8/14）
1、并发获取vllm metrics信息
2、优化prefix cache命中率计算和日志存储
3、优化前缀数据集测试逻辑

# 适用场景

1、模型性能测试

2、prefix cache性能测试

3、指定gsm8k格式数据集的性能测试，如medium2

4、指定gsm8k格式数据集的精度测试

5、利用本工具生成数据集

# 使用方法

进入带[aisbench](https://github.com/AISBench/benchmark)的环境，下载本工具（mindie/vllm镜像均已打包aisbench） -> 修改本工具的config.py -> 运行python命令

## 一、修改config.py

**注：脚本会自动生成数据集，需先创建存放生成数据集的文件夹，eg：mkdir /mnt/path_to_store_dataset**

```
# 数据集文件夹路径，需可访问(请使用绝对路径)
DATASET_PATH = "/home/dataset"

# aisbench 工作路径, 为 git clone aisbench 后得到的 benchmark 目录的绝对路径
# 可通过命令 `pip show ais-bench-benchmark` 查询location
WORK_PATH = "/home/benchmark"

# 服务化配置的模型名称
MODEL_NAME = "ds"
# 模型权重路径, 用于读取 tokenizer
MODEL_PATH = "/home/weights/model_weights"
# 请求目的 IP
HOST_IP = "141.xx.xx.xx"
# 请求目的端口
HOST_PORT = "8004"

# 鉴权信息
API_KEY = ""

# 如果使用稳态测试请将该字段设置为 "stable_stage"
DEFAULT_PERFORMANCE_TEST = "default_perf"

# aisbench输出日志保存路径
OUTPUT_DIR = "./outputs/default"

# 各节点信息，格式为 ["{ip}:{port}"]
# 用于查询vllm metrics计算各个dp域的prefix cache命中率，不配置默认为HOST_IP:HOST_PORT
# PD分离场景请填写各个P节点的IP和对应dp域的port
# POD_INFO = ["141.xx.xx.11:8000","141.xx.xx.12:8000"]
POD_INFO = []
```

## 二、参数详解

`python3 aisbench_test.py --help`可查看所有参数

| 参数名| type |释义 |
| --- | --- | --- |
| --input_len | int|输入长度|
| --output_len | int|输出长度 |
| --data_num | int | 数据集条数 |
| --concurrency | int |系统最大并发数 |
| --request_rate | float |请求频率，默认0  |
| --test_type | str |text or stream，测试流式or非流式，默认流式即stream |
| --dataset | str | 数据集路径，可指定测试数据集，仅限gsm8k格式 |
| --repeat | int | 正式测量轮数，默认 1。自动生成的前缀数据集按轮测量并保存结果，普通数据集重复使用同一份文件并采集最后一次结果。 |
| --enable_think | bool | DeepSeek V3.1模型开启think功能，默认值false |
| --test_accuracy | bool | 测试精度，仅支持gsm8k数据集，默认值false |
| --npu_num | int | npu卡数，用于计算单卡吞吐，默认值1 |
| --dataset_type| str | normal or prefix_cache，一般数据集or带前缀数据集，默认值normal|
| --prefix_num | int | 前缀个数，默认值1 |
| --repeat_rate| str | 前缀占输入 token 的比例，默认 0；接受 `50%` 或 `0.5`。指定 JSONL 时，位于 0 和 1 之间的值会启用逐轮替换标记。 |
| --prefix_test| bool | 是否在全量数据集测试前，先测试一遍前缀，默认值false|
| --warmup_only | flag | 只发送公共前缀并退出。用于手动分次调并发。 |
| --fresh_suffix | flag | 每条正式请求重新生成完整后缀，校验拼接后的前缀 token 和总 token 数。 |
| --seed| int | 随机种子，仅适用生成带前缀数据集，不同seed生成的随机token不重复，默认值1 |
| --dp| int | dp域数量，默认值1 ，保证模型推理时前缀会预热到每个dp域上|
| --reverse_dataset | bool | 按 prefix_num 分块生成回文全量数据集，默认 false |
| --length_mean | int|输入长度均值|
| --length_std | int|输入长度标准差|
| --length_min | int|输入长度最小值|
| --length_max | int|输入长度最大值|
| --reset_corpus | bool | 压测前清理数据集已使用记录（picked_ids.txt），默认 false |

### ※ 数据集生成逻辑

前缀：随机挑选一条未使用的GSM8K数据，重复/截取到输入长度input_len

后缀：随机挑选一条GSM8K数据（可能重复），重复/截取到固定长度

完整数据集 = 前缀 + 3个随机token（--seed控制） + 后缀

### ※ 前缀数据集结构说明

1、前缀重复率50%：指每条请求的前50%能在kv cache中命中

```
# 数据集示例
abc123
abc456
abc789
...
```

2、前缀个数：指前缀种类

```
# 前缀重复率50%，2个前缀数据集示例
abc123
def456
abc789
def!@#
...
```

3、随机种子seed：seed不同则生成的随机token不同

```
# 前缀重复率50%，前缀个数1，不同seed的数据集示例

# seed=1
${prefix_data1}qwe${suffix_data1}
${prefix_data1}rty${suffix_data2}
...

# seed=2
${prefix_data2}!@#${suffix_data1}
${prefix_data2}%^&${suffix_data2}
...
```

4、回文数据集

假设前缀为a b c，全量数据集默认顺序是

```
a1 b1 c1 a2 b2 c2 a3 b3 c3
```
相同前缀的请求间有间隔，不利于"预热→命中"。

`--prefix_test` 的预热阶段按**正序** `a → b → c` 把前缀写进缓存，加 `--reverse_dataset` 后会将全量数据集做成回文顺序，再发送请求：

```
c1 b1 a1 a2 b2 c2 c3 b3 a3
```
这能有效避免连续驱逐导致命中率为0的极端情况


## 三、命令示例

**注：测试prefix cache功能需先预热前缀，保证跑完整数据集时存在命中**

1、测试2k/2k不带前缀的gsm8k数据集性能

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10
`

2、测试2k/2k不带前缀的gsm8k数据集性能，开启**思考模式**

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --enable_think
`

3、测试2k/2k带前缀的gsm8k数据集性能，前缀个数1，数据集前缀重复率50%，dp 2，**先预热前缀**

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --dataset_type prefix_cache --repeat_rate 0.5 --prefix_test --dp 2
`

同一批前缀只预热一次、连续测五轮约 50% token 命中时，可运行：

```bash
python3 aisbench_test.py --dataset_type prefix_cache --prefix_test --repeat 5 \
    --input_len 8192 --repeat_rate 0.5 --prefix_num 4 --data_num 160 \
    --output_len 16 --concurrency 40 --dp 2
```

在工具目录运行，将 `--dp` 设置为实际 DP 数。此例只占用 4 条未使用的前缀语料。后缀按请求生成一次并跨轮复用，各轮在公共前缀后插入不同的标记。脚本生成每轮的 JSONL，预热后单独计算每个正式轮次的命中率。实际命中率取决于分词、块对齐、路由和缓存驻留情况。

**一次预埋，手动修改并发。** 环境配置、逐次执行示例和结果解读见[一次预热，手动调整并发测试 50% 前缀命中](manual_prefix_concurrency.md)。在同一个运行中的推理服务上，先单独执行一次：

```bash
python3 aisbench_test.py --dataset /data/requests.jsonl --repeat_rate 0.5 --warmup_only --dp 2
```

准备好测量时单独执行下面的命令。以后每次只改 `--concurrency`，例如从 8 改到 32，再改到 64。每次调用默认只测一轮并单独采集命中率。

```bash
python3 aisbench_test.py --dataset /data/requests.jsonl --repeat_rate 0.5 --fresh_suffix \
    --concurrency 8 --output_len 16
```

保持数据集、tokenizer、前缀比例和 `--prefix_num` 一致。默认一个共享前缀，取数据集中最长请求的开头；等长输入共用相同的前半段，变长输入按各自长度取相应的前缀。设置多个前缀时按输入行轮流分组，每组选择自己的模板。每条请求的后半段由 GSM8K 词汇随机采样生成，保留原输入 token 总数，适合性能测试。省略 `--seed` 可以让独立调用使用新后缀，指定相同 seed 用于复现实验。预热和测量使用实际服务的 DP 配置；多 DP 指标通过 `config.py` 的 `POD_INFO` 采集。数据集内的公共前缀比例是构造目标，实际命中率由服务端指标给出。

已有 JSONL 也可只按轮替换三个标记字符：

```bash
python3 aisbench_test.py --dataset /data/requests.jsonl --repeat_rate 0.9 \
    --repeat 5 --output_len 16 --concurrency 40
```

每轮（含第一轮）均从原始 `question` 生成测量数据，只将边界处的标记换成三个随机英文字母或数字。可加 `--prefix_test --dp 2` 在正式测量前预热一次；可加 `--seed 123` 复现相同的标记序列。未指定 seed 时，各次运行独立随机。脚本将当前测量副本写在 `DATASET_PATH/custom-prefix-*/measurement.jsonl`，每轮分别记录指标。

本工具新生成的前缀数据集会在每行记录 `prefix_marker_span: [start, end]`（字符下标，左闭右开），可精确替换原标记，即使旧标记有多个字符组成一个 token。缺少该字段时，用模型的 fast tokenizer 对每行原文分词，以第 `floor(token数 × repeat_rate)` 个 token 的起点（从 0 计数）作为边界，替换此处三个字符。旧文件若用三个随机 **token** 作为标记且需精确保留两侧文本，可在 JSONL 中补充真实的字符区间。自定义数据集省略 `--repeat_rate`、设为 0 或 1 时按原文重放。

4、测试2k/2k带前缀的gsm8k数据集性能，前缀个数3，数据集前缀重复率73%，不预热前缀直接跑完整数据集

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --dataset_type prefix_cache --repeat_rate 73% --seed 200 --prefix_num 3
`

5、测试8k~128k**不定长**，平均32k，带前缀的gsm8k数据集性能，数据集前缀重复率90%，dp 2，**先预热前缀**

`
python3 aisbench_test.py --input_len 32768 --output_len 300 --data_num 32 --concurrency 8 --request_rate 0 --dataset_type prefix_cache --repeat_rate 90% --prefix_test --dp 2 --length_mean 32768 --length_std 49152 --length_min 8192 --length_max 131072
`

6、测试指定数据集性能（仅限**gsm8k**格式）

`
python3 aisbench_test.py --dataset "/mnt/path_to_dataset/medium2.jsonl" --output_len 20 --concurrency 1024
`

7、测试指定数据集精度（仅限**gsm8k**格式）

`
python3 aisbench_test.py --dataset "/mnt/path_to_dataset/precision_dataset.jsonl" --output_len 1024 --concurrency 64 --request_rate 4 --test_accuracy
`

8、测试2k/2k带前缀的gsm8k数据集性能，前缀个数3，数据集前缀重复率90%，**先预热前缀**（仅限**gsm8k**格式），使用回文顺序的数据集，在压测前清理语料池

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --dataset_type prefix_cache --prefix_num 3 --repeat_rate 0.9  --prefix_test --reverse_dataset --reset_corpus
`

## 四、结果获取

1、性能结果获取（暂未支持精度结果获取，需在日志中查看）：
`aisbench_result.csv`

2、当前命令aisbench日志：
`aisbench.log`

3、已运行命令的aisbench日志：
`aisbench_all.log` 或者 `outputs/default/时间戳/aisbench.log`

4、命中率获取：
见打屏日志

## 五、语料池清理

生成数据集时，工具会从 `GSM8K.jsonl` 里逐条取**未使用**的文本作为前缀，已用行号记录在 `picked_ids.txt` 中。这个记录只增不减，而内置语料只有 1319 行，所以：

| prefix_num | 大约能跑多少次 |
| --- | --- |
| 1 | 1319 |
| 3 | 439 |
| 6 | 219 |

**记录用完时任务会直接失败**，所以请及时清理语料池。

清理方式：在压测命令中加：--reset_corpus 


# FAQ（常见问题）

## 1、出现ERROR日志：前缀池生成失败/生成数据集失败（语料已耗尽）

解决方案：清理语料池使用记录后重试

```
python3 aisbench_test.py --reset_corpus <其余参数保持不变>
```

或直接删除 `picked_ids.txt`。

## 2、加载tokenizer报错

解决方案：检查当前transformers版本是否适配模型，如GLM5需更新mindie/vllm镜像内transformers版本

## 3、ais_bench: error: unrecognized arguments: --num-warmups

解决方案：修改aisbench_test.py，搜索并删除 `--num-warmups 0`

※ `--num-warmups`参数为aisbench最新版本功能，使用时需配置为0，详情参考[aisbench github](https://github.com/AISBench/benchmark)官网，文档路径：docs/source_zh_cn/base_tutorials/all_params/cli_args.md

## 4、常用shell固定并发测试脚本

```
bs=(1 8 16 24 32 40 48 56)
for i in ${bs[@]}
do
        python3 aisbench_test.py --input_len 8192 --output_len 1 --data_num $(($i * 4)) --concurrency $i --request_rate 0 --dataset_type prefix_cache --repeat_rate 0.5  --seed $i --prefix_num 1 --prefix_test
done
```

## 5、打屏不显示prefix cache命中率信息

只有开启--prefix_test才会打印命中率信息，其余情况可参考【2）b.发送curl命令】在测试前后分别发送curl命令获取metrics信息，自行计算命中率，计算公式如下：

hit rate = (第二次查询prefix_cache_hits - 第一次查询prefix_cache_hits) / (第二次查询prefix_cache_queries - 第一次查询prefix_cache_queries)

------------解决方案分界线------------

1）检查config.py里的POD_INFO是否配置正确。

PD混部：配置主节点的IP和PORT。

PD分离：配置P节点的IP和对应DP域的PORT

2）按照以下步骤手动验证是否能正确获取vllm metrics信息

a. 关闭proxy代理
```
unset http_proxy
unset https_proxy
```
b. 发送curl命令
```
curl -s http://{ip_address}:{port}/metrics | grep prefix
```
正常情况返回vllm:prefix_cache_queries和vllm:prefix_cache_hits信息
