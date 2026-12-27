# 实际使用的 AISBench 测试客户端

Status: dated — 2026-12-27；完整真实测试工具；按用户提供的源码目录和实际实验模板整理。

这组脚本向真实模型服务发送请求。[参数与实验解释](../../docs/rr-burstiness.md) 提供 RR、burstiness、并发、E2E 和指标口径。本仓库根目录的 vllm / vllm_ascend 是符号教学实现，不提供这里需要的真实服务。

## 文件对应

| 文件 | 内容 |
|---|---|
| aisbench_test.py | 实验入口，保留实际运行字节与 SHA-256 |
| save_file.py | 原始终端解析器，保留已知 rr=0 问题以便核对 |
| process_dataset.py / gen_multi_prefix_dataset.py | 完整的数据生成与公共前缀辅助模块，不包含数据内容 |
| build_aisbench_exact_token_dataset.py | 原版固定 token ID 数据转换脚本，内含特定 4×8192 token 用例的校验条件 |
| ignore_eos_ab_probe.py | 原版真实 HTTP 流式 ignore_eos 对照探针，使用前核对脚本中的模型、端口和输出上限 |
| test_performance.sh | 原版真实压测命令示例，参数需按当前模型与负载修改 |
| README.original.md | 用户原目录的完整使用说明，保留原始描述，参数细节以本目录核验说明为准 |
| default_api.py | 实测均匀发包模板，traffic_cfg=dict(burstiness=0)，关闭思考 |
| templates/default_api.b1.py | 实测随机发包模板，省略traffic_cfg，使用默认burstiness=1 |
| config.py | 实验实际配置格式及参数；路径中的用户标识替换为 xxx，按部署目录修改 |
| templates/config.original.py | 用户原工具目录中的完整配置，已脱敏 |
| templates/default_api.original.py | 用户原目录的 API 模板 |
| summarize_run.py | 新增离线读取器，从JSONL/SQLite复核延迟并标明实际RR，不是历史测试入口 |
| provenance.json | 原始文件SHA-256、发布文件SHA-256和实验AISBench关键模块哈希 |
| requirements.txt | 客户端基础依赖，AISBench本体另外准备 |

未提交模型、数据集、题库、原始问答、环境凭据和运行结果目录。原辅助文件中的通用示例路径不代表测试机配置。

## 准备环境

使用 Linux Bash、Python 3.12 和与实验匹配的 AISBench 环境。测试入口依赖 ais_bench 命令、pandas、numpy 和 transformers。完整 AISBench 不随本目录提供。

```bash
python -m pip install -r requirements.txt
command -v python
command -v ais_bench
python -c "from importlib.metadata import version; print(version('ais-bench-benchmark'))"
```

已核对的实验版 AISBench 为 3.1.20261013。需要准备一份可写的实际 AISBench 工作树，里面至少应有 ais_bench/benchmark/configs 和 ais_bench/datasets。config.py 的 WORK_PATH 指向包含 ais_bench 目录的根目录，不是可执行文件路径。其他版本先核对 traffic_cfg、burstiness=0 和 default_perf 是否支持。

将本目录复制到独立的可写运行目录后执行。多个客户端不能同时修改同一AISBench工作树。

```bash
# 先修改 config.py，填写真实模型和 AISBench 路径，例如：
# DATASET_PATH = "/datasets"
# WORK_PATH = "/opt/aisbench-benchmark"
# AIS_BENCH_PYTHON_PATH = WORK_PATH
# MODEL_NAME = "Qwen4-35B-A3B"
# MODEL_PATH = "/models/Qwen4-35B-A3B"
# HOST_IP = "127.0.0.1"
# HOST_PORT = "18475"
export DATASET=/path/to/authorized/test.jsonl

python -B verify_snapshot.py
python -u aisbench_test.py --help
```

使用已准备的数据路径，不会自动获得实验的固定15K数据。换分词器、聊天模板、数据顺序或输出长度都会改变工作负载。

## 选择到达方式

default_api.py 默认是实测的 burstiness=0 模板。与 request_rate 同级的配置如下。

```python
request_rate=rr_for_replace,
retry=2,
traffic_cfg=dict(burstiness=0),
```

测试 burstiness=1 时，将 templates/default_api.b1.py 复制为 default_api.py。也可在工作副本把上面的 burstiness 改为其他非负值。不要放入 generation_kwargs，那里控制生成参数。默认模板固定 enable_thinking=False，不要再同时传 --enable_think。

## 执行一次测试

在服务空闲时清空 prefix cache，再发起测试。reset_prefix_cache 是本实验 vLLM 服务的开发接口，须已有服务端支持；其他部署不要照搬接口。客户端本身不会启动或停止模型服务。

```bash
set -eo pipefail
BENCH_HOST="$(python -c 'from config import HOST_IP; print(HOST_IP)')"
BENCH_PORT="$(python -c 'from config import HOST_PORT; print(HOST_PORT)')"
base="http://$BENCH_HOST:$BENCH_PORT"
curl -fsS --noproxy '*' -H 'Content-Type: application/json' -d '{}' \
  "$base/reset_prefix_cache" >reset_before.json
curl -fsS --noproxy '*' "$base/metrics" >before.prom

python -u aisbench_test.py --input_len 15000 --dataset "$DATASET" \
  --host_port "$BENCH_PORT" --output_len 500 --data_num 20 \
  --concurrency 2 --request_rate 0.15 --test_type stream --npu_num 2 \
  --repeat 1 --summarizer_mode non_stable 2>&1 | tee terminal.log

curl -fsS --noproxy '*' "$base/metrics" >after.prom
curl -fsS --noproxy '*' -H 'Content-Type: application/json' -d '{}' \
  "$base/reset_prefix_cache" >reset_after.json
python summarize_run.py . --output normalized_summary.json
```

改 --concurrency 4 测四并发上限。输出1token只测纯P TTFT；输出500token同时测TTFT和Decode TPOT。每组使用独立目录并在前后清缓存。--summarizer_mode non_stable 汇总全量请求，避免20条短测试因无法识别稳态阶段而失败。

## 核对结果

1. 看 terminal.log 的 Target Rate 与 Traffic request rate / burstiness，核对生成的 temp_api.py。
2. 看实际成功/失败数、每条输入输出长度，以及是否有重试。
3. 保存 AISBench performances 下的 gsm8k_details.jsonl、db_data/*.db、gsm8k.json 和 gsm8k.csv。
4. 看实际 QPS、实际平均并发和请求重叠，不能只看 concurrency 配置。
5. 缓存命中率按 before.prom / after.prom 中 prefix_cache_hits_total 和 prefix_cache_queries_total 的增量计算。

旧save_file.py会把汇总CSV的rr列写成0。summarize_run.py读取生成配置中的真实RR，并在结果中保留legacy_csv_rr，不修改原始文件。它也能计算逐请求生命周期重叠，但客户端在途时间可能包含网络和排队，不能据此推断设备每一步的实际batch。

## 公开版与实测版的差异

aisbench_test.py、save_file.py、process_dataset.py、gen_multi_prefix_dataset.py 和两个API模板均按来源文件核对哈希。config.py保留实际使用的静态配置方式，用户标识改为xxx；原工具目录的配置另存templates/config.original.py。新增summarize_run.py、verify_snapshot.py、说明与依赖文件。来源和发布清单逐项记录差异，不宣称新增离线辅助脚本已做过真实NPU压测。

这是一组真实客户端代码，没有用符号推理或简化循环替代HTTP请求。原有的数据生成和终端正则解析逻辑保持原样，存在版本相关限制。优先传入已核对的数据集，性能结论以实际成功请求与逐请求时间戳为依据。

用户提供的源码文件全部按清单保留。目录中的数据集、输出目录、日志、CSV、旧配置备份和生成的temp_api.py不作为源码发布。更换配置后需要重新运行原脚本生成temp_api.py；不附带预生成的实际请求或数据。
