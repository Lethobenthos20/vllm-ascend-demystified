# 数据集文件夹
DATASET_PATH = "/mnt/share/xxx/code_qwen38next_case_1028/aisbench_auto_tools_prefix-master/gsm8k"
# aisbench 工作路径, 为 git clone aisbench 后得到的 benchmark 目录的绝对路径
# 可通过命令 `pip show ais-bench-benchmark | grep Location` 查询, 这个代码中和数据集挂钩,得到的结果直接贴进来，不加任何东西
# WORK_PATH = "/usr/local/python3.11.10/lib/python3.11/site-packages"
WORK_PATH = "/mnt/share/xxx/code_qwen38next_case_1028/benchmark"
# ais_bench 源码根目录，用于 Python 模块导入
# AIS_BENCH_PYTHON_PATH = "/usr/local/python3.11.10/lib/python3.11/site-packages"
AIS_BENCH_PYTHON_PATH = "/mnt/share/xxx/code_qwen38next_case_1028/benchmark"
# 服务化配置的模型名称
MODEL_NAME = "qwen38-flash-next-a3-profile"
# 模型权重路径, 用于读取 tokenizer
MODEL_PATH = "/mnt/share/xxx/Qwen38-1029/quant_new_w4a8_20261031/round_1/quantized"  # w4a8
# 请求目的 IP
HOST_IP = "127.0.0.1"
# 请求目的端口，测试纯P给P发，纯D给中间代理proxy或者coordinator发送，coordinator：https://gitcode.com/Ascend/MindIE-Motor/blob/master/docs/zh/user_guide/deployment/vllm_ascend_coordinator.md 
HOST_PORT = "25570"

# 如果使用稳态测试请将该字段设置为 "stable_stage"
DEFAULT_PERFORMANCE_TEST = "default_perf"
