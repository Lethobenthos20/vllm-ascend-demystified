import os, errno
import argparse
import re
import logging
import subprocess
import urllib.error
import urllib.request
from process_dataset import create_data
from config import *
from save_file import get_data, save_csv, save_log
from gen_multi_prefix_dataset import ensure_dir,create_multi_prefix_dataset,parse_prefix_ratio
logging.getLogger().setLevel(logging.INFO)


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_len', type=int, default=3500, help="input token length")
    parser.add_argument("--output_len", type=str, default="1500", help="output token length")
    parser.add_argument("--data_num", type=int, default=8192, help="dataset number")
    parser.add_argument("--concurrency", type=str, default="2048", help="max concurrency")
    parser.add_argument("--request_rate", type=str, default="0", help="request rate")
    parser.add_argument("--test_type", type=str, default="stream", help="text or stream")
    parser.add_argument("--dataset", type=str, default="none", help="dataset path")
    parser.add_argument("--repeat", type=int, default=1, help="number of test repeat times")
    parser.add_argument("--enable_think", action='store_true', default=False, help="enable thinking for ds v3.1")
    parser.add_argument("--test_accuracy", action='store_true', default=False, help="test accuracy")
    parser.add_argument("--npu_num", type=int, default=1, help="npu numbers")
    parser.add_argument("--dataset_type", type=str, default="normal", help="normal or prefix_cache")
    parser.add_argument("--prefix_num", type=int, default=1, help="prefix numbers")
    parser.add_argument("--repeat_rate", type=str, default="0", help="dataset repeat rate")
    parser.add_argument("--prefix_test", action='store_true', default=False, help="test prefix dataset firstly")
    parser.add_argument("--seed", type=int, default=1, help="dataset random seed")
    parser.add_argument(
        "--host_port",
        type=str,
        default=None,
        help="override config.py HOST_PORT for this benchmark invocation",
    )
    # 性能汇总模式：
    #   auto       - 优先稳态；CALC-DATA-002 时自动复用结果做非稳态汇总。
    #   stable     - 只允许稳态；找不到稳态阶段时直接报错。
    #   non_stable - 直接进行非稳态全量汇总。
    parser.add_argument(
        "--summarizer_mode",
        choices=("auto", "stable", "non_stable"),
        default="auto",
        help=(
            "performance summarizer: auto tries stable_stage and falls back to "
            "default_performance; stable requires stable_stage; non_stable uses "
            "default_performance directly"
        ),
    )
    return parser.parse_args()

def symlink_force(target, link_name):
    target = os.path.abspath(target)
    logging.info(f"make symlink: {link_name} ==> {target}")
    try:
        os.symlink(target, link_name)
    except OSError as e:
        if e.errno == errno.EEXIST:
            os.remove(link_name)
            os.symlink(target, link_name)
        else:
            raise e

def create_gsm8k_dataset(dataset_type, input_len, data_num, model_path, dataset_path, prefix_num, repeat_rate, seed):
    if not os.path.exists(dataset_path):
        logging.error(f"dataset work path {dataset_path} not exist. please create it first.")
        exit(0)
    
    base_name = os.path.basename(os.path.normpath(model_path))       
    if dataset_type == "prefix_cache":
        prefix_jsonl_path,dataset_jsonl_path = create_multi_prefix_dataset(data_num, prefix_num, input_len, repeat_rate, model_path, seed, dataset_path)
        logging.info("[完成] 数据集已生成：")
        logging.info(f"  - 公共前缀：{prefix_jsonl_path}  (行数={prefix_num})")
        logging.info(f"  - 数据集：  {dataset_jsonl_path} (行数={data_num})")
        logging.info("[信息] 配置：")
        logging.info(f"  tokens(单条长度)={input_len}, prefix_ratio(前缀重复率)={repeat_rate}")
        return prefix_jsonl_path,dataset_jsonl_path
    else:
        dataset_name = "GSM8K-in" + str(input_len) + "-bs" + str(data_num) + "-" + base_name + ".jsonl"
        logging.info(f"dataset_name: {dataset_name}")
        src_file = os.path.join(dataset_path, dataset_name)
        # 判断数据集是否存在
        if not os.path.exists(src_file):
            logging.warning(f"Dataset {dataset_name} is not exist. Start create dataset")
            create_data(input_len, data_num, model_path, dataset_path)
            logging.info(f"Dataset {dataset_name} created.")
        else:
            logging.info(f"Dataset {dataset_name} exist.")
        return "",src_file

def check_service_ready():
    url = f"http://{HOST_IP}:{HOST_PORT}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            if response.status != 200:
                raise RuntimeError(f"model service returned HTTP {response.status}: {url}")
    except (OSError, urllib.error.URLError) as error:
        raise RuntimeError(f"model service is not reachable at {url}; start vLLM before running benchmark") from error


def generate_aisbench_command(performance_summarizer):
    python_path = f"PYTHONPATH={AIS_BENCH_PYTHON_PATH}:$PYTHONPATH"

    if test_accuracy:
        ais_bench_cmd = (
            f"{python_path} ais_bench "
            "--models vllm_api_chat_temp "
            "--datasets gsm8k_gen_0_shot_cot_str_perf "
            "--dump-eval-details"
        )
    else:
        ais_bench_cmd = (
            f"{python_path} ais_bench "
            "--models vllm_api_chat_temp "
            "--datasets gsm8k_gen_0_shot_cot_str_perf "
            f"--mode perf --summarizer {performance_summarizer} "
            "--num-warmups 0 --debug 2>&1 | tee aisbench.log"
        )
    return ais_bench_cmd


def run_aisbench(command):
    try:
        subprocess.run(["bash", "-o", "pipefail", "-c", command], check=True)
        return
    except subprocess.CalledProcessError:
        if summarizer_mode != "auto" or "--summarizer stable_stage" not in command:
            raise

        log_path = "aisbench.log"
        try:
            with open(log_path, encoding="utf-8", errors="replace") as log_file:
                log_content = log_file.read()
        except OSError:
            raise

        if "CALC-DATA-002" not in log_content:
            raise

        matches = re.findall(
            r"Current exp folder:\s+\S+/(\d{8}_\d{6})",
            log_content,
        )
        if not matches:
            raise RuntimeError(
                "stable-stage summarization failed, but the AISBench reuse ID "
                "could not be found in aisbench.log"
            )

        reuse_id = matches[-1]
        fallback_command = command.replace(
            "--summarizer stable_stage",
            f"--summarizer {DEFAULT_PERFORMANCE_TEST} --reuse {reuse_id}",
            1,
        )
        logging.warning(
            "AISBench could not identify a stable stage for run %s; "
            "reusing its completed responses with the %s summarizer.",
            reuse_id,
            DEFAULT_PERFORMANCE_TEST,
        )
        subprocess.run(
            ["bash", "-o", "pipefail", "-c", fallback_command],
            check=True,
        )

def generate_test_dataset(src_file, dst_dir):
    dst_file = os.path.join(dst_dir, "test.jsonl")
    logging.info(f"src_file: {src_file}")
    logging.info(f"dst_file: {dst_file}")
    # 使用软连接
    symlink_force(src_file, dst_file)
    return

def save_result(request_rate, npu_num):
    aisbench_log_dir = "aisbench.log"
    filename = "aisbench_result.csv"
    ans, log_dir=get_data(aisbench_log_dir,request_rate,npu_num)
    save_log(aisbench_log_dir, log_dir)
    save_csv(ans, filename)

if __name__ == '__main__':
    args = parse_arguments()
    input_len = args.input_len
    output_len = args.output_len
    data_num = args.data_num
    concurrency = args.concurrency
    request_rate = args.request_rate
    test_type = args.test_type
    dataset_path_input = args.dataset
    test_times = args.repeat
    enable_think = args.enable_think
    test_accuracy = args.test_accuracy
    npu_num = args.npu_num
    prefix_num = args.prefix_num
    repeat_rate = parse_prefix_ratio(args.repeat_rate)
    prefix_test = args.prefix_test
    dataset_type = args.dataset_type
    seed = args.seed
    summarizer_mode = args.summarizer_mode
    if args.host_port is not None:
        HOST_PORT = args.host_port

    logging.info(f"input token length: {input_len}")
    logging.info(f"output token length: {output_len}")
    logging.info(f"number of dataset: {data_num}")
    logging.info(f"concurrency: {concurrency}")
    logging.info(f"request rate: {request_rate}")
    logging.info(f"test type: {test_type}")
    logging.info(f"test_times: {test_times}")
    logging.info(f"v3.1 enable_think: {enable_think}")
    logging.info(f"accuracy test: {test_accuracy}")
    logging.info(f"npu numbers: {npu_num}")
    logging.info(f"prefix numbers: {prefix_num}")
    logging.info(f"dataset repeat rate: {repeat_rate}")
    logging.info(f"test prefix dataset: {prefix_test}")
    logging.info(f"dataset type: {dataset_type}")
    logging.info(f"seed: {seed}")
    logging.info(f"performance summarizer mode: {summarizer_mode}")
    logging.info(f"service endpoint: http://{HOST_IP}:{HOST_PORT}")


    check_service_ready()

    # logging.info(f"test stable performance: {stable_test}")

    # 区分流式和非流式
    if test_type == "text":
        api_test_type = "VLLMCustomAPIChat"
        api_test_abbr = "vllm-api-general-chat"
    elif test_type == "stream":
        api_test_type = "VLLMCustomAPIChatStream"
        api_test_abbr = "vllm-api-stream-chat"
    else:
        api_test_type = "VLLMCustomAPIChatStream"
        api_test_abbr = "vllm-api-stream-chat"

    if dataset_path_input == "none":
        src_file_prefix,src_file_data = create_gsm8k_dataset(dataset_type, input_len, data_num, MODEL_PATH, DATASET_PATH, prefix_num, repeat_rate, seed)
    else:
        # 指定数据集路径逻辑
        if not os.path.exists(dataset_path_input):
            logging.error(f"Dataset {dataset_path_input} is not exist.")
            exit(0)
        src_file_data = dataset_path_input
        src_file_prefix = ""

    dst_dir = os.path.join(WORK_PATH, "ais_bench/datasets/gsm8k")

    # 判断 aisbench 的 gsm8k 文件夹是否存在在
    if not os.path.exists(dst_dir):
        logging.info("dataset work path not exist. creating.")
        os.makedirs(dst_dir)
        logging.info("dataset work path created.")
    # 判断 aisbench 的 gsm8k 文件夹是否存在在 train.jsonl 文件
    train_dataset = os.path.join(dst_dir, "train.jsonl")
    if not os.path.exists(train_dataset):
        logging.info("train dataset not exist. creating.")
        file = open(train_dataset, 'w')
        file.close()
        logging.info("train dataset created.")

    # 修改请求配置文件
    file_default = open("default_api.py", 'r+')
    file_temp = open("temp_api.py", 'w+')
    logging.info("Api config file:")
    for ss in file_default.readlines():
        tt = re.sub("model_path_for_replace", MODEL_PATH, ss)
        tt = re.sub("model_name_for_replace", MODEL_NAME, tt)
        tt = re.sub("rr_for_replace", request_rate, tt)
        tt = re.sub("test_type_for_replace", api_test_type, tt)
        tt = re.sub("test_abbr_for_replace", api_test_abbr, tt)
        tt = re.sub("ip_for_replace", HOST_IP, tt)
        tt = re.sub("port_for_replace", HOST_PORT, tt)
        tt = re.sub("outputlen_for_replace", output_len, tt)
        tt = re.sub("concurrency_for_replace", concurrency, tt)
        if test_accuracy:
            generation_kwargs = "temperature=0.6,\n\t\t\ttop_p = 0.95"
        else:
            generation_kwargs = "temperature=0,\n\t\t\tignore_eos=True"
        if enable_think:
            generation_kwargs = generation_kwargs + ",\n\t\t\tchat_template_kwargs={\"enable_thinking\": True}"
        tt = re.sub("generation_kwargs_for_replace", generation_kwargs.expandtabs(4), tt)
        print(tt, end='')
        file_temp.write(tt)
    file_default.close()
    file_temp.close()

    # 将请求配置文件软连接至 aisbench 工作目录下
    symlink_force(
        os.path.join(os.getcwd(), "temp_api.py"),
        os.path.join(WORK_PATH, "ais_bench/benchmark/configs/models/vllm_api/vllm_api_chat_temp.py")
    )
    
    
    # 生成 aisbench 命令
    performance_summarizer = (
        DEFAULT_PERFORMANCE_TEST
        if summarizer_mode == "non_stable"
        else "stable_stage"
    )
    ais_bench_cmd = generate_aisbench_command(performance_summarizer)
    prefix_warmup_cmd = generate_aisbench_command(DEFAULT_PERFORMANCE_TEST)
    logging.info(f"test start, use command: {ais_bench_cmd}")
    # 执行命令    
    if dataset_type == "prefix_cache":
        # 前缀数据集测试
        if prefix_test:
            logging.info(f"[开始] 前缀数据集测试")
            dst_file = generate_test_dataset(src_file_prefix, dst_dir)
            logging.info(f"prefix warmup, use command: {prefix_warmup_cmd}")
            run_aisbench(prefix_warmup_cmd)
            logging.info(f"[完成] 前缀数据集测试完成")
            # 保存前缀测试结果
            save_result(request_rate, npu_num)
            logging.info(f"[开始] 全量数据集测试")
            dst_file = generate_test_dataset(src_file_data, dst_dir)
            run_aisbench(ais_bench_cmd)
            logging.info(f"[完成] 全量数据集测试完成")
        else:
            logging.info(f"[开始] 全量数据集测试")
            dst_file = generate_test_dataset(src_file_data, dst_dir)
            run_aisbench(ais_bench_cmd)
            logging.info(f"[完成] 全量数据集测试完成")

    else:
        logging.info(f"[开始] 全量数据集测试")
        dst_file = generate_test_dataset(src_file_data, dst_dir)
        if test_times > 1:
            for test_time in range(test_times):
                logging.info(f"Execution rounds: {test_time + 1}")
                run_aisbench(ais_bench_cmd)
        else:
            run_aisbench(ais_bench_cmd)
        logging.info(f"[完成] 全量数据集测试完成")

    
    # 保存结果
    save_result(request_rate, npu_num)
