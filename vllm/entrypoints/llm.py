"""离线 API 与 online serving 汇合到同一个 EngineCore。
仅接受 token IDs；chat template/tokenizer 是上游输入处理边界，不另造模型。
"""
from vllm.config import VllmConfig
from vllm.demo_backend import SymbolicBackend
from vllm.entrypoints.openai.api_server import OpenAIServing
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.core import EngineCore


class LLM:
    # 创建可复用的教学推理引擎与输入适配器。
    def __init__(self, config=None, backend=None):
        # self.backend：符号后端
        self.backend = backend or SymbolicBackend()
        # self.engine：推理引擎
        self.engine = EngineCore(config or VllmConfig(), self.backend)
        # self.inputs：输入适配器
        self.inputs = OpenAIServing(self.engine)
        # self.sequence：请求序号
        self.sequence = 0

    # 批量提交 token 请求并驱动已有引擎直至完成。
    def _run(self, prompts, params):
        requests = []
        for prompt in prompts:
            self.sequence += 1
            requests.append(self.inputs.add_request(str(self.sequence), prompt, sampling_params=params))
        self.engine.run(shutdown_on_exit=False)
        # 为保持 demo 小，这里直接返回请求状态；上游另构造 RequestOutput 类型。
        return requests

    # 检查生成任务类型后执行离线自回归推理。
    def generate(self, prompts, sampling_params=None):
        if self.engine.c.task != "generate":
            raise ValueError("generate requires a generation runner")
        return self._run(prompts, sampling_params or SamplingParams())

    # 通过教学池化适配器执行离线编码。
    def encode(self, prompts):
        if self.engine.c.task != "pool":
            raise ValueError("encode requires the educational pooling adapter")
        return self._run(prompts, SamplingParams(max_tokens=1))

    # 等待任务完成并关闭引擎执行器。
    def close(self):
        self.engine.executor.shutdown()

    # 进入上下文管理时返回当前 LLM 实例。
    def __enter__(self):
        return self

    # 退出上下文管理时释放执行器资源。
    def __exit__(self, *exc):
        self.close()
