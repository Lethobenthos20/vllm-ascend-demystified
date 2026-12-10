"""HTTP/ASGI 与 tokenizer 用 token ID 列表替代；保留输入校验和流式结果边界。"""
from vllm.v1.request import Request
from vllm.sampling_params import SamplingParams


class OpenAIServing:
    # 绑定接收请求和返回结果的推理引擎。
    def __init__(self, engine):
        # self.engine：推理引擎
        self.engine = engine

    # 校验输入长度和采样参数，再将请求交给调度器。
    def add_request(self, request_id, prompt_token_ids, max_tokens=4, adapter="base", mm_hash="",
                    sampling_params=None):
        params = sampling_params or SamplingParams(max_tokens=max_tokens)
        max_tokens = params.max_tokens
        if not prompt_token_ids or len(prompt_token_ids) + max_tokens > self.engine.c.max_length:
            raise ValueError("empty prompt or context window exceeded")
        req = Request(request_id, list(prompt_token_ids), max_tokens,
                      adapter=adapter, mm_hash=mm_hash, sampling=params)
        self.engine.scheduler.add_request(req)
        return req

    # 将 runner 结果转换为逐请求的增量输出。
    def stream(self, results):
        for row in results:
            yield {"request_id": row.work.request_id, "delta_token_ids": row.sampled,
                   "embedding": row.pooled}
