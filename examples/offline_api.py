"""python -m examples.offline_api：离线 generate 与 encode 共用原来的主链。"""
from vllm.config import VllmConfig
from vllm import LLM, SamplingParams


# 演示公开 generate、engine 复用及 encode 入口。
def main():
    with LLM() as llm:
        params = SamplingParams(max_tokens=3, top_k=2, top_p=0.9, prompt_logprobs=1)
        for req in llm.generate([[10, 11, 12, 13], [20, 21, 22, 23]], params):
            print("generate:", req.request_id, req.status, req.output)
        # 同一 engine 第二次调用，KV cache/worker 生命周期继续存在。
        print("reuse:", llm.generate([[30, 31, 32, 33]], params)[0].output)
        print("symbolic nodes:", len(llm.backend.nodes))
    with LLM(VllmConfig(task="pool")) as llm:
        req = llm.encode([[10, 11, 12, 13]])[0]
        print("encode:", req.status, req.pool_output)


if __name__ == "__main__":
    main()
