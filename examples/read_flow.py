"""阅读入口：python -m examples.read_flow [scenario]；打印符号图，无 NPU/权重依赖。"""
import sys
from vllm.config import VllmConfig, ParallelConfig
from vllm.demo_backend import SymbolicBackend
from vllm.v1.engine.core import EngineCore
from vllm.entrypoints.openai.api_server import OpenAIServing
from vllm.multimodal.processing import MultiModalProcessor
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.connector import EncoderConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector import HybridConnector
from dataclasses import replace


# 解析场景名并运行对应的核心推理链路与符号轨迹。
def main(scenario="basic"):
    c, b = VllmConfig(), SymbolicBackend()
    if scenario == "spec":
        c.speculative_tokens = 2
    elif scenario == "hisparse":
        c.hisparse = True
    elif scenario == "offload":
        c.sparse_kv_offload = True
    elif scenario == "eplb":
        c.eplb = True
        c.parallel = ParallelConfig(tp=2, dp=2, ep=True)
    elif scenario == "parallel":
        c.parallel = ParallelConfig(tp=2, pp=2, dp=2, ep=True, sp=True)
    elif scenario == "pcp":
        c.parallel = ParallelConfig(tp=2, pcp=2)
    elif scenario == "dcp":
        c.parallel = ParallelConfig(tp=2, dcp=2)
    elif scenario == "pool":
        c.task = "pool"
    elif scenario == "pool-mean":
        c.task, c.pool_method = "pool", "MEAN"
        c.chunk_size = c.token_budget = 16
    elif scenario == "async":
        c.async_scheduling = True
    elif scenario == "adapters":
        c.lora = c.structured_output = c.weight_offload = c.dual_batch_overlap = True
    elif scenario == "epd":
        # 模拟 E->P->D 的控制依赖，不运行三个真正服务。
        mm = MultiModalProcessor(b)
        ec, kv = EncoderConnector(b), HybridConnector(b)
        feature = mm.encode("image-A", "pixels")
        ticket = ec.send("image-A", feature)
        feature = ec.receive(ticket, "image-A")
        embeds, _ = mm.merge([10, 11, 12, 13], "image-A", feature)
        c.role = "prefill"
        engine = EngineCore(c, b)
        api = OpenAIServing(engine)
        req = api.add_request("epd-request", [10, 11, 12, 13], max_tokens=1, mm_hash="image-A")
        engine.executor.embeddings[req.request_id] = embeds
        engine.run()
        ticket = engine.transfer_tickets[req.request_id]
        decode = EngineCore(replace(c, role="decode"), b)
        dreq = OpenAIServing(decode).add_request(req.request_id, req.prompt, max_tokens=4, mm_hash="image-A")
        dreq.remote_kv_ready = False
        blocks = decode.cache.allocate_slots(dreq, len(dreq.prompt))
        kv.import_decode(ticket, blocks)
        # 数据面 completion -> 调度面可运行；source pin 在 ACK 后释放。
        engine.connector.release_source(req.request_id)
        dreq.remote_kv_ready = True
        dreq.computed = len(dreq.prompt)
        dreq.output = list(req.output)
        dreq.status = "RUNNING"
        decode.scheduler.waiting.remove(dreq)
        decode.scheduler.running.append(dreq)
        decode.run()
        b.dump()
        return
    elif scenario not in ("basic", "prefix", "lifecycle"):
        raise ValueError("basic/prefix/spec/hisparse/offload/eplb/parallel/pcp/dcp/pool/pool-mean/async/adapters/epd/lifecycle")
    engine = EngineCore(c, b)
    api = OpenAIServing(engine)
    requests = [api.add_request("A", [10, 11, 12, 13, 14, 15, 16, 17])]
    if scenario == "async":
        requests.append(api.add_request("B", [20, 21, 22, 23]))
    if scenario == "prefix":
        # A 完成后再提交 B，确保复用的是已经计算并发布的前缀。
        while requests[0].status != "FINISHED":
            engine.step()
        requests.append(api.add_request("B", [10, 11, 12, 13, 14, 15, 18, 19]))
    engine.run()
    if scenario == "lifecycle":
        engine.executor.workers[0].lifecycle.sleep()
        engine.executor.workers[0].lifecycle.wake()
    b.dump()
    for req in requests:
        print(req.request_id, req.status, "symbolic token IDs:", req.output)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "basic")
