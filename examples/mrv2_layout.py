"""python -m examples.mrv2_layout：直接打印模式、档位、padding、spec/group，不加载设备。"""
from dataclasses import replace
from vllm.config import VllmConfig
from vllm.demo_backend import SymbolicBackend
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager, align_dp_descriptors
from vllm_ascend.compilation.acl_graph import ACLGraphManager
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.request import SchedulerOutput, Work
from vllm.v1.kv_cache_interface import build_cache_config
from vllm.v1.worker.gpu.attn_utils import init_attn_backend


# 打印图模式、捕获档位、padding 和缓存分组的具体例子。
def main():
    b, c = SymbolicBackend(), VllmConfig(graph="FULL_AND_PIECEWISE")
    for mode in ("NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"):
        manager = CudaGraphManager(replace(c, graph=mode), b)
        print(mode, "prefill:", manager.dispatch(7, True, 2, [4, 3]),
              "decode:", manager.dispatch(3, False, 3, [1, 1, 1]))
    manager = CudaGraphManager(c, b)
    desc = manager.dispatch(9, False, 3, [3, 3, 3])
    print("spec K=2 uniform decode:", desc)  # request bucket 4 × query 3 = capacity 12
    works = [Work(str(i), 0, 0, (1, 2, 2), False, False, (i,)) for i in range(3)]
    batch = InputBatch.prepare(SchedulerOutput(work=works), desc)
    print("real/capacity:", batch.num_tokens, batch.num_tokens_after_padding)
    print("query starts:", batch.query_start_loc, "KV lengths:", batch.seq_lens,
          "padding mask:", batch.is_padding)
    print("DP aligned:", align_dp_descriptors([
        manager.dispatch(3, False, 3, [1, 1, 1]), manager.dispatch(5, False, 5, [1] * 5)]))
    for cls in (CudaGraphManager, ACLGraphManager):
        graphs = cls(c, b)
        graphs.run(graphs.dispatch(3, False, 3, [1, 1, 1]), lambda: b.emit("example_forward"))
    cache = build_cache_config(c)
    for group in cache.groups:
        print("KV group:", group.id, group.manager, "page bytes:", group.page_size_bytes,
              "layers:", list(group.specs))
    for group in init_attn_backend(cache):
        print("Attention group:", group.kv_group_id, group.backend, group.layer_names)
    b.dump()


if __name__ == "__main__":
    main()
