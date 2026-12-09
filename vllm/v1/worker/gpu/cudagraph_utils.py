"""通用图策略：配置 mode -> 具体 runtime mode -> 多维 capture descriptor。
CUDA 和 Ascend 使用相同概念；不同的是 compiler/runtime 与参数更新实现。
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class BatchExecutionDescriptor:
    cg_mode: str
    num_tokens: int  # 捕获/执行容量，不是真实业务 token 数
    num_reqs: int | None = None
    uniform_token_count: int | None = None
    max_query_len: int | None = None
    num_active_loras: int = 0
    num_ubatches: int = 1


def align_dp_descriptors(descriptors):
    """共享 EP 等 collective 的 DP rank 必须协商 mode/容量，包括零请求 rank。
    简化为所有 rank 使用共同安全 descriptor；真实 MRV2 还同步 active masks。
    """
    modes = {d.cg_mode for d in descriptors}
    if len({d.num_ubatches for d in descriptors}) != 1:
        raise ValueError("DP ranks must agree on microbatch/collective scheduling before graph dispatch")
    mode = "NONE" if "NONE" in modes else ("PIECEWISE" if "PIECEWISE" in modes else "FULL")
    queries = {d.uniform_token_count for d in descriptors if d.num_tokens}
    if mode == "FULL" and len(queries) > 1:
        mode = "NONE"  # 不假设不同 uniform query 的 FULL 图可以互换
    capacity = max(d.num_tokens for d in descriptors)
    reqs = max((d.num_reqs or 0) for d in descriptors)
    common = replace(descriptors[0], cg_mode=mode, num_tokens=capacity,
                     num_reqs=reqs if mode == "FULL" else None,
                     uniform_token_count=next(iter(queries), None) if mode == "FULL" else None,
                     num_active_loras=max(d.num_active_loras for d in descriptors),
                     max_query_len=max((d.max_query_len or 0) for d in descriptors) or None)
    return [common for _ in descriptors]


class CudaGraphManager:
    runtime = "CUDA"

    def __init__(self, config, backend):
        self.c, self.b, self.entries = config, backend, {}

    def dispatch(self, tokens, prefill, num_reqs=1, query_lens=None):
        query_lens = query_lens or ([tokens // num_reqs] * num_reqs if num_reqs else [])
        uniform = query_lens[0] if query_lens and len(set(query_lens)) == 1 else None
        decode = not prefill
        mode = self.c.graph
        if mode in ("FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"):
            mode = "FULL" if decode else ("PIECEWISE" if mode == "FULL_AND_PIECEWISE" else "NONE")
        # 后端能力约束 FULL，而非只根据用户传入字符串 capture。
        if self.c.graph_support == "NEVER":
            mode = "NONE"
        if mode == "FULL" and self.c.graph_support == "UNIFORM_BATCH" and not decode:
            mode = "PIECEWISE" if self.c.graph == "FULL_AND_PIECEWISE" else "NONE"
        if mode == "FULL" and decode and uniform is None and not self.c.adaptive_verification:
            mode = "PIECEWISE" if self.c.graph == "FULL_AND_PIECEWISE" else "NONE"
        if mode == "NONE" or tokens == 0:
            return BatchExecutionDescriptor("NONE", tokens)
        if mode == "FULL" and decode and uniform is not None and not self.c.adaptive_verification:
            # uniform decode 用 request 档位 × query_len；spec K=2 时 query_len=3。
            reqs = next((n for n in self.c.graph_request_buckets if n >= num_reqs), None)
            capacity = reqs * uniform if reqs is not None else None
        else:
            capacity = next((n for n in self.c.graph_buckets if n >= tokens), None)
            reqs = capacity if mode == "FULL" else None  # varlen 的保守 request capacity
            uniform = None
        if capacity is None or capacity > max(self.c.graph_buckets):
            return BatchExecutionDescriptor("NONE", tokens)
        return BatchExecutionDescriptor(mode, capacity, reqs, uniform,
            max(query_lens, default=0) if mode == "FULL" else None,
            int(self.c.lora), 2 if self.c.dual_batch_overlap else 1)

    def compile(self, descriptor):
        return self.b.emit("CUDA.torch_compile_and_partition", mode=descriptor.cg_mode,
                           boundary="attention eager break for PIECEWISE; whole supported model for FULL")

    def run(self, descriptor, forward):
        if descriptor.cg_mode == "NONE":
            return forward()
        if descriptor not in self.entries:
            compiled = self.compile(descriptor)
            warm = self.b.emit(f"{self.runtime}.warmup_static_buffers", compiled,
                               descriptor=descriptor, addresses="stable input/output/workspace")
            self.entries[descriptor] = self.b.emit(f"{self.runtime}.capture", warm)
        static = self.entries[descriptor]
        copied = self.b.emit(f"{self.runtime}.copy_runtime_inputs", static)
        self.b.emit(f"{self.runtime}.update_metadata_before_replay", copied,
                    actual="lengths, block tables, slot maps; padding never changes scheduler counts")
        self.b.emit(f"{self.runtime}.replay_full" if descriptor.cg_mode == "FULL"
                    else f"{self.runtime}.replay_pieces_with_eager_boundaries", static)
        # 为看清调用，本符号后端每次展开 forward；实际 graph replay 不再重走 Python。
        return forward()
