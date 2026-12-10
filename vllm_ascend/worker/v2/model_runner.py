"""Ascend 接入继承 MRV2 主链，只替换设备有关的部件和执行前后钩子。"""
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.distributed.parallel_state import ParallelState
from vllm.models.qwen4_exp.amd.model import Qwen4ExpForConditionalGeneration
from vllm_ascend.quantization.modelslim_config import Quantization
from vllm_ascend.distributed.eplb.eplb_state import EPLBState
from vllm_ascend.hisparse.backend import HiSparseCache
from vllm_ascend.compilation.acl_graph import ACLGraphManager
from vllm_ascend.worker.v2.pcp_manager import PCPManager
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import SparseKVOffloadManager


class NPUModelRunner(GPUModelRunner):
    # self.b：符号后端（继承）
    # 选择 Ascend 算子和缓存后端，再初始化通用 MRV2 主链。
    def __init__(self, config, backend, lifecycle, rank=0):
        parallel = ParallelState(config, backend, rank)
        quant = Quantization(config, backend)
        # self.eplb：专家均衡器
        self.eplb = EPLBState(config, backend)
        hot = HiSparseCache(backend) if config.hisparse else None
        if config.sparse_kv_offload:
            hot = SparseKVOffloadManager(backend)
        model = Qwen4ExpForConditionalGeneration(config, backend, parallel, quant, self.eplb, hot)
        # 实际 loader 遍历所有本 rank 持有的 parameter；示意只记录一次。
        quant.process_weights_after_loading("local_rank_weights")
        super().__init__(config, backend, model, parallel,
                         ACLGraphManager(config, backend), PCPManager(config, backend), lifecycle)

    # 在通用输入批次上补充 Ascend query、长度与 slot padding。
    def prepare_inputs(self, schedule, descriptor):
        batch = super().prepare_inputs(schedule, descriptor)
        device_starts, device_kv_lens = list(batch.query_start_loc), list(batch.seq_lens)
        tail = batch.num_tokens_after_padding - batch.num_tokens
        if tail and descriptor.uniform_token_count is not None:
            q = descriptor.uniform_token_count
            device_starts = [i * q for i in range(batch.num_reqs_after_padding + 1)]
        elif tail:
            device_starts.append(batch.num_tokens_after_padding)
            device_kv_lens.append(0)  # padding queries 使用额外 zero-KV dummy sequence
        self.b.emit("Ascend.prepare_backend_padding_and_graph_parameters",
                    actual_tokens=batch.num_tokens, graph_capacity=batch.num_tokens_after_padding,
                    effective_query_starts=batch.query_start_loc, device_query_starts=device_starts,
                    device_kv_lens=device_kv_lens, padded_slot_mapping=[-1] * tail,
                    order="DP descriptor sync -> PCP partition/local layout -> backend-specific padding",
                    protect="zero-length dummy requests, PAD_SLOT=-1, restore valid sampling rows")
        return batch

    # 在通用 MRV2 执行前后插入 Ascend 传输与完成事件钩子。
    def execute_model(self, schedule, intermediates=None, embeddings=None):
        self.b.emit("Ascend.before_execute", actions="retire D2H, finish preemption stores before block reuse")
        output = super().execute_model(schedule, intermediates, embeddings)
        self.b.emit("Ascend.after_execute", actions="record completion event, retain outputs until D2H done")
        return output
