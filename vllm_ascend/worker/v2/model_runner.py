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
    def __init__(self, config, backend, lifecycle, rank=0):
        parallel = ParallelState(config, backend, rank)
        quant = Quantization(config, backend)
        self.eplb = EPLBState(config, backend)
        hot = HiSparseCache(backend) if config.hisparse else None
        if config.sparse_kv_offload:
            hot = SparseKVOffloadManager(backend)
        model = Qwen4ExpForConditionalGeneration(config, backend, parallel, quant, self.eplb, hot)
        # 实际 loader 遍历所有本 rank 持有的 parameter；示意只记录一次。
        quant.process_weights_after_loading("local_rank_weights")
        super().__init__(config, backend, model, parallel,
                         ACLGraphManager(config, backend), PCPManager(config, backend), lifecycle)

    def execute_model(self, schedule, intermediates=None, embeddings=None):
        self.b.emit("Ascend.before_execute", actions="retire D2H, finish preemption stores before block reuse")
        output = super().execute_model(schedule, intermediates, embeddings)
        self.b.emit("Ascend.after_execute", actions="record completion event, retain outputs until D2H done")
        return output
