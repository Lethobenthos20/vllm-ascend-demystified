"""Ascend 复用 vLLM 档位/descriptor 策略，替换编译和 runtime。
Npugraph_ex 是编译期 FX 优化；ACLGraph 才是运行时 capture/replay。
"""
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager


class ACLGraphManager(CudaGraphManager):
    # self.runtime：图运行时
    # self.b：符号后端（继承）
    runtime = "ACL"

    # 选择 Ascend 编译后端并记录 Npugraph_ex 的 FX 优化。
    def compile(self, descriptor):
        fx = self.b.emit("Ascend.torch_compile_backend", mode=descriptor.cg_mode,
                         use_inductor=False, partition=descriptor.cg_mode == "PIECEWISE")
        return self.b.emit("Ascend.npugraph_ex_FX_optimize", fx, force_eager=True,
                           stage="compile only; capture belongs to ACLGraph")
