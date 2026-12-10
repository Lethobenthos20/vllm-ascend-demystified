"""SSM、Mamba、GDN：不追加逐 token K/V，而是递推固定形状的运行状态。

GDN 是 delta-rule 线性注意力，不等同于经典 Mamba SSM；vLLM 把它们放进相近的
Mamba/recurrent cache 生命周期，是因为它们都需要 conv/recurrent state 的保存与恢复。
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class RecurrentStateSpec:
    # self.name：教学名称
    name: str
    # self.components：跨 step 保存的状态组成
    components: tuple[str, ...]
    # self.prefill_operator：长序列 prefill 的并行/分块算子
    prefill_operator: str
    # self.decode_operator：单步 decode 的递推算子
    decode_operator: str
    # self.recurrence：状态更新的简化公式
    recurrence: str


# 返回不带模型专属卷积和选择性参数假设的通用 SSM 描述。
def ssm_spec():
    return RecurrentStateSpec(
        "SSM", ("ssm_state",), "scan_or_convolution", "recurrent_state_update",
        "h_t=A*h_(t-1)+B*x_t; y_t=C*h_t+D*x_t")


# 返回 Mamba/Mamba2 的卷积历史与 SSM state 描述。
def mamba_spec():
    return RecurrentStateSpec(
        "Mamba", ("conv_history", "ssm_state"), "selective_scan_or_SSD_chunk_scan",
        "causal_conv_update_plus_ssm_step",
        "input-dependent selective SSM; Mamba2 prefill may use SSD dual form")


# 返回 Gated DeltaNet 的卷积历史与矩阵状态描述。
def gdn_spec():
    return RecurrentStateSpec(
        "GDN", ("conv_history", "delta_matrix_state"), "chunk_gated_delta_rule",
        "recurrent_gated_delta_rule",
        "S'=alpha*S; S=S'+beta*k*(v-k^T*S'); y=q^T*S")


class RecurrentStateLayer:
    # 绑定符号后端和一种 recurrent-state 语义。
    def __init__(self, backend, spec):
        # self.b：符号后端
        # self.spec：状态组成和 prefill/decode 更新公式
        self.b, self.spec = backend, spec

    # 从请求槽读取运行态，执行 prefill/decode，并保存最终态、边界 checkpoint 和投机候选态。
    def forward(self, hidden, metadata, is_prefill, speculative_tokens=0):
        previous = self.b.emit(f"{self.spec.name}.read_running_state", metadata,
                               components=self.spec.components,
                               state_shape="fixed; independent of sequence length")
        projected = self.b.emit(f"{self.spec.name}.input_projection", hidden)
        if "conv_history" in self.spec.components:
            projected = self.b.emit(f"{self.spec.name}.causal_conv_prefill_or_update",
                                    projected, previous)
        operator = self.spec.prefill_operator if is_prefill else self.spec.decode_operator
        output = self.b.emit(f"{self.spec.name}.{operator}", projected, previous, metadata,
                             recurrence=self.spec.recurrence)
        if speculative_tokens:
            self.b.emit(f"{self.spec.name}.keep_speculative_candidate_states", output,
                        count=speculative_tokens,
                        reason="state is not reversible; validation may accept any prefix")
        self.b.emit(f"{self.spec.name}.commit_final_or_boundary_state", output, metadata,
                    policy="step final state; optional internal prefill checkpoint")
        return output
