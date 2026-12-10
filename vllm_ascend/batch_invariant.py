"""批次不变性不是只设 seed：还需稳定数学算子、规约顺序和通信。
策略仅标记本 demo 可表达的选路，不能提供真实 NPU bitwise 保证。
"""
class BatchInvariantPolicy:
    # self.supported：支持算子集
    supported = {"matmul_bf16", "npu_quant_matmul", "HC.per_branch_GemmaRMSNorm",
                 "GDN.gated_RMSNorm", "causal_paged_attention"}

    # 为已覆盖算子选择批次无关的 tiling 与规约语义。
    def select(self, name, attrs):
        if name not in self.supported:
            return name, attrs
        return "BatchInvariant." + name, dict(attrs,
            tiling="token-row stable, independent of batch size/order",
            reduction="fixed reduction tree and deterministic collective algorithm")
