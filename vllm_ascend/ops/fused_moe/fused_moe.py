"""MoE：router -> TopK -> 物理映射 -> dispatch -> grouped MLP -> combine。
shared expert 不参与 TopK，结果单独加回。权重仍由同一个 Quantization 选择。
"""
class FusedMoE:
    # 绑定 MoE 的配置、并行、量化和 EPLB 状态。
    def __init__(self, config, backend, parallel, quant, eplb):
        # self.c：配置
        # self.b：符号后端
        # self.p：并行组
        # self.q：量化器
        # self.lb：负载均衡
        self.c, self.b, self.p, self.q, self.lb = config, backend, parallel, quant, eplb

    # 执行路由、TopK、专家派发、分组 MLP、合并及共享专家加回。
    def forward(self, x, layer):
        logits = self.b.emit("router.fp32_linear", x, layer=layer, experts=self.c.experts)
        probs = self.b.emit("softmax", logits)
        ids = self.b.emit("topk_ids", probs, k=self.c.top_k)
        weights = self.b.emit("topk_weights_normalize", probs, ids)
        physical = self.lb.route(ids)
        self.lb.record(ids)
        packed = self.b.emit("MoE.permute_duplicate_tokens", x, physical,
                             metadata="counts, permutation, original_token_id, topk_lane")
        if self.c.parallel.ep:
            packed = self.p.collective("all_to_all_dispatch_or_MC2", packed, "ep")
        # Quant method 选中 grouped GEMM 变体；这里重用 linear 边界表示分组 GEMM。
        gate_up = self.q.linear(packed, f"layers.{layer}.experts.w13", grouped=True)
        activated = self.b.emit("SwiGLU", gate_up, formula="silu(gate)*up")
        local = self.q.linear(activated, f"layers.{layer}.experts.w2", grouped=True)
        if self.c.parallel.ep:
            local = self.p.collective("all_to_all_combine_or_MC2", local, "ep")
        routed = self.b.emit("MoE.unpermute_weighted_sum", local, weights,
                             formula="out[t] = sum_k weight[t,k] * expert[t,k]")
        shared = self.q.linear(x, f"layers.{layer}.shared.w13")
        shared = self.q.linear(self.b.emit("SwiGLU", shared), f"layers.{layer}.shared.w2")
        shared_gate = self.b.emit("sigmoid_shared_gate", x)
        return self.b.emit("MoE.routed_plus_shared", routed, shared, shared_gate)
