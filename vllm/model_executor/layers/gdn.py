"""Gated DeltaNet：prefill 可 chunk 并行，decode 用递推；都需 conv + SSM 状态。"""
class GatedDeltaNet:
    def __init__(self, backend, parallel, quant):
        self.b, self.p, self.q = backend, parallel, quant

    def forward(self, x, meta, is_prefill, layer):
        proj = self.p.column_linear(x, f"layers.{layer}.qkvz", self.q)
        conv = self.b.emit("GDN.causal_conv1d_prefill_or_update", proj, meta,
                           state="conv_state indexed by request")
        qkv = self.b.emit("GDN.split_and_L2_normalize_qk", conv)
        gates = self.p.column_linear(x, f"layers.{layer}.ba", self.q)
        out = self.b.emit("GDN.chunk_delta_rule" if is_prefill else "GDN.recurrent_delta_rule",
                          qkv, gates, meta,
                          recurrence="S'=alpha*S; S=S'+beta*k*(v-k^T*S'); y=q^T*S",
                          state="SSM matrix; speculative candidate states remain tentative")
        out = self.b.emit("GDN.gated_RMSNorm", out, proj)
        return self.p.row_linear(out, f"layers.{layer}.out", self.q, reduce=not self.p.c.sp)
