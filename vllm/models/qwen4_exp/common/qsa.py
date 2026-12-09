"""QSA = 索引器选组 + 原始 KV 稀疏 Attention；压缩索引用于找位置。
GBSA 是 Ascend 的分组稀疏计算实现，不是把压缩 K 当成完整 V。
"""
from vllm_ascend.models.qwen4_exp.attention_dispatch import dispatch_qsa


class QSAAttention:
    def __init__(self, config, backend, parallel, quant, hisparse=None):
        self.c, self.b, self.p, self.q, self.hot = config, backend, parallel, quant, hisparse

    def forward(self, x, positions, meta, is_prefill, layer):
        proj = self.p.column_linear(x, f"layers.{layer}.qkv_gate", self.q)
        q = self.b.emit("QK_norm_partial_MRoPE.query", proj, positions)
        k = self.b.emit("QK_norm_partial_MRoPE.key", proj, positions)
        v = self.b.emit("split.value", proj)
        raw_kv = self.q.cache_write(self.b.emit("pack_KV", k, v))
        written = (self.hot.write(raw_kv, meta) if self.hot else
                   self.b.emit("QSA.store_raw_KV", raw_kv, meta))
        self.last_kv_write = written  # layerwise 存储消费真实写入依赖，而非 hidden states
        index_k = self.b.emit("QSA.indexer_key_projection", x)
        groups = self.b.emit("QSA.compress_complete_groups", index_k, meta,
                             ratio=4, carry="partial group across chunks, committed states only")
        index_q = self.b.emit("QSA.indexer_query_projection", x)
        score = self.b.emit("QSA.indexer_scores", index_q, groups)
        selected = self.b.emit("QSA.causal_topk_groups_plus_tail", score, positions,
                               exclude="future positions and padding", budget="configured index budget")
        if self.hot:
            physical = self.hot.resolve(selected, written, meta, is_prefill)
        else:
            physical = self.b.emit("QSA.groups_to_raw_KV_rows", selected, written, meta)
        attended = dispatch_qsa(self.b, q, physical, is_prefill)
        if self.p.c.dcp > 1:
            attended = self.p.merge_dcp_attention(attended,
                self.b.emit("local_max", attended), self.b.emit("local_sum", attended))
        gated = self.b.emit("multiply_sigmoid_output_gate", attended, proj)
        return self.p.row_linear(gated, f"layers.{layer}.o_proj", self.q, reduce=not self.p.c.sp)
