"""QSA = 索引器选组 + 原始 KV 稀疏 Attention；压缩索引用于找位置。
GBSA 是 Ascend 的分组稀疏计算实现，不是把压缩 K 当成完整 V。
"""
from vllm_ascend.models.qwen4_exp.attention_dispatch import dispatch_qsa


class QSAAttention:
    # 绑定 QSA 投影、并行、量化和可选热缓存。
    def __init__(self, config, backend, parallel, quant, hisparse=None):
        # self.c：配置
        # self.b：符号后端
        # self.p：并行组
        # self.q：量化器
        # self.hot：热缓存后端
        self.c, self.b, self.p, self.q, self.hot = config, backend, parallel, quant, hisparse

    # 串联 QSA 投影、KV 写入、压缩索引选择与稀疏注意力。
    def forward(self, x, positions, meta, is_prefill, layer):
        # QKV 的 token 行对应 x 的原始位置；PCP token 分片不会重置 RoPE 位置。
        # 本教学骨干不展开全部 PCP KV gather；数学/位置例子见 examples.tp_pcp_communication。
        proj = self.p.column_linear(x, f"layers.{layer}.qkv_gate", self.q)
        q = self.b.emit("QK_norm_partial_MRoPE.query", proj, positions)
        k = self.b.emit("QK_norm_partial_MRoPE.key", proj, positions)
        v = self.b.emit("split.value", proj)
        # 逻辑配对不意味着 K/V 字节已交织；普通缓存暴露独立 K/V 视图。
        raw_kv = self.q.cache_write(self.b.emit("QSA.logical_KV_pair", k, v,
                                               storage="separate K/V views; page layout is independent"))
        written = (self.hot.write(raw_kv, meta) if self.hot else
                   self.b.emit("QSA.store_raw_KV", raw_kv, meta))
        # self.last_kv_write：KV 写入依赖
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
        # 本地 Z[T_local,A/TP] 经 O 投影回 [T_local,D]，再按 TP/SP 规则归约。
        return self.p.row_linear(gated, f"layers.{layer}.o_proj", self.q, reduce=not self.p.c.sp)
