"""改变可见 KV 集合的注意力：滑窗、索引稀疏、Cross-Attention 与 sink。"""


class AttentionPatterns:
    # 绑定符号后端；各方法是独立机制，不声明它们能在任意模型中随意组合。
    def __init__(self, backend):
        # self.b：符号后端
        self.b = backend

    # 只允许 query 访问最近 window 个因果 token，较老 KV 可按层策略回收。
    def sliding_window(self, query, paged_kv, metadata, window):
        visible = self.b.emit("SlidingWindow.select_recent_causal_KV", paged_kv, metadata,
                              window=window)
        return self.b.emit("SlidingWindow.attention", query, visible,
                           complexity="O(sequence * window)")

    # 先用轻量索引器选 Top-K block/token，再对收集到的 KV 做精确注意力。
    def indexed_sparse(self, query, paged_kv, metadata, topk, family="QSA/DSA/SparseMLA"):
        indices = self.b.emit("SparseAttention.indexer_topk", query, metadata,
                             topk=topk, family=family)
        selected = self.b.emit("SparseAttention.gather_selected_KV", paged_kv, indices)
        return self.b.emit("SparseAttention.attend_selected_KV", query, selected,
                           exactness="exact over selected set; selection changes model semantics")

    # decoder query 读取 encoder 产生的静态 K/V；通常非因果且缓存生命周期属于 encoder 输入。
    def cross_attention(self, decoder_query, encoder_states, metadata):
        encoder_kv = self.b.emit("CrossAttention.project_or_read_encoder_KV",
                                 encoder_states, metadata)
        return self.b.emit("CrossAttention.non_causal_attention",
                           decoder_query, encoder_kv,
                           source="decoder Q; encoder K/V")

    # 在局部窗口之外永久保留少量 sink token，缓解长流式窗口平移后的注意力退化。
    def attention_sink(self, query, paged_kv, metadata, sink_tokens, window):
        visible = self.b.emit("AttentionSink.keep_prefix_plus_recent_window",
                              paged_kv, metadata,
                              sink_tokens=sink_tokens, window=window)
        return self.b.emit("AttentionSink.attention", query, visible)
