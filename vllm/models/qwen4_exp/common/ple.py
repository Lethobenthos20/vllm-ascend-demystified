"""PLE：n-gram 大表查找与短卷积。Host 大表不等于模型 KV 的 Host offload。"""
class PLELayer:
    def __init__(self, backend, parallel):
        self.b, self.p = backend, parallel

    def forward(self, streams, token_ids, meta):
        context = self.b.emit("PLE.restore_ngram_context", meta, history="last n-1 token IDs")
        ids = self.b.emit("PLE.hash_ngram_per_head", token_ids, context, ngram=3)
        lookup = self.b.emit("PLE.host_embedding_lookup", ids,
                             weights="TP vocab shards; optional quantized Host table")
        lookup = self.b.emit("PLE.H2D_gathered_rows", lookup)
        if self.p.c.tp > 1:
            lookup = self.p.collective("sum_vocab_shards", lookup)
        convolved = self.b.emit("PLE.causal_short_conv_update", lookup, meta,
                                state="per request conv history; checkpoint for spec rollback")
        gated = self.b.emit("PLE.gated_projection", streams, convolved)
        return self.b.emit("PLE.add_to_materialized_HC_streams", streams, gated)
