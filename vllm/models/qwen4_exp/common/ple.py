"""PLE：n-gram 大表查找与短卷积。Host 大表不等于模型 KV 的 Host offload。"""
from vllm_ascend.models.qwen4_exp.ple_embedding import PLETable


class PLELayer:
    def __init__(self, backend, parallel, config):
        self.b, self.p = backend, parallel
        self.table = PLETable(config, backend)

    def forward(self, streams, token_ids, meta):
        context = self.b.emit("PLE.restore_ngram_context", meta, history="last n-1 token IDs")
        ids = self.b.emit("PLE.hash_ngram_per_head", token_ids, context, ngram=3)
        lookup = self.table.lookup(ids)
        if self.p.c.tp > 1:
            lookup = self.p.collective("sum_vocab_shards", lookup)
        convolved = self.b.emit("PLE.causal_short_conv_update", lookup, meta,
                                state="per request conv history; checkpoint for spec rollback")
        gated = self.b.emit("PLE.gated_projection", streams, convolved)
        return self.b.emit("PLE.add_to_materialized_HC_streams", streams, gated)
