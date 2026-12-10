"""PLE：n-gram 大表查找与短卷积。Host 大表不等于模型 KV 的 Host offload。"""
from vllm_ascend.models.qwen4_exp.ple_embedding import PLETable


class PLELayer:
    # 绑定 PLE 表查询、并行通信和符号后端。
    def __init__(self, backend, parallel, config):
        # self.b：符号后端
        # self.p：并行组
        self.b, self.p = backend, parallel
        # self.table：PLE 权重表
        self.table = PLETable(config, backend)

    # 用 ngram 上文查表、更新短卷积并将 PLE 结果注入残差流。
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
