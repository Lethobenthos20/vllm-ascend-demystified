"""Attention 后端抽象：模型给 Q/K/V；runner 提供 block_table/slots/lengths。"""
from vllm_ascend.attention.flash_attention import FlashAttentionBackend


class Attention:
    def __init__(self, backend, parallel, quant, flash=False):
        self.b, self.p, self.q = backend, parallel, quant
        self.flash = FlashAttentionBackend(backend) if flash else None

    def forward(self, q, k, v, meta):
        kv = self.q.cache_write(self.b.emit("pack_KV", k, v))
        written = self.b.emit("reshape_and_cache", kv, meta)
        if self.flash is not None:
            return self.flash.forward(q, written, meta)
        if self.p.c.dcp > 1:
            partial = self.b.emit("attention_on_local_context", q, written)
            m = self.b.emit("local_softmax_max", partial)
            l = self.b.emit("local_softmax_sum", partial)
            return self.p.merge_dcp_attention(partial, m, l)
        return self.b.emit("causal_paged_attention", q, written, meta,
                           formula="softmax(QK^T/sqrt(d)+causal_mask)V")
