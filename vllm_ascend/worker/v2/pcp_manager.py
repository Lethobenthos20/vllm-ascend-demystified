"""PCP 切 prefill token；decode 的分布规则和 prefill 不同。
这里记录切分/恢复节点；未模拟所有 rank 的张量，不能用于验证并行正确性。
"""
class PCPManager:
    def __init__(self, config, backend):
        self.c, self.b = config, backend

    def partition(self, ids, meta, prefill):
        if self.c.parallel.pcp == 1:
            return ids, meta
        local = self.b.emit("PCP.partition_prefill_or_replicate_decode", ids,
                            phase="prefill" if prefill else "decode",
                            shards=self.c.parallel.pcp,
                            balance="front/back chunks balance causal attention work")
        meta = self.b.emit("PCP.rebuild_local_metadata", meta, local,
                           keep="global positions, local slots, restore permutation",
                           gdn="head sharding must agree with TP*PCP")
        return local, meta

    def restore(self, hidden):
        if self.c.parallel.pcp == 1:
            return hidden
        return self.b.emit("PCP.gather_and_restore_sampling_order", hidden)
