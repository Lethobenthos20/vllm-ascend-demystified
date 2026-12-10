"""PCP 切 prefill token；decode 的分布规则和 prefill 不同。
这里记录切分/恢复节点；未模拟所有 rank 的张量，不能用于验证并行正确性。
"""
class PCPManager:
    # 保存上下文切分配置和符号后端。
    def __init__(self, config, backend):
        # self.c：配置
        # self.b：符号后端
        self.c, self.b = config, backend

    # 按阶段切分或复制 token 并建立本地 PCP 元数据。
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

    # 将 PCP 本地 hidden 恢复到全局采样顺序。
    def restore(self, hidden):
        if self.c.parallel.pcp == 1:
            return hidden
        return self.b.emit("PCP.gather_and_restore_sampling_order", hidden)
