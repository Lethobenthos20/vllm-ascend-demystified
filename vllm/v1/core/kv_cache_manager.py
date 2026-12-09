"""把 token 位置翻译成物理页；HybridCoordinator 额外约束可复用边界。

教学版完整保存每个已完成块的状态快照，真实系统按各类 CacheSpec 规划物理池。
此处状态快照只表示已经存在，不存数值；不能当真实 HBM 内存模型。
"""
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.kv_cache_interface import build_cache_config
from vllm_ascend.distributed.kv_transfer.kv_pool.store import (
    CPUOffloadingConnector, AscendStoreConnector, MooncakeStoreConnector)


class KVCacheManager:
    def __init__(self, config, backend=None):
        self.c = config
        self.spec_config = build_cache_config(config)
        # 此页池 ID 代表各 group 的一束页。真实 coordinator 可按 group 独立分配/复用。
        self.pool = BlockPool(config.num_blocks)
        self.tables = {}
        self.hybrid_snapshots = {}  # key -> GDN(conv, SSM) + PLE conv + indexer partial state
        stores = {"cpu": CPUOffloadingConnector, "ascendstore": AscendStoreConnector,
                  "mooncake": MooncakeStoreConnector}
        self.external = stores[config.cache_backend](backend) if config.cache_backend in stores else None

    def key(self, req, end):
        # 完整前缀元组代替链式哈希；adapter、多模态身份都参与，避免错误复用。
        return (req.adapter, req.mm_hash, tuple(req.tokens[:end]))

    def get_computed_blocks(self, req):
        if req.request_id in self.tables:
            return len(self.tables[req.request_id]) * self.c.block_size
        if not self.c.prefix_cache or self.c.task == "pool" or req.sampling.prompt_logprobs is not None:
            # prompt logprobs 需要对应位置 hidden/logits，不能只拿已缓存 KV 跳过计算。
            return 0
        ids = []
        # 至少留一个 token 重算 logits；只复用完整块，并检查所有状态组。
        for end in range(self.c.block_size, len(req.tokens), self.c.block_size):
            key = self.key(req, end)
            block = self.pool.cache.get(key)
            if block is None or key not in self.hybrid_snapshots:
                extkey = self.external.identity(self.c, key) if self.external else None
                if self.external is None or not self.external.contains(extkey):
                    break
                allocated = self.pool.allocate(1)
                if allocated is None:
                    break
                block = allocated[0]
                self.hybrid_snapshots[key] = self.external.load(extkey, block)
                self.pool.publish(block, key)
            else:
                self.pool.touch([block])
            ids.append(block)
        self.tables[req.request_id] = ids
        return len(ids) * self.c.block_size

    def allocate_slots(self, req, end):
        ids = self.tables.setdefault(req.request_id, [])
        needed = (end + self.c.block_size - 1) // self.c.block_size - len(ids)
        new = self.pool.allocate(max(0, needed))
        if new is None:
            return None
        ids.extend(new)
        return tuple(ids)

    def cache_blocks(self, req):
        if not self.c.prefix_cache:
            return
        # 草稿中被拒绝的位置不能发布；computed 只在结果确认后前进。
        ids = self.tables[req.request_id]
        for idx in range(req.computed // self.c.block_size):
            end = (idx + 1) * self.c.block_size
            key = self.key(req, end)
            self.hybrid_snapshots[key] = ("GDN_conv_SSM", "PLE_conv", "QSA_indexer")
            self.pool.publish(ids[idx], key)
            if self.external:
                self.external.save(self.external.identity(self.c, key), self, ids[idx],
                                   self.hybrid_snapshots[key])

    def trim(self, req):
        ids = self.tables[req.request_id]
        keep = (req.computed + self.c.block_size - 1) // self.c.block_size
        self.pool.free(ids[keep:])
        del ids[keep:]
        # 真实 runner 还需恢复 GDN/PLE 接受位置的状态，见 ModelState.commit。

    def free(self, req):
        self.pool.free(self.tables.pop(req.request_id, []))
