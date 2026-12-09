"""CPU offload / AscendStore / Mooncake Store 的块存取骨干。
items 保存符号 payload；真实元数据在 scheduler，DMA 在 worker。
外部键含模型/布局/前缀身份，不能携带源实例的物理页号。
"""
from collections import OrderedDict


class ExternalBlockStore:
    def __init__(self, backend, kind, capacity=64):
        self.b, self.kind, self.capacity = backend, kind, capacity
        self.items = OrderedDict()

    def identity(self, config, prefix_key):
        p = config.parallel
        return (config.model, config.layers, config.quant, config.kv_dtype, config.block_size,
                (p.tp, p.pp, p.pcp, p.dcp), prefix_key)

    def contains(self, key):
        return key in self.items

    def save(self, key, cache, block_id, snapshot):
        if key in self.items:
            return
        cache.pool.touch([block_id])
        copy = self.b.emit(f"{self.kind}.save_block_async", key=key, source_block=block_id,
                           components="all cache groups and snapshot; exclude padding bytes")
        ready = self.b.emit(f"{self.kind}.wait_store_complete", copy)
        self.items[key] = (ready, snapshot)
        cache.pool.free([block_id])  # DMA 完成才释放传输引用
        while len(self.items) > self.capacity:
            self.items.popitem(last=False)

    def load(self, key, destination_block):
        payload, snapshot = self.items[key]
        self.items.move_to_end(key)
        load = self.b.emit(f"{self.kind}.load_block_async", payload,
                           destination_block=destination_block,
                           remap="external logical block -> local physical pages")
        self.b.emit(f"{self.kind}.wait_load_before_mark_computed", load)
        return snapshot


class CPUOffloadingConnector(ExternalBlockStore):
    def __init__(self, backend):
        super().__init__(backend, "CPUOffload")
        self.b.emit("CPUOffload.allocate_pinned_Host_LRU", tiers="CPU primary; optional filesystem")


class AscendStoreConnector(ExternalBlockStore):
    def __init__(self, backend, storage="memcache"):
        super().__init__(backend, "AscendStore")
        self.b.emit("AscendStore.connect_storage_backend", backend=storage,
                    namespace="model/revision/layout/tenant; agree on reader/writer layout")


class MooncakeStoreConnector(AscendStoreConnector):
    def __init__(self, backend):
        super().__init__(backend, storage="mooncake_store")
        self.kind = "MooncakeStore"
        # Store 按 key 存块，PD TransferEngine 按目的地址传，协议不同。
        self.b.emit("MooncakeStore.register_segment_and_object_keys")
