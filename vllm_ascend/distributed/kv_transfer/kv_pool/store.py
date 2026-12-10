"""CPU offload / AscendStore / Mooncake Store 的块存取骨干。
items 保存符号 payload；真实元数据在 scheduler，DMA 在 worker。
外部键含模型/布局/前缀身份，不能携带源实例的物理页号。
"""
from collections import OrderedDict


class ExternalBlockStore:
    # 创建有容量限制的外部块存储与 LRU 索引。
    def __init__(self, backend, kind, capacity=64):
        # self.b：符号后端
        # self.kind：存储类型
        # self.capacity：缓存容量
        self.b, self.kind, self.capacity = backend, kind, capacity
        # self.items：外部块 LRU
        self.items = OrderedDict()

    # 构造包含模型、布局、量化和并行分片的外部缓存身份。
    def identity(self, config, prefix_key):
        p = config.parallel
        return (config.model, config.layers, config.quant, config.kv_dtype, config.block_size,
                (p.tp, p.pp, p.pcp, p.dcp), prefix_key)

    # 查询指定外部块键是否存在。
    def contains(self, key):
        return key in self.items

    # pin 源页、存储完整块并在完成后更新有界 LRU。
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

    # 将外部块恢复到本地目的页并返回相应状态快照。
    def load(self, key, destination_block):
        payload, snapshot = self.items[key]
        self.items.move_to_end(key)
        load = self.b.emit(f"{self.kind}.load_block_async", payload,
                           destination_block=destination_block,
                           remap="external logical block -> local physical pages")
        self.b.emit(f"{self.kind}.wait_load_before_mark_computed", load)
        return snapshot


class CPUOffloadingConnector(ExternalBlockStore):
    # self.b：符号后端（继承）
    # 创建以 pinned Host 为主层的 CPU KV 卸载存储。
    def __init__(self, backend):
        super().__init__(backend, "CPUOffload")
        self.b.emit("CPUOffload.allocate_pinned_Host_LRU", tiers="CPU primary; optional filesystem")


class AscendStoreConnector(ExternalBlockStore):
    # self.b：符号后端（继承）
    # 初始化 AscendStore 并选择存储后端。
    def __init__(self, backend, storage="memcache"):
        super().__init__(backend, "AscendStore")
        self.b.emit("AscendStore.connect_storage_backend", backend=storage,
                    namespace="model/revision/layout/tenant; agree on reader/writer layout")


class MooncakeStoreConnector(AscendStoreConnector):
    # self.b：符号后端（继承）
    # 选择 Mooncake Store 并登记对象存储语义。
    def __init__(self, backend):
        super().__init__(backend, storage="mooncake_store")
        # self.kind：存储类型
        self.kind = "MooncakeStore"
        # Store 按 key 存块，PD TransferEngine 按目的地址传，协议不同。
        self.b.emit("MooncakeStore.register_segment_and_object_keys")
