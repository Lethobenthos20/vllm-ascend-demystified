"""HiSparse：逻辑 token 索引 -> Host 权威数据 + 有限 NPU 热页。
它与 Prefix Cache、PD、QSA TopK 各有一张表，不能混用编号。
"""
class HiSparseCache:
    def __init__(self, backend):
        self.b = backend

    def write(self, kv, meta):
        resident = self.b.emit("HiSparse.write_resident_rows", kv, meta)
        return self.b.emit("HiSparse.finish_write_and_store_host", resident,
                           ordering="D2H done before recycle; increment generation on reuse")

    def resolve(self, selected, written, meta, is_prefill):
        if is_prefill:
            return self.b.emit("HiSparse.stage_prefill_rows", written, meta,
                               memory="bounded staging", remap="logical pages -> staging pages")
        missing = self.b.emit("HiSparse.find_misses", selected, written, meta,
                              check="request epoch + logical block + generation")
        copied = self.b.emit("HiSparse.DMA_host_to_hot_slots", missing,
                             eviction="only slots not pinned by active attention")
        ready = self.b.emit("HiSparse.wait_DMA_event", copied)
        return self.b.emit("HiSparse.logical_to_physical_rows", selected, ready)

    def invalidate(self, blocks):
        self.b.emit("HiSparse.invalidate_recycled_generation", blocks)
