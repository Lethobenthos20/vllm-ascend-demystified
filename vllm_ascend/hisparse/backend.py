"""HiSparse：逻辑 token 索引 -> Host 权威数据 + 有限 NPU 热页。
它与 Prefix Cache、PD、QSA TopK 各有一张表，不能混用编号。
"""
class HiSparseCache:
    # 绑定 resident、Host 和 hot 缓存操作的符号后端。
    def __init__(self, backend):
        # self.b：符号后端
        self.b = backend

    # 写入 resident 行并完成 Host 镜像存储。
    def write(self, kv, meta):
        resident = self.b.emit("HiSparse.write_resident_rows", kv, meta,
                               row_layout="[head0 K,V | head1 K,V | ...]; contiguous per-token row")
        return self.b.emit("HiSparse.finish_write_and_store_host", resident,
                           ordering="D2H done before recycle; increment generation on reuse")

    # 按阶段 staging 或 swap-in 所选行，返回可读的物理映射。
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

    # 使已回收页对应的旧 generation 映射失效。
    def invalidate(self, blocks):
        self.b.emit("HiSparse.invalidate_recycled_generation", blocks)
