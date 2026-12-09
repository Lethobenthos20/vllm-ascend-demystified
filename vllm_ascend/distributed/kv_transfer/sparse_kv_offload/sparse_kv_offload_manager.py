"""独立 sparse KV offload 的机制骨干；与 HiSparse 是互斥的后端选择。
仅表达 Host 权威副本、LRU miss 计划、写回与搬入的依赖，未复制具体规划器。
"""
class SparseKVOffloadManager:
    def __init__(self, backend):
        self.b = backend

    def write(self, kv, meta):
        written = self.b.emit("SparseOffload.write_current_KV", kv, meta)
        d2h = self.b.emit("SparseOffload.offload_new_KV", written,
                          transfer="pinned Host rows; async D2H descriptors")
        return self.b.emit("SparseOffload.wait_current_writeback_before_reuse", d2h)

    def resolve(self, selected, written, meta, is_prefill):
        plan = self.b.emit("SparseOffload.LRU_plan_hits_misses", selected, meta,
                           ownership="request epoch + logical block; protect in-flight rows")
        merged = self.b.emit("SparseOffload.inject_current_KV_into_selection", plan, written)
        copy = self.b.emit("SparseOffload.H2D_missing_rows", merged)
        ready = self.b.emit("SparseOffload.wait_copy_event", copy)
        return self.b.emit("SparseOffload.remap_TopK_to_device_rows", selected, ready)
