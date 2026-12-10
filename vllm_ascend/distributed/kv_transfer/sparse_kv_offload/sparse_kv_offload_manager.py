"""独立 sparse KV offload 的机制骨干；与 HiSparse 是互斥的后端选择。
仅表达 Host 权威副本、LRU miss 计划、写回与搬入的依赖，未复制具体规划器。
"""
class SparseKVOffloadManager:
    # 绑定稀疏 KV 写回与加载的符号后端。
    def __init__(self, backend):
        # self.b：符号后端
        self.b = backend

    # 写入当前 KV 并等待 Host 写回，以保护后续页复用。
    def write(self, kv, meta):
        written = self.b.emit("SparseOffload.write_current_KV", kv, meta)
        d2h = self.b.emit("SparseOffload.offload_new_KV", written,
                          transfer="pinned Host rows; async D2H descriptors")
        return self.b.emit("SparseOffload.wait_current_writeback_before_reuse", d2h)

    # 根据选中行规划 miss、注入当前 KV、搬入并重映射设备行。
    def resolve(self, selected, written, meta, is_prefill):
        plan = self.b.emit("SparseOffload.LRU_plan_hits_misses", selected, meta,
                           ownership="request epoch + logical block; protect in-flight rows")
        merged = self.b.emit("SparseOffload.inject_current_KV_into_selection", plan, written)
        copy = self.b.emit("SparseOffload.H2D_missing_rows", merged)
        ready = self.b.emit("SparseOffload.wait_copy_event", copy)
        return self.b.emit("SparseOffload.remap_TopK_to_device_rows", selected, ready)
