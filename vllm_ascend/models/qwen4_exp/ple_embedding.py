"""PLE offload 管权重表，不管每请求 ngram/conv 状态。
共享模式把不可变 BF16 表交给独立 owner，只取本步选中行。
"""
class PLETable:
    # 建立 PLE 表访问方式并在共享模式连接表 owner。
    def __init__(self, config, backend):
        # self.c：配置
        # self.b：符号后端
        # self.generation：表代次
        self.c, self.b, self.generation = config, backend, 1
        if config.shared_ple:
            self.b.emit("SharedPLE.attach_owner_once", checkpoint=config.model,
                        generation=self.generation, weights="one immutable BF16 PLE layer",
                        transport="MemFabric BM" if config.shared_ple_backend == "a3" else "HIXL")

    # 按配置从共享 owner、私有 Host 或 NPU 表获取选中行。
    def lookup(self, ids):
        if self.c.shared_ple:
            lease = self.b.emit("SharedPLE.acquire_reader_lease", generation=self.generation)
            fetched = self.b.emit("SharedPLE.fetch_only_selected_rows", ids, lease,
                                  validate="table identity + owner generation + local vocab range")
            output = self.b.emit("SharedPLE.copy_BF16_rows_to_local_result", fetched)
            self.b.emit("SharedPLE.record_last_use_before_release", output)
            return output
        if self.c.ple_offload:
            selected = self.b.emit("PLE.lookup_Host_weight_shard", ids,
                                   table="pinned Host; quantized rows must also carry scales")
            return self.b.emit("PLE.copy_selected_rows_H2D", selected)
        return self.b.emit("PLE.lookup_resident_NPU_table", ids)
