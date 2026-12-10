"""Mooncake PD 是地址传输数据面；Mooncake Store 则是按 key 的外部缓存。"""
class MooncakeTransferEngine:
    # 绑定 Mooncake 地址传输的符号后端。
    def __init__(self, backend):
        # self.b：符号后端
        self.b = backend

    # 登记内存、交换远端描述并等待批量地址传输完成。
    def transfer(self, mapping):
        registered = self.b.emit("MooncakeTE.register_local_memory_segments", mapping)
        remote = self.b.emit("MooncakeTE.exchange_remote_segment_metadata", registered,
                             descriptors="address, bytes, cache group, request generation")
        copy = self.b.emit("MooncakeTE.batch_transfer_read_or_write", remote,
                           lifetime="retain source and destination until completion")
        return self.b.emit("MooncakeTE.wait_transfer_completion", copy)
