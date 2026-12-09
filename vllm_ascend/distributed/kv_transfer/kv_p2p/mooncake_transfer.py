"""Mooncake PD 是地址传输数据面；Mooncake Store 则是按 key 的外部缓存。"""
class MooncakeTransferEngine:
    def __init__(self, backend):
        self.b = backend

    def transfer(self, mapping):
        registered = self.b.emit("MooncakeTE.register_local_memory_segments", mapping)
        remote = self.b.emit("MooncakeTE.exchange_remote_segment_metadata", registered,
                             descriptors="address, bytes, cache group, request generation")
        copy = self.b.emit("MooncakeTE.batch_transfer_read_or_write", remote,
                           lifetime="retain source and destination until completion")
        return self.b.emit("MooncakeTE.wait_transfer_completion", copy)
