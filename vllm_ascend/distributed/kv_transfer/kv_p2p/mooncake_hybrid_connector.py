"""PD 的 scheduler 元数据与 worker 数据面分离；P 的页号不能当 D 的页号。
传输抽象记录握手、拷贝、完成与回收，未连接 Mooncake 服务。
"""
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_transfer import MooncakeTransferEngine


class HybridConnector:
    def __init__(self, backend):
        self.b = backend
        self.pinned = {}
        self.transport = MooncakeTransferEngine(backend)

    def pin_source(self, request_id, cache):
        ids = list(cache.tables[request_id])
        cache.pool.touch(ids)
        self.pinned[request_id] = (cache, ids)

    def release_source(self, request_id):
        cache, ids = self.pinned.pop(request_id)
        cache.pool.free(ids)

    def export_prefill(self, request_id, cache_groups, first_token):
        descriptor = self.b.emit("PD.describe_source_groups", cache_groups,
                                 request=request_id,
                                 groups="QSA raw KV + indexer + GDN conv/SSM + PLE state")
        return self.b.emit("PD.publish_transfer_ticket", descriptor, first_token,
                           lifetime="pin source pages until receiver ACK")

    def import_decode(self, ticket, destination_blocks):
        mapping = self.b.emit("PD.handshake_map_logical_to_destination_pages", ticket, destination_blocks)
        transfer = self.transport.transfer(mapping)
        done = self.b.emit("PD.wait_all_required_groups", transfer)
        self.b.emit("PD.ACK_release_source_pages", done)
        return self.b.emit("PD.mark_remote_KV_ready", done,
                           scheduler="WAITING_FOR_REMOTE_KVS -> runnable")
