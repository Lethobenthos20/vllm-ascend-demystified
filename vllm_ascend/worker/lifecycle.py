"""加载/卸载、offload 与双批重叠的公共依赖。所有操作仅记录符号节点。"""
from vllm_ascend.model_loader.rfork.rfork_loader import RForkModelLoader


class WorkerLifecycle:
    def __init__(self, config, backend):
        self.c, self.b = config, backend

    def initialize(self):
        device = self.b.emit("torch_npu.set_device_and_init_HCCL")
        if self.c.load_format == "rfork":
            weights = RForkModelLoader(self.c, self.b).load()
        else:
            weights = self.b.emit("load_sharded_checkpoint", device,
                                  routing="packed QKV/W13, TP/EP/PP shard loaders")
        profile = self.b.emit("profile_memory_and_reserve_runtime", weights,
                              budget="HBM*utilization - weights - activations - HCCL - graph")
        self.b.emit("allocate_hybrid_cache_groups", profile,
                    specs="QSA KV/indexer, GDN conv/SSM, PLE conv; per-group page layouts")

    def before_forward(self, layer):
        if self.c.weight_offload:
            ready = self.b.emit("WeightOffload.H2D_prefetch", layer)
            self.b.emit("WeightOffload.compute_wait_copy_event", ready)
        if self.c.dual_batch_overlap:
            self.b.emit("DBO.split_microbatches_and_order_stream_events",
                        overlap="microbatch A communication with microbatch B compute",
                        requirement="all ranks same collective order; isolated temporary buffers")

    def sleep(self, level=1):
        if self.c.shared_ple:
            raise ValueError("Shared PLE does not support sleep mode in this snapshot")
        done = self.b.emit("sleep.drain_inflight_and_collectives")
        return self.b.emit("sleep.release_tagged_pools", done, level=level,
                           weights="offload for level 1; level 2 needs reload", kv="discarded")

    def wake(self):
        restored = self.b.emit("wake.restore_weights_and_pools")
        self.b.emit("wake.invalidate_prefix_and_recapture_if_addresses_changed", restored)
