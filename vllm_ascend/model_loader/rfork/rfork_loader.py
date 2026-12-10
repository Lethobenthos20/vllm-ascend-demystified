"""RFork 是暖启动权重 loader，不是 fork() 复制服务进程。
planner/TransferEngine 用符号节点代替；阶段、兼容键、lease 与失败清理显式保留。
"""
class RForkModelLoader:
    # 保存暖启动加载配置和符号后端。
    def __init__(self, config, backend):
        # self.c：配置
        # self.b：符号后端
        self.c, self.b = config, backend

    # 选择共享权重、兼容 seed 传输或清理后的默认加载回退。
    def load(self, seed_available=True, cleanup_succeeds=True, shared_target=False):
        if self.c.eplb:
            return self.b.emit("RFork.bypass_mutable_weights_use_default_loader")
        if shared_target:
            return self.b.emit("RFork.reuse_target_owned_draft_weights",
                               source="shared_target", skip="registration, seed acquisition, reprocessing")
        structure = self.b.emit("RFork.construct_model_and_prepare_tensor_layout")
        registered = self.b.emit("RFork.register_destination_weight_memory", structure)
        key = self.b.emit("RFork.compatibility_key", registered,
                          fingerprint=(self.c.model, self.c.quant, self.c.role),
                          digest="stable tensor IDs/shapes/dtypes/formats", topology=self.c.parallel)
        lease = self.b.emit("RFork.planner_acquire_compatible_seed", key)
        if seed_available:
            transferred = self.b.emit("RFork.YuanRong_TransferEngine_pull_weights", lease,
                                      destination="already registered local buffers")
            weights = self.b.emit("RFork.wait_transfer_and_finalize", transferred)
        else:
            cleanup = self.b.emit("RFork.unregister_memory_and_stop_seed_service", registered)
            if not cleanup_succeeds:
                raise RuntimeError("RFork cleanup failed: cannot allocate a second pinned model")
            weights = self.b.emit("RFork.fallback_default_loader_after_cleanup", cleanup)
        released = self.b.emit("RFork.release_source_lease", lease)
        self.b.emit("RFork.publish_seed_and_heartbeat", weights, released,
                    policy="advertisement failure does not invalidate already loaded inference model")
        return weights
