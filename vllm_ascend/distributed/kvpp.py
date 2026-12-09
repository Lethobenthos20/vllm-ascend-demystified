"""KVPP 分 KV 存储/传输归属，模型计算仍沿原 TP/PP/EP。
独立机制示例：当前非混合 MLA/SFA 限制不允许给本仓 Qwen4Exp 开启它。
"""
class KVPPManager:
    def __init__(self, backend, replicas, hybrid=False, graph="PIECEWISE", dcp=1):
        if hybrid or graph not in ("NONE", "PIECEWISE") or dcp != 1:
            raise ValueError("KVPP requires non-hybrid MLA/SFA, eager/PIECEWISE and DCP=1")
        self.b, self.replicas = backend, replicas

    def owner(self, layer):
        return layer % self.replicas  # 示意轮转；上游按实际 cache group 布局规划

    def before_attention(self, layer, local_rank):
        view = self.b.emit("KVPP.owner_read_or_receive_layer_KV", layer=layer,
                           owner=self.owner(layer), rank=local_rank,
                           memory="persistent only on owner; non-owner bounded staging")
        return self.b.emit("KVPP.wait_layer_KV_ready", view)

    def after_attention(self, layer, updated):
        return self.b.emit("KVPP.commit_to_owner_and_fence", updated, owner=self.owner(layer))
