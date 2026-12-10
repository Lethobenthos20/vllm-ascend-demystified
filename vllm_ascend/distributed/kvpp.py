"""KVPP 分 KV 存储/传输归属，模型计算仍沿原 TP/PP/EP。
独立机制示例：当前非混合 MLA/SFA 限制不允许给本仓 Qwen4Exp 开启它。
"""
class KVPPManager:
    # 校验 KVPP 适用条件并保存 KV owner 的 rank 数。
    def __init__(self, backend, replicas, hybrid=False, graph="PIECEWISE", dcp=1):
        if hybrid or graph not in ("NONE", "PIECEWISE") or dcp != 1:
            raise ValueError("KVPP requires non-hybrid MLA/SFA, eager/PIECEWISE and DCP=1")
        # self.b：符号后端
        # self.replicas：KV 分配秩数
        self.b, self.replicas = backend, replicas

    # 返回演示布局中持有指定层历史 KV 的 owner rank。
    def owner(self, layer):
        return layer % self.replicas  # 示意轮转；上游按实际 cache group 布局规划

    # 从本地 owner 读取或接收本层 KV 并等待就绪。
    def before_attention(self, layer, local_rank):
        view = self.b.emit("KVPP.owner_read_or_receive_layer_KV", layer=layer,
                           owner=self.owner(layer), rank=local_rank,
                           memory="persistent only on owner; non-owner bounded staging")
        return self.b.emit("KVPP.wait_layer_KV_ready", view)

    # 将更新后的 KV 提交给 owner 并记录同步屏障。
    def after_attention(self, layer, updated):
        return self.b.emit("KVPP.commit_to_owner_and_fence", updated, owner=self.owner(layer))
