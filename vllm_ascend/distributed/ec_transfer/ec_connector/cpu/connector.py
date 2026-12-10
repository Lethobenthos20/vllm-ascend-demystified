"""Encoder cache offload 缓存视觉 features，与 decoder KV/EPD 传输分别管理。"""
from collections import OrderedDict


class ECCPUConnector:
    # 建立有容量限制的 CPU 编码器特征缓存。
    def __init__(self, backend, capacity=8):
        # self.b：符号后端
        # self.capacity：缓存容量
        # self.host：Host 特征缓存
        self.b, self.capacity, self.host = backend, capacity, OrderedDict()

    # 等待编码器计算完成后将特征保存到有界 Host 缓存。
    def save(self, key, features):
        ready = self.b.emit("EC_CPU.transfer_stream_wait_encoder_compute", features)
        saved = self.b.emit("EC_CPU.D2H_to_pinned_shared_mmap", ready, key=key,
                            writer="designated TP/PCP rank saves replicated features")
        self.b.emit("EC_CPU.wait_save_before_reuse", saved)
        self.host[key] = saved
        while len(self.host) > self.capacity:
            self.host.popitem(last=False)

    # 命中 Host 特征时执行 H2D 恢复并等待加载完成。
    def load(self, key):
        if key not in self.host:
            return None
        value = self.host[key]
        self.host.move_to_end(key)
        loaded = self.b.emit("EC_CPU.H2D_on_transfer_stream", value)
        return self.b.emit("EC_CPU.compute_wait_load_event", loaded)
