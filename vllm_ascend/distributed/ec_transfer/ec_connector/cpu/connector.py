"""Encoder cache offload 缓存视觉 features，与 decoder KV/EPD 传输分别管理。"""
from collections import OrderedDict


class ECCPUConnector:
    def __init__(self, backend, capacity=8):
        self.b, self.capacity, self.host = backend, capacity, OrderedDict()

    def save(self, key, features):
        ready = self.b.emit("EC_CPU.transfer_stream_wait_encoder_compute", features)
        saved = self.b.emit("EC_CPU.D2H_to_pinned_shared_mmap", ready, key=key,
                            writer="designated TP/PCP rank saves replicated features")
        self.b.emit("EC_CPU.wait_save_before_reuse", saved)
        self.host[key] = saved
        while len(self.host) > self.capacity:
            self.host.popitem(last=False)

    def load(self, key):
        if key not in self.host:
            return None
        value = self.host[key]
        self.host.move_to_end(key)
        loaded = self.b.emit("EC_CPU.H2D_on_transfer_stream", value)
        return self.b.emit("EC_CPU.compute_wait_load_event", loaded)
