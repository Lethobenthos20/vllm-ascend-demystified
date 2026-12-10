"""P 侧层间复用临时 KV buffer，持久 GDN/PLE 状态必须独立。"""
class LayerwiseOffloader:
    # 建立各缓存组未完成的逐层存传事件表。
    def __init__(self, backend):
        # self.b：符号后端
        # self.pending：待完成事件
        self.b, self.pending = backend, {}

    # 等待同组旧层传输完成后绑定可复用 KV buffer。
    def acquire(self, layer, group):
        if group in self.pending:
            self.b.emit("Layerwise.wait_store_and_PD_send_before_overwrite", self.pending[group])
        return self.b.emit("Layerwise.bind_reusable_buffer", layer=layer, cache_spec_group=group,
                           policy="only compatible attention buffers; recurrent state remains private")

    # 存储当前层 KV 并记录按层 PD 发送完成依赖。
    def save_and_send(self, layer, group, cache_rows):
        saved = self.b.emit("Layerwise.store_current_layer_KV", cache_rows, layer=layer,
                            backing="AscendStore/Mooncake layer-key objects")
        self.pending[group] = self.b.emit("Layerwise.PD_send_after_layer_ready", saved,
                                          ordering="receiver waits this layer before attention")

    # 等待所有缓存组的逐层传输完成。
    def drain(self):
        for event in self.pending.values():
            self.b.emit("Layerwise.drain_before_release", event)
