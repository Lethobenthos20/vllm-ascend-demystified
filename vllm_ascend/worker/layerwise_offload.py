"""P 侧层间复用临时 KV buffer，持久 GDN/PLE 状态必须独立。"""
class LayerwiseOffloader:
    def __init__(self, backend):
        self.b, self.pending = backend, {}

    def acquire(self, layer, group):
        if group in self.pending:
            self.b.emit("Layerwise.wait_store_and_PD_send_before_overwrite", self.pending[group])
        return self.b.emit("Layerwise.bind_reusable_buffer", layer=layer, cache_spec_group=group,
                           policy="only compatible attention buffers; recurrent state remains private")

    def save_and_send(self, layer, group, cache_rows):
        saved = self.b.emit("Layerwise.store_current_layer_KV", cache_rows, layer=layer,
                            backing="AscendStore/Mooncake layer-key objects")
        self.pending[group] = self.b.emit("Layerwise.PD_send_after_layer_ready", saved,
                                          ordering="receiver waits this layer before attention")

    def drain(self):
        for event in self.pending.values():
            self.b.emit("Layerwise.drain_before_release", event)
