"""EPD = Encoder / Prefill / Decode 三阶段；与 Expert Parallel 的 EP 无关。
EC 传 embedding/features，KV connector 承接 P->D，两者有不同 cache key。
"""
class EncoderConnector:
    # 绑定编码器特征传输的符号后端。
    def __init__(self, backend):
        # self.b：符号后端
        self.b = backend

    # 发布 encoder features 的缓存描述并异步存储。
    def send(self, media_hash, features):
        descriptor = self.b.emit("EC.publish_encoder_cache", features, key=media_hash)
        return self.b.emit("EC.async_store", descriptor)

    # 按媒体身份加载特征，完成后允许 prefill 使用。
    def receive(self, ticket, media_hash):
        loaded = self.b.emit("EC.async_get", ticket, key=media_hash)
        ready = self.b.emit("EC.wait_features_before_prefill", loaded)
        return self.b.emit("EC.mark_encoder_ready", ready,
                           scheduler="encoder budget / cache admission before text prefill")
