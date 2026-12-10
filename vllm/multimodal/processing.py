"""E 编码产生 embeddings；placeholder token、MRoPE、encoder cache 贯穿调度。
同一 Qwen4Exp 条件生成模型拥有视觉分支；这里不添加其他模型。
"""
class MultiModalProcessor:
    # 创建多模态特征缓存并接入可选 CPU 卸载。
    def __init__(self, backend, offload=None):
        # self.b：符号后端
        self.b = backend
        # self.encoder_cache：编码器缓存
        self.encoder_cache = {}
        # self.offload：卸载后端
        self.offload = offload

    # 优先复用本地或 Host 特征，否则运行视觉编码并缓存。
    def encode(self, media_hash, pixels):
        if media_hash not in self.encoder_cache:
            restored = self.offload.load(media_hash) if self.offload else None
            if restored is not None:
                self.encoder_cache[media_hash] = restored
                return restored
            patches = self.b.emit("Vision.patchify_image_or_video", pixels, grid="T,H,W")
            features = self.b.emit("Vision.transformer_blocks", patches)
            features = self.b.emit("Vision.spatial_merge_project_to_text_hidden", features)
            self.encoder_cache[media_hash] = features
            if self.offload:
                self.offload.save(media_hash, features)
        return self.encoder_cache[media_hash]

    # 将视觉特征替换进文本占位 embedding 并生成位置。
    def merge(self, token_ids, media_hash, features):
        text = self.b.emit("vocab_parallel_embedding", token_ids)
        positions = self.b.emit("MRoPE.text_and_grid_positions", token_ids, media_hash)
        embeds = self.b.emit("MM.replace_placeholder_embeddings", text, features,
                             match="placeholder count equals visual feature rows")
        return embeds, positions
