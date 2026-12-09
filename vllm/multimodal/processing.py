"""E 编码产生 embeddings；placeholder token、MRoPE、encoder cache 贯穿调度。
同一 Qwen4Exp 条件生成模型拥有视觉分支；这里不添加其他模型。
"""
class MultiModalProcessor:
    def __init__(self, backend):
        self.b = backend
        self.encoder_cache = {}

    def encode(self, media_hash, pixels):
        if media_hash not in self.encoder_cache:
            patches = self.b.emit("Vision.patchify_image_or_video", pixels, grid="T,H,W")
            features = self.b.emit("Vision.transformer_blocks", patches)
            features = self.b.emit("Vision.spatial_merge_project_to_text_hidden", features)
            self.encoder_cache[media_hash] = features
        return self.encoder_cache[media_hash]

    def merge(self, token_ids, media_hash, features):
        text = self.b.emit("vocab_parallel_embedding", token_ids)
        positions = self.b.emit("MRoPE.text_and_grid_positions", token_ids, media_hash)
        embeds = self.b.emit("MM.replace_placeholder_embeddings", text, features,
                             match="placeholder count equals visual feature rows")
        return embeds, positions
