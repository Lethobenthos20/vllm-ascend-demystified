"""MHA/GQA/MQA 与 MLA：先看模型如何减少每 token 需要缓存的 K/V 信息。

这里只记录有依赖的符号节点，不做张量数值计算，也不冒充任何 Ascend kernel。
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class HeadLayout:
    # self.q_heads：query 头数
    q_heads: int
    # self.kv_heads：独立 K/V 头数
    kv_heads: int
    # self.head_dim：每个头的通道数
    head_dim: int

    # 校验每个 KV 头能服务整数个 query 头。
    def __post_init__(self):
        if self.q_heads <= 0 or self.kv_heads <= 0 or self.head_dim <= 0:
            raise ValueError("head 数和 head_dim 必须为正数")
        if self.q_heads % self.kv_heads:
            raise ValueError("q_heads 必须能被 kv_heads 整除")

    # 返回一个 KV 头对应的 query 头数。
    @property
    def queries_per_kv(self):
        return self.q_heads // self.kv_heads

    # 根据 Q/KV 头关系给出 MHA、GQA 或 MQA 名称。
    @property
    def mode(self):
        if self.kv_heads == self.q_heads:
            return "MHA"
        if self.kv_heads == 1:
            return "MQA"
        return "GQA"

    # 给出相对同 Q 头数 MHA 的理论 KV 元素比例，不包含页填充和量化 scale。
    @property
    def kv_ratio_to_mha(self):
        return self.kv_heads / self.q_heads


class HeadSharingAttention:
    # 绑定符号后端与头布局；同一控制流覆盖 MHA、GQA 和 MQA。
    def __init__(self, backend, layout):
        # self.b：符号后端
        # self.layout：Q/KV 头共享关系
        self.b, self.layout = backend, layout

    # 投影 Q/K/V、按 token 写入独立 KV 头，并让 query 头映射到所属 KV 组。
    def forward(self, hidden, metadata):
        q = self.b.emit("Attention.project_Q", hidden,
                        heads=self.layout.q_heads, head_dim=self.layout.head_dim)
        kv = self.b.emit("Attention.project_KV", hidden,
                         heads=self.layout.kv_heads, head_dim=self.layout.head_dim)
        cached = self.b.emit("Attention.reshape_and_cache_KV", kv, metadata,
                             cache_scales_with="tokens * kv_heads * head_dim")
        mapping = self.b.emit("Attention.map_query_head_to_kv_head",
                              q, queries_per_kv=self.layout.queries_per_kv)
        return self.b.emit(f"{self.layout.mode}.paged_attention", q, cached, mapping,
                           metadata,
                           formula="softmax(QK^T/sqrt(d)+mask)V",
                           kv_ratio_to_mha=self.layout.kv_ratio_to_mha)


class MultiLatentAttention:
    # 绑定 MLA 的低秩 KV、解耦 RoPE 维度；backend 可选重建或权重吸收路径。
    def __init__(self, backend, q_heads=8, kv_lora_rank=4, rope_dim=2, value_dim=4):
        # self.b：符号后端
        # self.q_heads：query 头数
        # self.kv_lora_rank：每 token 缓存的压缩 KV latent 维度
        # self.rope_dim：额外缓存的共享 RoPE key 维度
        # self.value_dim：每个 query 头的输出 value 维度
        self.b = backend
        self.q_heads = q_heads
        self.kv_lora_rank = kv_lora_rank
        self.rope_dim = rope_dim
        self.value_dim = value_dim
        if min(q_heads, kv_lora_rank, rope_dim, value_dim) <= 0:
            raise ValueError("MLA 维度必须为正数")

    # 缓存压缩 latent 与共享 RoPE key；prefill 可重建 K/V，decode 可吸收投影后在 latent 空间计算。
    def forward(self, hidden, positions, metadata, is_prefill):
        q = self.b.emit("MLA.project_Q_and_split_nope_rope", hidden, positions,
                        q_heads=self.q_heads)
        latent_and_rope = self.b.emit("MLA.down_project_KV_and_apply_rope", hidden,
                                      kv_lora_rank=self.kv_lora_rank,
                                      rope_dim=self.rope_dim)
        cached = self.b.emit("MLA.cache_compressed_KV", latent_and_rope, metadata,
                             per_token_dims=self.kv_lora_rank + self.rope_dim,
                             boundary="not ordinary K+V heads")
        if is_prefill:
            full_kv = self.b.emit("MLA.reconstruct_KV_for_prefill", cached,
                                  heads=self.q_heads, value_dim=self.value_dim)
            return self.b.emit("MLA.prefill_attention", q, full_kv, metadata,
                               route="backend may choose reconstruction or latent path")
        absorbed_q = self.b.emit("MLA.absorb_K_up_projection_into_Q", q,
                                 latent_dim=self.kv_lora_rank)
        latent_out = self.b.emit("MLA.decode_attention_in_latent_space",
                                 absorbed_q, cached, metadata,
                                 cache_layout="one latent vector + shared RoPE key per token")
        return self.b.emit("MLA.apply_V_up_projection", latent_out,
                           q_heads=self.q_heads, value_dim=self.value_dim)
