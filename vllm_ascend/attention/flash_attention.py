"""Flash Attention 核心：分 tile 在线 softmax，避免写出完整 N×N 注意力矩阵。
下面是单 query 的可读 CPU 数学骨干，不冒充 flash_attn_npu 的实现。
"""
import math


# 用分 tile 在线 softmax 计算单个 query 的注意力结果。
def flash_attention_row(query, keys, values, tile=2):
    maximum, denominator = -math.inf, 0.0
    numerator = [0.0] * len(values[0])
    for start in range(0, len(keys), tile):
        scores = [sum(a * b for a, b in zip(query, key)) / math.sqrt(len(query))
                  for key in keys[start:start + tile]]
        next_max = max(maximum, max(scores))
        old_scale = math.exp(maximum - next_max)
        weights = [math.exp(score - next_max) for score in scores]
        denominator = old_scale * denominator + sum(weights)
        numerator = [old_scale * old + sum(w * v[col] for w, v in
            zip(weights, values[start:start + tile])) for col, old in enumerate(numerator)]
        maximum = next_max
    return [x / denominator for x in numerator]


class FlashAttentionBackend:
    # 检查图模式限制并绑定 Flash Attention 符号后端。
    def __init__(self, backend, graph="PIECEWISE"):
        if graph not in ("NONE", "PIECEWISE"):
            raise ValueError("此 Ascend FA3 快照不支持 full ACL graph capture")
        # self.b：符号后端
        self.b = backend

    # 记录带分页 KV 和有效长度的 Ascend FA3 调用。
    def forward(self, q, kv, metadata):
        return self.b.emit("FA3.flash_attn_with_kvcache", q, kv, metadata,
                           algorithm="tiled online softmax; causal/GQA/paged KV",
                           boundary="RoPE outside kernel; not sparse QSA/MLA backend")
