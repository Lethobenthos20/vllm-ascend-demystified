"""小矩阵讲解 TP/PCP；不连接 NPU/HCCL，不模拟性能。

运行 python -m examples.tp_pcp_communication。
图文解释见 docs/tp-pcp-qkv.md；D=hidden size，d=head_dim。
"""

from math import isclose


def matmul(left, right):
    """按数学右乘约定计算，不使用 torch 或模型权重。"""
    return [[sum(a * b for a, b in zip(row, column, strict=True))
             for column in zip(*right, strict=True)] for row in left]


def close(left, right):
    return all(isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
               for row_a, row_b in zip(left, right, strict=True)
               for a, b in zip(row_a, row_b, strict=True))


def main():
    # 实际小矩阵：TP2 的本地 Q 投影，再验证 O 分片部分和。
    tokens, hidden, heads, head_dim, kv_heads = 8, 3, 2, 2, 1
    attention_width = heads * head_dim
    kv_width = kv_heads * head_dim
    x = [[float((t + 1) * (c + 1)) for c in range(hidden)]
         for t in range(tokens)]
    wq = [[(i + j + 1) / 10 for j in range(attention_width)]
          for i in range(hidden)]
    wk = [[(i + j + 2) / 10 for j in range(kv_width)]
          for i in range(hidden)]
    wv = [[(i - j + 1) / 10 for j in range(kv_width)]
          for i in range(hidden)]
    q, k, v = (matmul(x, weight) for weight in (wq, wk, wv))
    half = attention_width // 2
    q_parts = [matmul(x, [row[:half] for row in wq]),
               matmul(x, [row[half:] for row in wq])]
    assert close(q, [a + b for a, b in zip(*q_parts, strict=True)])

    # 用确定性的 Z 只验证 O 线性投影，不冒充 Attention 数值实现。
    z = [[(t + a + 1) / 7 for a in range(attention_width)]
         for t in range(tokens)]
    wo = [[(a + c + 1) / 11 for c in range(hidden)]
          for a in range(attention_width)]
    full_y = matmul(z, wo)
    y0 = matmul([row[:half] for row in z], wo[:half])
    y1 = matmul([row[half:] for row in z], wo[half:])
    reduced = [[a + b for a, b in zip(row0, row1, strict=True)]
               for row0, row1 in zip(y0, y1, strict=True)]
    assert close(full_y, reduced)
    print('TP2: X[T,D] @ Wq_i[D,A/2] -> Q_i[T,A/2]')
    print('O projection: sum(Z_i @ Wo_i) == Z @ Wo: PASS')

    # PCP 按原始位置分片，Q 不参与 KV 收集。
    positions = [list(range(rank, tokens, 2)) for rank in range(2)]
    gathered_positions = [pos for local in positions for pos in local]
    restore = [gathered_positions.index(pos) for pos in range(tokens)]
    for weight, full in ((wq, q), (wk, k), (wv, v)):
        projected = [matmul([x[pos] for pos in local], weight)
                     for local in positions]
        gathered = [row for local in projected for row in local]
        assert close([gathered[index] for index in restore], full)
    print('PCP local QKV projection and original-position restore: PASS')
    print('Rank-order KV positions:', gathered_positions)
    print('Restore indices:', restore)
    for rank, local in enumerate(positions):
        visible = [[key for key in range(tokens) if key <= query]
                   for query in local]
        print(f'Rank {rank}: local Q positions={local}, causal keys={visible}')
    # causal 分工按原始位置计算；不将 rank-local 下标误认为位置。
    assert sum(pos + 1 for local in positions for pos in local) == tokens * (tokens + 1) // 2
    print('Dense score pairs/rank:', tokens // 2 * tokens, '(not FLOPs)')
    print('Causal pairs/rank:', [sum(pos + 1 for pos in local) for local in positions])

    # 和文档相同的 payload 示例。这里是有效字节，不是整网带宽实测。
    total_tokens, d_model, kv_channels, element_bytes, ranks = 100, 3072, 1024, 2, 2
    print('TP logical AllReduce tensor bytes:', total_tokens * d_model * element_bytes)
    print('Hidden AllGather received bytes/rank:',
          (ranks - 1) * total_tokens * d_model * element_bytes // ranks)
    print('KV AllGather received bytes/rank:',
          (ranks - 1) * 2 * total_tokens * kv_channels * element_bytes // ranks)


if __name__ == '__main__':
    main()
