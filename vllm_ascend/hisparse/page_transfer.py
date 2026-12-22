"""把独立 K/V 页转成 HiSparse [token, head, K/V, dim] 教学行。

这是可检查的 Python 数据重排，不模拟 DMA，也不是生产 Mooncake 实现。
"""


def pack_host_page(keys, values, geometry, *, source_order="HND"):
    """每页独立重排；保持所有 head，不能把 head=1 的等价推广到多 head。"""
    expected = geometry.tokens * geometry.heads * geometry.dim
    if len(keys) != expected or len(values) != expected:
        raise ValueError("K/V page size does not match geometry")
    rows = []
    for token in range(geometry.tokens):
        row = []
        for head in range(geometry.heads):
            for component, source in enumerate((keys, values)):
                start = geometry.offset(token, head, component, 0, order=source_order) // geometry.item_bytes
                row.extend(source[start:start + geometry.dim])
        rows.append(tuple(row))
    return tuple(rows)
