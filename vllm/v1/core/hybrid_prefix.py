"""等块长、整页命中的只读教学路径，使用 BlockPool.cache 查询两组物理页。"""
from hashlib import sha256


def block_hashes(tokens, block_size, extra_keys=()):
    """父哈希携带历史。示例限定整数 token 和稳定的元组附加键。"""
    if block_size <= 0:
        raise ValueError("块长必须为正")
    parent = b""
    for end in range(block_size, len(tokens) + 1, block_size):
        block = tuple(tokens[end - block_size:end])
        parent = sha256(repr((parent, block, extra_keys)).encode()).digest()
        yield parent


def common_prefix(pool, hashes, *, attention_group=0, mamba_group=1):
    """返回连续 KV 页和同一前缀末端的状态页。调用前由调度器限定可复用长度。"""
    keys = list(hashes)
    kv = []
    for key in keys:
        page = pool.cache.get((key, attention_group))
        if page is None:
            break
        kv.append(page)
    # 中间状态可以稀疏保存。只在连续 KV 的覆盖范围内向左寻找最近快照。
    for count in range(len(kv), 0, -1):
        state = pool.cache.get((keys[count - 1], mamba_group))
        if state is not None:
            return kv[:count], state
    return [], None
