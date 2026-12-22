"""教学地址模型：页表选择物理页，页内布局选择字节偏移。

独立于真实 Core API；仅表示无 padding、等宽 K/V 的紧密 BF16 类页面。
真实缓存必须读取 spec、shape、stride、dtype 与传输元数据。
"""
from dataclasses import dataclass


def locate_token(block_table, token, block_size):
    """逻辑 token -> (物理页号, 页内 token)，物理页不必连续。"""
    if block_size <= 0 or token < 0:
        raise ValueError("invalid token or block size")
    logical_page, within_page = divmod(token, block_size)
    return block_table[logical_page], within_page


@dataclass(frozen=True)
class PageGeometry:
    tokens: int
    heads: int
    dim: int
    item_bytes: int = 2

    def __post_init__(self):
        if min(self.tokens, self.heads, self.dim, self.item_bytes) <= 0:
            raise ValueError("page dimensions must be positive")

    def offset(self, token, head, component, channel, *, order="NHD", interleaved=False):
        """返回页内字节偏移；分离格式的 K、V 各自从零开始。

        interleaved=True 定义 [N,H,2,D]，与 HiSparse 每 head 的 [K,V] 宽行对应。
        head/token 排列和 K/V 交织是两项独立契约。
        """
        if not (0 <= token < self.tokens and 0 <= head < self.heads
                and component in (0, 1) and 0 <= channel < self.dim):
            raise ValueError("page coordinate out of range")
        if order not in ("NHD", "HND"):
            raise ValueError("unknown page order")
        row = token * self.heads + head if order == "NHD" else head * self.tokens + token
        scalar = ((row * 2 + component) * self.dim + channel if interleaved
                  else row * self.dim + channel)
        return scalar * self.item_bytes
