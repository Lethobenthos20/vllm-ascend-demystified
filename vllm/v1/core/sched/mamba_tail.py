"""PR #26599 教学切片。只考虑提示末尾一个真实 token、普通块和共享停点。"""


def split_prompt_tail(start, width, block_size, shared_boundary=0):
    """start 是已经处理的数量。返回到最早停点为止的行数。"""
    if start < 0 or width < 1 or block_size < 1:
        raise ValueError("需要非负起点和正的窗口、块长")
    end = start + width
    # 从块中间出发才需要检查下一块尾。终点恰好落在边界时不缩短。
    next_block = (start // block_size + 1) * block_size if start % block_size else 0
    stops = (next_block, shared_boundary)
    return min((pos for pos in stops if start < pos < end), default=end) - start
