"""Mamba 前缀检查点教学切片。位置表示已经处理的 token 数。"""


def split_prefill(start, width, block_size, prompt_len, *, num_tokens=None,
                  shared_boundary=0, tail_boundary=0, internal_checkpoint=False,
                  lookahead=1):
    """返回本轮行数。调用方已检查 Mamba 层、前缀缓存、预算与内部导出能力。

    假定单次预算能装下一整块。shared_boundary 是上游已解析的强制停点。
    返回 0 表示本轮无法推进，不能将 0 当成可提交的查询宽度。
    """
    if start < 0 or width < 1 or block_size < 1 or prompt_len < 1:
        raise ValueError("起点必须非负，窗口、块长和提示长度必须为正")
    total = prompt_len if num_tokens is None else num_tokens
    prefill_end = max(prompt_len, total - 1)
    if start >= prefill_end:
        return width

    end = start + width
    # 非末段先向下对齐。末段允许保留未满一页的私有运行状态。
    if end < prefill_end:
        end = end // block_size * block_size
    next_block = (start // block_size + 1) * block_size
    last = max(0, total - max(1, lookahead)) // block_size * block_size
    # 只有后端能在本轮内部导出所需状态时才省略普通停点。
    internal = internal_checkpoint and end >= prefill_end
    stops = (
        next_block if start % block_size and not internal else 0,
        last if not internal else 0,
        tail_boundary if not internal and last < tail_boundary < prompt_len else 0,
        shared_boundary,
    )
    end = min((pos for pos in stops if start < pos < end), default=end)
    return max(end - start, 0)


def split_prompt_tail(start, width, block_size, shared_boundary=0):
    """D 端只剩一个真实提示 token，其余行为占位。"""
    return split_prefill(start, width, block_size, start + 1,
                         shared_boundary=shared_boundary)
