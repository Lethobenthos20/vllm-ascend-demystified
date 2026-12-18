"""D 侧首次接入一个只剩最后一个提示 token 的请求。先决定是否补齐，再处理对齐裁剪。"""
from vllm.v1.core.sched.mamba_tail import split_prompt_tail


def admit_tail(computed, drafts, budget, model_limit, *, sampled=1,
               dynamic=False, prefill_scheduled=False):
    """已知仅剩一枚真实 token。0 延后，1 不补齐，1+K 进入固定宽度路径。"""
    if budget < 1:
        return 0
    if drafts <= 0 or dynamic or sampled <= 0 or prefill_scheduled:
        return 1
    width = drafts + 1
    if computed + width + sampled > model_limit:
        return 1
    # 已符合固定宽度但本步预算不足时延后，避免主动制造混合宽度。
    return width if budget >= width else 0


def schedule_tail(prompt_len, drafts=3, block_size=512, *, restore=True, has_mamba=True,
                  prefix_caching=True, threshold=0, shared_boundary=0, has_encoder_inputs=False,
                  budget=None, model_limit=None, dynamic=False, prefill_scheduled=False):
    """返回对齐前行数、对齐后行数和最终无效草稿。0 行表示延后。假定尚未生成输出。"""
    if prompt_len < 1 or drafts < 1:
        raise ValueError("本例要求提示和投机宽度均为正")
    computed = prompt_len - 1
    padded_num_tokens = admit_tail(
        computed, drafts, drafts + 1 if budget is None else budget,
        prompt_len + drafts + 1 if model_limit is None else model_limit,
        dynamic=dynamic, prefill_scheduled=prefill_scheduled,
    )
    if padded_num_tokens <= 1:
        return padded_num_tokens, padded_num_tokens, []
    # 显式分块限制先于 Mamba 对齐。不能把两者造成的裁剪混为一谈。
    tokens_before_split = min(threshold, padded_num_tokens) if threshold > 0 else padded_num_tokens
    num_new_tokens = tokens_before_split
    if has_mamba and prefix_caching:
        num_new_tokens = split_prompt_tail(computed, tokens_before_split, block_size, shared_boundary)

    # 旧路径遇到不完整验证窗口就撤销全部占位。PR 允许恢复仅被对齐裁掉的占位。
    only_mamba_clipped = num_new_tokens < tokens_before_split == padded_num_tokens
    keep_padding = num_new_tokens == padded_num_tokens or (
        restore and only_mamba_clipped and computed > 0
        and not has_encoder_inputs and shared_boundary != prompt_len
    )
    # 0 表示未启用共享停点。-1 只占验证行，不计为已接受的输出。
    return tokens_before_split, num_new_tokens, [-1] * drafts if keep_padding else []
