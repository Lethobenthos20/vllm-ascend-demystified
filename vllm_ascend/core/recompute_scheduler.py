"""D 侧首次接入一个只剩最后一个提示 token 的请求。只演示已获准固定宽度补齐的路径。"""
from vllm.v1.core.sched.mamba_tail import split_prompt_tail


def schedule_tail(prompt_len, drafts=3, block_size=512, *, restore=True, has_mamba=True,
                  prefix_caching=True, threshold=0, shared_boundary=0, has_encoder_inputs=False):
    """返回对齐前行数、对齐后行数和最终无效草稿。假定预算充足且尚未生成输出。"""
    if prompt_len < 1 or drafts < 1:
        raise ValueError("本例要求提示和投机宽度均为正")
    computed = prompt_len - 1
    padded_num_tokens = 1 + drafts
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
