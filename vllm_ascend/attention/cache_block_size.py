"""Hybrid Attention + Mamba/GDN cache block-size 的教学骨干。

保留上游选择 block size 的关键约束，不分配真实 KV/state cache，也不调用设备 kernel。
"""

from dataclasses import dataclass
from math import lcm


def cdiv(numerator: int, denominator: int) -> int:
    """整数向上取整除法。"""
    if numerator <= 0 or denominator <= 0:
        raise ValueError("page 字节数和对齐粒度必须为正数")
    return (numerator + denominator - 1) // denominator


@dataclass(frozen=True)
class AttentionKernelLayout:
    """决定 Attention backend 对 token block 的最小对齐。"""

    use_mla: bool = False
    backend: str = "FLASH_ATTN"

    @property
    def block_alignment(self) -> int:
        if not self.use_mla:
            return 16
        return 128 if self.backend == "CUTLASS_MLA" else 64


@dataclass(frozen=True)
class HybridBlockPlan:
    mode: str
    kernel_alignment: int
    rounding_granularity: int
    required_attention_tokens: int
    attention_block_size: int
    mamba_block_size: int | None
    attention_page_bytes: int
    mamba_state_page_bytes: int
    mamba_padding_bytes: int


def plan_hybrid_block_size(
    *,
    layout: AttentionKernelLayout,
    mamba_cache_mode: str,
    attention_bytes_per_token: int,
    mamba_state_page_bytes: int,
    mamba_chunk_size: int = 256,
) -> HybridBlockPlan:
    """选择能容纳一个 recurrent state page 的最小合法 Attention block。

    ``all`` 需要在一次 Mamba forward 内导出多个 block 边界状态，因此还要
    对齐 Mamba kernel 的 chunk_size。``align``/``none`` 只按 Attention
    backend 粒度取整；其中 ``align`` 随后共享同一个 Mamba block size。
    """
    if mamba_cache_mode not in {"all", "align", "none"}:
        raise ValueError("mamba_cache_mode 必须是 all、align 或 none")

    kernel_alignment = layout.block_alignment
    required_tokens = cdiv(mamba_state_page_bytes, attention_bytes_per_token)

    if mamba_cache_mode == "all":
        # 同时满足 Mamba chunk 与 Attention backend 的 tile/page 对齐。
        rounding_granularity = lcm(mamba_chunk_size, kernel_alignment)
        attention_block_size = rounding_granularity * cdiv(
            required_tokens, rounding_granularity
        )
    else:
        # 只选满足 backend 对齐和 page 容量的最小值，以减少 state page padding。
        rounding_granularity = kernel_alignment
        attention_block_size = kernel_alignment * cdiv(
            mamba_state_page_bytes,
            kernel_alignment * attention_bytes_per_token,
        )

    attention_page_bytes = attention_block_size * attention_bytes_per_token
    assert attention_page_bytes >= mamba_state_page_bytes

    # all/align 都以 block 边界保存可恢复状态；none 不建立 Mamba prefix block。
    mamba_block_size = (
        attention_block_size if mamba_cache_mode in {"all", "align"} else None
    )
    return HybridBlockPlan(
        mode=mamba_cache_mode,
        kernel_alignment=kernel_alignment,
        rounding_granularity=rounding_granularity,
        required_attention_tokens=required_tokens,
        attention_block_size=attention_block_size,
        mamba_block_size=mamba_block_size,
        attention_page_bytes=attention_page_bytes,
        mamba_state_page_bytes=mamba_state_page_bytes,
        mamba_padding_bytes=attention_page_bytes - mamba_state_page_bytes,
    )
