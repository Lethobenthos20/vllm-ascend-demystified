"""模型配置校正骨干：统一规划 hybrid Attention + Mamba/GDN cache page。

真实 vLLM 在模型配置阶段完成这类通用计算；设备插件只消费结果并选择
具体 kernel。本教学文件保留 block-size 规划的关键条件，不做设备探测。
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
    """描述 Attention 类型与 backend 对 token block 的最小对齐。"""

    use_mla: bool = False
    backend: str = "FLASH_ATTN"

    @property
    def block_alignment(self) -> int:
        # 对应上游 HybridAttentionMambaModelConfig 的关键后端分支。
        if self.use_mla:
            return 128 if self.backend == "CUTLASS_MLA" else 64
        return 16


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


class HybridAttentionMambaModelConfig:
    """把 Attention page 与固定形状 recurrent state page 统一到同一页大小。"""

    @staticmethod
    def plan_cache_block_size(
        *,
        layout: AttentionKernelLayout,
        mamba_cache_mode: str,
        attention_bytes_per_token: int,
        mamba_state_page_bytes: int,
        mamba_chunk_size: int = 256,
    ) -> HybridBlockPlan:
        if mamba_cache_mode not in {"all", "align", "none"}:
            raise ValueError("mamba_cache_mode 必须是 all、align 或 none")

        kernel_alignment = layout.block_alignment
        required_tokens = cdiv(mamba_state_page_bytes, attention_bytes_per_token)

        if mamba_cache_mode == "all":
            # 一次 forward 导出多个边界 state：同时对齐 Mamba chunk 和
            # Attention backend tile/page。
            rounding_granularity = lcm(mamba_chunk_size, kernel_alignment)
            attention_block_size = rounding_granularity * cdiv(
                required_tokens, rounding_granularity
            )
        else:
            # align/none：选择满足 backend 对齐与 page 容量的最小 block，
            # 减少 recurrent state page 的 padding。
            rounding_granularity = kernel_alignment
            attention_block_size = kernel_alignment * cdiv(
                mamba_state_page_bytes,
                kernel_alignment * attention_bytes_per_token,
            )

        attention_page_bytes = attention_block_size * attention_bytes_per_token
        assert attention_page_bytes >= mamba_state_page_bytes

        # all/align 都在 block 边界建立可恢复状态；none 不建立 Mamba prefix block。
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


def plan_hybrid_block_size(**kwargs) -> HybridBlockPlan:
    """供教学示例使用的简短入口。"""
    return HybridAttentionMambaModelConfig.plan_cache_block_size(**kwargs)
