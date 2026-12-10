"""Ascend 教学兼容入口；通用 block-size 规划由 vLLM 模型配置层持有。"""

from vllm.model_executor.models.config import (
    AttentionKernelLayout,
    HybridAttentionMambaModelConfig,
    HybridBlockPlan,
    cdiv,
    plan_hybrid_block_size,
)

__all__ = [
    "AttentionKernelLayout",
    "HybridAttentionMambaModelConfig",
    "HybridBlockPlan",
    "cdiv",
    "plan_hybrid_block_size",
]
