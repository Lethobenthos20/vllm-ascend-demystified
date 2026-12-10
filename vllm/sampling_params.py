"""公开 API 的请求参数；不同于全局 VllmConfig。默认 greedy 便于阅读轨迹。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class SamplingParams:
    # self.max_tokens：生成上限
    max_tokens: int = 4
    # self.temperature：采样温度
    temperature: float = 0.0
    # self.top_k：候选截断数
    top_k: int = -1
    # self.top_p：累积概率阈值
    top_p: float = 1.0
    # self.repetition_penalty：重复惩罚
    repetition_penalty: float = 1.0
    # self.seed：随机种子
    seed: int = 0
    # self.prompt_logprobs：提示概率请求
    prompt_logprobs: int | None = None

    # 校验生成长度、采样阈值和重复惩罚参数。
    def __post_init__(self):
        if self.max_tokens < 1 or self.temperature < 0 or not 0 < self.top_p <= 1:
            raise ValueError("invalid max_tokens / temperature / top_p")
        if self.top_k != -1 and self.top_k < 1:
            raise ValueError("top_k must be -1 or positive")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")
