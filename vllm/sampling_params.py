"""公开 API 的请求参数；不同于全局 VllmConfig。默认 greedy 便于阅读轨迹。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class SamplingParams:
    max_tokens: int = 4
    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int = 0
    prompt_logprobs: int | None = None

    def __post_init__(self):
        if self.max_tokens < 1 or self.temperature < 0 or not 0 < self.top_p <= 1:
            raise ValueError("invalid max_tokens / temperature / top_p")
        if self.top_k != -1 and self.top_k < 1:
            raise ValueError("top_k must be -1 or positive")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")
