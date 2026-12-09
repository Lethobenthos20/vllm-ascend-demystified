"""公开教学 API；包内模块结构仍与上游对应。"""
from vllm.entrypoints.llm import LLM
from vllm.sampling_params import SamplingParams

__all__ = ["LLM", "SamplingParams"]
