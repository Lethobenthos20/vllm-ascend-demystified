"""只保留改变调度决策的状态；token ID 用整数，数值输出是教学占位值。"""
from dataclasses import dataclass, field


@dataclass
class Request:
    request_id: str
    prompt: list[int]
    max_tokens: int = 4
    output: list[int] = field(default_factory=list)
    draft: list[int] = field(default_factory=list)
    computed: int = 0
    reserved: int = 0  # 已派发未提交；异步时和 computed 分开
    status: str = "WAITING"
    epoch: int = 0  # 抢占/取消后，旧异步结果失效
    adapter: str = "base"
    mm_hash: str = ""
    encoder_ready: bool = True
    remote_kv_ready: bool = True

    @property
    def tokens(self):
        return self.prompt + self.output

    @property
    def demand(self):
        return len(self.tokens) + len(self.draft) - self.computed - self.reserved


@dataclass(frozen=True)
class Work:
    request_id: str
    epoch: int
    start: int
    token_ids: tuple[int, ...]
    is_prefill: bool
    final_prompt_chunk: bool
    blocks: tuple[int, ...]
    draft: tuple[int, ...] = ()


@dataclass
class SchedulerOutput:
    work: list[Work] = field(default_factory=list)
    finished: list[str] = field(default_factory=list)


@dataclass
class RunnerResult:
    work: Work
    sampled: list[int] = field(default_factory=list)
    accepted_drafts: int = 0
    pooled: object = None
