"""只保留改变调度决策的状态；token ID 用整数，数值输出是教学占位值。"""
from dataclasses import dataclass, field
from vllm.sampling_params import SamplingParams


@dataclass
class Request:
    # self.request_id：请求标识
    request_id: str
    # self.prompt：提示 token
    prompt: list[int]
    # self.max_tokens：生成上限
    max_tokens: int = 4
    # self.output：确认输出
    output: list[int] = field(default_factory=list)
    # self.draft：候选草稿
    draft: list[int] = field(default_factory=list)
    # self.computed：已算位置
    computed: int = 0
    # self.reserved：在途预留数
    reserved: int = 0  # 已派发未提交；异步时和 computed 分开
    # self.status：请求状态
    status: str = "WAITING"
    # self.epoch：请求代次
    epoch: int = 0  # 抢占/取消后，旧异步结果失效
    # self.adapter：适配器标识
    adapter: str = "base"
    # self.mm_hash：媒体身份
    mm_hash: str = ""
    # self.encoder_ready：特征就绪
    encoder_ready: bool = True
    # self.remote_kv_ready：远端 KV 就绪
    remote_kv_ready: bool = True
    # self.sampling：采样参数
    sampling: SamplingParams = field(default_factory=SamplingParams)

    # self.pool_output：池化结果
    pool_output: object = None

    # 返回已确认的 prompt 与生成 token 序列。
    @property
    def tokens(self):
        return self.prompt + self.output

    # 计算尚未派发的输入与草稿 token 需求。
    @property
    def demand(self):
        return len(self.tokens) + len(self.draft) - self.computed - self.reserved


@dataclass(frozen=True)
class Work:
    # self.request_id：请求标识
    request_id: str
    # self.epoch：请求代次
    epoch: int
    # self.start：起始位置
    start: int
    # self.token_ids：输入 token
    token_ids: tuple[int, ...]
    # self.is_prefill：预填充标志
    is_prefill: bool
    # self.final_prompt_chunk：末尾提示块
    final_prompt_chunk: bool
    # self.blocks：物理页
    blocks: tuple[int, ...]
    # self.draft：候选草稿
    draft: tuple[int, ...] = ()
    # self.sampling：采样参数
    sampling: SamplingParams = field(default_factory=SamplingParams)
    # self.token_history：确认历史
    token_history: tuple[int, ...] = ()  # penalties 使用完整已确认历史，不能只看当前 chunk


@dataclass
class SchedulerOutput:
    # self.work：调度任务
    work: list[Work] = field(default_factory=list)
    # self.finished：完成请求
    finished: list[str] = field(default_factory=list)


@dataclass
class RunnerResult:
    # self.work：调度任务
    work: Work
    # self.sampled：采样 token
    sampled: list[int] = field(default_factory=list)
    # self.accepted_drafts：接受草稿数
    accepted_drafts: int = 0
    # self.pooled：池化结果
    pooled: object = None
