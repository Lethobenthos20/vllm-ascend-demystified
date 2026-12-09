"""配置是调用链的起点。缩小维度，不改变特性所属的控制层。"""
from dataclasses import dataclass, field


@dataclass
class ParallelConfig:
    tp: int = 1
    pp: int = 1
    dp: int = 1
    pcp: int = 1
    dcp: int = 1  # DCP 划分 TP 组，不能再乘一次 world_size
    ep: bool = False  # 专家组跨 DP × PCP × TP；PP 各有自己的专家层
    sp: bool = False

    def validate(self):
        assert self.tp % self.dcp == 0
        assert min(self.tp, self.pp, self.dp, self.pcp, self.dcp) > 0


@dataclass
class VllmConfig:
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    model: str = "Qwen3.8-Flash-Next"
    hidden: int = 64
    layers: tuple = ("linear_attention", "linear_attention", "linear_attention", "indexed_attention")
    hc_count: int = 4
    experts: int = 8
    top_k: int = 2
    block_size: int = 4
    num_blocks: int = 64
    token_budget: int = 8
    chunk_size: int = 4
    max_length: int = 128
    prefix_cache: bool = True
    graph: str = "FULL_DECODE_ONLY"  # NONE / PIECEWISE / FULL / FULL_DECODE_ONLY
    graph_buckets: tuple = (1, 2, 4, 8, 16)
    quant: str = "W8A8_DYNAMIC"  # NONE / W8A16 / W4A16 / W8A8_DYNAMIC
    kv_dtype: str = "bf16"
    hisparse: bool = False
    sparse_kv_offload: bool = False
    speculative_tokens: int = 0
    async_scheduling: bool = False
    eplb: bool = False
    role: str = "colocated"  # encoder / prefill / decode
    task: str = "generate"  # pool 为框架教学适配器，非原始 checkpoint 能力声明
    pool_method: str = "LAST"
    lora: bool = False
    structured_output: bool = False
    weight_offload: bool = False
    dual_batch_overlap: bool = False

    def validate(self):
        self.parallel.validate()
        # 来自 Ascend Qwen4ExpModel.__init__；不能把并行开关随意全开。
        if self.parallel.pcp > 1 and self.parallel.dcp != 1:
            raise ValueError("此源码快照的 Qwen4Exp PCP 要求 DCP=1")
        if self.hisparse and self.kv_dtype != "bf16":
            raise ValueError("此快照的 QSA HiSparse 要求 BF16 KV")
        if self.hisparse and self.sparse_kv_offload:
            raise ValueError("HiSparse 与 sparse KV offload 互斥")
        if self.task == "pool" and self.speculative_tokens:
            raise ValueError("池化分支没有自回归草稿验证")
