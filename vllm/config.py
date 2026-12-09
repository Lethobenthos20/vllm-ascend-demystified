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
    graph: str = "FULL_DECODE_ONLY"  # 还支持 FULL_AND_PIECEWISE
    graph_buckets: tuple = (1, 2, 4, 8, 16)
    graph_request_buckets: tuple = (1, 2, 4, 8)
    graph_support: str = "UNIFORM_BATCH"  # backend capability: NEVER / UNIFORM_BATCH / ALWAYS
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
    speculative_method: str = "mtp"  # mtp / dspark / dflash / ngram / suffix
    adaptive_verification: bool = False
    cache_backend: str = "none"  # none / cpu / ascendstore / mooncake
    layerwise_offload: bool = False
    ple_offload: bool = True
    shared_ple: bool = False
    shared_ple_backend: str = "a3"
    load_format: str = "default"  # default / rfork
    finegrained_embedding_tp: int = 1
    finegrained_lmhead_tp: int = 1
    batch_invariant: bool = False

    def validate(self):
        self.parallel.validate()
        if self.graph not in ("NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"):
            raise ValueError("unknown graph mode")
        if self.cache_backend not in ("none", "cpu", "ascendstore", "mooncake"):
            raise ValueError("unknown cache backend")
        # 来自 Ascend Qwen4ExpModel.__init__；不能把并行开关随意全开。
        if self.parallel.pcp > 1 and self.parallel.dcp != 1:
            raise ValueError("此源码快照的 Qwen4Exp PCP 要求 DCP=1")
        if self.hisparse and self.kv_dtype != "bf16":
            raise ValueError("此快照的 QSA HiSparse 要求 BF16 KV")
        if self.hisparse and self.sparse_kv_offload:
            raise ValueError("HiSparse 与 sparse KV offload 互斥")
        if self.task == "pool" and self.speculative_tokens:
            raise ValueError("池化分支没有自回归草稿验证")
        if self.speculative_method not in ("mtp", "dspark", "dflash", "ngram", "suffix"):
            raise ValueError("unknown speculative method")
        if self.adaptive_verification and (self.parallel.pp > 1 or self.lora
                                           or self.graph not in ("FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")):
            raise ValueError("adaptive verification requires full decode graph without PP/LoRA")
        if self.layerwise_offload and self.role != "prefill":
            raise ValueError("本教学实现的 layerwise buffer reuse 只用于 Prefill")
        for size in (self.finegrained_embedding_tp, self.finegrained_lmhead_tp):
            if size < 1 or self.parallel.dp % size:
                raise ValueError("fine-grained TP size must divide DP")
            if size > 1 and (self.parallel.pp > 1 or self.parallel.pcp > 1 or self.experts == 0):
                raise ValueError("教学 embedding/LMhead fine-grained TP requires MoE, PP=PCP=1")
        if self.shared_ple and not self.ple_offload:
            raise ValueError("shared PLE requires Host offload")
        if self.shared_ple and (self.speculative_tokens or self.dual_batch_overlap):
            raise ValueError("共享 PLE 指南不承诺 speculative/DBO 叠加")
        if self.shared_ple and self.shared_ple_backend in ("a2", "a5"):
            if self.parallel.pcp != 1 or self.parallel.dcp != 1:
                raise ValueError("shared PLE HIXL requires PCP=DCP=1")
