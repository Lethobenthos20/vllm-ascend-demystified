"""配置是调用链的起点。缩小维度，不改变特性所属的控制层。"""
from dataclasses import dataclass, field


@dataclass
class ParallelConfig:
    # self.tp：张量并行数
    tp: int = 1
    # self.pp：流水线段数
    pp: int = 1
    # self.dp：数据并行数
    dp: int = 1
    # self.pcp：预填充上下文数
    pcp: int = 1
    # self.dcp：解码上下文数
    dcp: int = 1  # DCP 划分 TP 组，不能再乘一次 world_size
    # self.ep：专家并行开关
    ep: bool = False  # 专家组跨 DP × PCP × TP；PP 各有自己的专家层
    # self.sp：序列并行开关
    sp: bool = False

    # 检查并行规模和 TP 内 DCP 分组是否有效。
    def validate(self):
        assert self.tp % self.dcp == 0
        assert min(self.tp, self.pp, self.dp, self.pcp, self.dcp) > 0


@dataclass
class VllmConfig:
    # self.parallel：并行配置
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    # self.model：模型身份
    model: str = "Qwen3.8-Flash-Next"
    # self.hidden：隐藏维度
    hidden: int = 64
    # self.layers：层类型表
    layers: tuple = ("linear_attention", "linear_attention", "linear_attention", "indexed_attention")
    # self.hc_count：残差流数
    hc_count: int = 4
    # self.experts：专家总数
    experts: int = 8
    # self.top_k：候选数量
    top_k: int = 2
    # self.block_size：块 token 数
    block_size: int = 4
    # self.num_blocks：物理页数
    num_blocks: int = 64
    # self.token_budget：轮次预算
    token_budget: int = 8
    # self.chunk_size：预填充块长
    chunk_size: int = 4
    # self.max_length：上下文上限
    max_length: int = 128
    # self.prefix_cache：前缀缓存开关
    prefix_cache: bool = True
    # self.graph：图模式配置
    graph: str = "FULL_DECODE_ONLY"  # 还支持 FULL_AND_PIECEWISE
    # self.graph_buckets：token 档位
    graph_buckets: tuple = (1, 2, 4, 8, 16)
    # self.graph_request_buckets：请求档位
    graph_request_buckets: tuple = (1, 2, 4, 8)
    # self.graph_support：后端图能力
    graph_support: str = "UNIFORM_BATCH"  # backend capability: NEVER / UNIFORM_BATCH / ALWAYS
    # self.quant：量化方案
    quant: str = "W8A8_DYNAMIC"  # NONE / W8A16 / W4A16 / W8A8_DYNAMIC
    # self.kv_dtype：KV 数据类型
    kv_dtype: str = "bf16"
    # self.hisparse：HiSparse 开关
    hisparse: bool = False
    # self.sparse_kv_offload：稀疏卸载开关
    sparse_kv_offload: bool = False
    # self.speculative_tokens：草稿上限
    speculative_tokens: int = 0
    # self.async_scheduling：异步调度开关
    async_scheduling: bool = False
    # self.eplb：专家均衡开关
    eplb: bool = False
    # self.role：部署角色
    role: str = "colocated"  # encoder / prefill / decode
    # self.task：任务类型
    task: str = "generate"  # pool 为框架教学适配器，非原始 checkpoint 能力声明
    # self.pool_method：池化方式
    pool_method: str = "LAST"
    # self.lora：LoRA 开关
    lora: bool = False
    # self.structured_output：结构化输出开关
    structured_output: bool = False
    # self.weight_offload：权重卸载开关
    weight_offload: bool = False
    # self.dual_batch_overlap：双批重叠开关
    dual_batch_overlap: bool = False
    # self.speculative_method：草稿策略
    speculative_method: str = "mtp"  # mtp / dspark / dflash / ngram / suffix
    # self.adaptive_verification：变长验证开关
    adaptive_verification: bool = False
    # self.cache_backend：外部缓存后端
    cache_backend: str = "none"  # none / cpu / ascendstore / mooncake
    # self.layerwise_offload：逐层卸载开关
    layerwise_offload: bool = False
    # self.ple_offload：PLE 卸载开关
    ple_offload: bool = True
    # self.shared_ple：共享表开关
    shared_ple: bool = False
    # self.shared_ple_backend：共享表后端
    shared_ple_backend: str = "a3"
    # self.load_format：加载方式
    load_format: str = "default"  # default / rfork
    # self.finegrained_embedding_tp：嵌入 TP 数
    finegrained_embedding_tp: int = 1
    # self.finegrained_lmhead_tp：输出头 TP 数
    finegrained_lmhead_tp: int = 1
    # self.batch_invariant：批次不变开关
    batch_invariant: bool = False

    # 检查教学功能开关和已知组合约束。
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
