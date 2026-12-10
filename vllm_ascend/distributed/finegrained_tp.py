"""Fine-grained TP 沿 DP 轴为子模块建组，可与普通 TP 的词表切分叠加。
本模型接入 embedding/LM head；o_proj/MLP 特定 decode 条件见同目录 Markdown。
"""
class FineGrainedTP:
    # 保存子模块 TP 配置和符号通信后端。
    def __init__(self, config, backend):
        # self.c：配置
        # self.b：符号后端
        self.c, self.b = config, backend

    # 按 embedding 子组交换 token、查询词表分片并返回请求 owner。
    def embedding(self, ids):
        size = self.c.finegrained_embedding_tp
        if size == 1:
            local = self.b.emit("vocab_parallel_embedding", ids)
            return (self.b.emit("HCCL.embedding_standard_TP_all_reduce", local)
                    if self.c.parallel.tp > 1 else local)
        padded = self.b.emit("FineTP.pad_token_ids_to_group_capacity", ids,
                             group="DP-axis embedding subgroup", size=size,
                             idle="dummy ranks must also join")
        gathered = self.b.emit("FineTP.embedding_all_gather", padded)
        local = self.b.emit("FineTP.lookup_vocab_shard", gathered,
                            slice="vocab / (standard_TP * embedding_fine_TP)")
        restored = self.b.emit("FineTP.embedding_reduce_scatter", local)
        owned = self.b.emit("FineTP.trim_to_request_owner_tokens", restored)
        return (self.b.emit("HCCL.embedding_standard_TP_all_reduce", owned)
                if self.c.parallel.tp > 1 else owned)

    # 按 LM head 子组计算词表分片并交换 logits 给请求 owner。
    def logits(self, hidden):
        size = self.c.finegrained_lmhead_tp
        if size == 1:
            return self.b.emit("vocab_parallel_lm_head", hidden)
        padded = self.b.emit("FineTP.pad_hidden_to_fixed_logits_capacity", hidden,
                             size=size, shape="max_requests * max_decode_query_len")
        gathered = self.b.emit("FineTP.lmhead_all_gather", padded)
        local = self.b.emit("FineTP.local_vocab_GEMM", gathered)
        owners = self.b.emit("FineTP.lmhead_all_to_all_to_request_owners", local)
        return self.b.emit("FineTP.trim_padding_logits", owners)

    # 校验 decode 条件后展开子模块的 gather、GEMM 和规约。
    def decode_component(self, x, module, size, token_counts, is_prefill=False):
        # 泛化机制示例：上游 o_proj/MLP 路径只适用符合条件的 PD decode 部署。
        if (self.c.role != "decode" or self.c.parallel.tp != 1 or self.c.parallel.pp != 1
                or self.c.parallel.pcp != 1 or self.c.graph == "NONE" or is_prefill):
            raise ValueError("o_proj/MLP fine TP needs graph-dispatched PD decode, TP=PP=PCP=1")
        if self.c.parallel.dp % size or len(set(token_counts)) != 1:
            raise ValueError("fine TP group size and per-step token counts must agree")
        gathered = self.b.emit("FineTP.component_all_gather", x, module=module, size=size)
        local = self.b.emit("FineTP.component_weight_shard_GEMM", gathered, module=module)
        return self.b.emit("FineTP.component_reduce_scatter", local, module=module)
