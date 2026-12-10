"""唯一教学模型：Qwen3.8-Flash-Next（上游内部架构名 Qwen4Exp）。

沿用 Ascend 当前包装的 amd/model.py 路径；amd 是上游共享控制流的来源，
不意味着 Ascend 执行 AMD 内核。只保留四层，维度/专家数见 config.py。
"""
from vllm.models.qwen4_exp.common.hyperconnection import HyperConnection
from vllm.models.qwen4_exp.common.ple import PLELayer
from vllm.models.qwen4_exp.common.qsa import QSAAttention
from vllm.model_executor.layers.gdn import GatedDeltaNet
from vllm_ascend.ops.fused_moe.fused_moe import FusedMoE
from vllm_ascend.worker.layerwise_offload import LayerwiseOffloader
from vllm_ascend.distributed.finegrained_tp import FineGrainedTP


class Qwen4ExpDecoderLayer:
    # 按层类型构造注意力、HC、MoE 和可选 PLE。
    def __init__(self, config, backend, parallel, quant, eplb, hot, index):
        # self.c：配置
        # self.b：符号后端
        # self.p：并行组
        # self.i：层编号
        self.c, self.b, self.p, self.i = config, backend, parallel, index
        # self.kind：层类型
        self.kind = config.layers[index]
        # self.attn_hc：注意力残差
        self.attn_hc = HyperConnection(backend)
        # self.mlp_hc：MLP 残差
        self.mlp_hc = HyperConnection(backend)
        # self.attn：注意力层
        self.attn = (GatedDeltaNet(backend, parallel, quant) if self.kind == "linear_attention"
                     else QSAAttention(config, backend, parallel, quant, hot))
        # self.moe：专家层
        self.moe = FusedMoE(config, backend, parallel, quant, eplb)
        # self.ple：PLE 层
        self.ple = PLELayer(backend, parallel, config) if index == 1 else None

    # 按 PLE、HC、注意力和 MoE 顺序执行一个 decoder 层。
    def forward(self, streams, ids, positions, meta, prefill):
        if self.ple:
            streams = self.ple.forward(streams, ids, meta)
        residual, block_input, gates = self.attn_hc.mix(streams)
        full_input = self.p.gather_sequence(block_input)
        if self.kind == "linear_attention":
            out = self.attn.forward(full_input, meta, prefill, self.i)
        else:
            out = self.attn.forward(full_input, positions, meta, prefill, self.i)
        streams = self.attn_hc.combine(residual, self.p.reduce_sequence(out), gates)
        residual, block_input, gates = self.mlp_hc.mix(streams)
        moe_input = self.p.gather_sequence(block_input)
        out = self.moe.forward(moe_input, self.i)
        return self.mlp_hc.combine(residual, self.p.reduce_sequence(out), gates)


class Qwen4ExpForConditionalGeneration:
    # 构造本 PP 段的模型层及缓存卸载、细粒度 TP 接口。
    def __init__(self, config, backend, parallel, quant, eplb, hot):
        # self.c：配置
        # self.b：符号后端
        # self.p：并行组
        self.c, self.b, self.p = config, backend, parallel
        # self.layers：模型层
        self.layers = {i: Qwen4ExpDecoderLayer(config, backend, parallel, quant, eplb, hot, i)
                       for i in parallel.layer_range(len(config.layers))}
        # self.layerwise：逐层卸载器
        self.layerwise = LayerwiseOffloader(backend) if config.layerwise_offload else None
        # self.aux_taps：辅助特征
        self.aux_taps = []
        # self.fine_tp：细粒度 TP
        self.fine_tp = FineGrainedTP(config, backend)

    # 执行本 PP 段的模型层并返回中间状态或最终双路 hidden。
    def forward(self, ids, positions, meta, prefill, embeddings=None, intermediate=None):
        if self.p.coord[1] == 0:
            x = embeddings if embeddings is not None else self.fine_tp.embedding(ids)
            x = self.p.shard_sequence(x)
            streams = self.b.emit("HC.expand_streams", x, count=self.c.hc_count)
        else:
            streams = self.p.shard_sequence(intermediate)
        self.aux_taps = []
        for layer in self.layers.values():
            layer_meta = meta
            if self.layerwise and layer.kind == "indexed_attention":
                reusable = self.layerwise.acquire(layer.i, "attention_KV_layout")
                layer_meta = self.b.emit("Layerwise.bind_into_attention_metadata", meta, reusable)
            streams = layer.forward(streams, ids, positions, layer_meta, prefill)
            if self.layerwise and layer.kind == "indexed_attention":
                self.layerwise.save_and_send(layer.i, "attention_KV_layout", layer.attn.last_kv_write)
            self.aux_taps.append(self.b.emit("Target.aux_layer_tap", streams, layer=layer.i))
        if self.layerwise:
            self.layerwise.drain()
        # 显式 combine 已在每层完成；上游延迟 combine 必须在 PP 边界物化。
        if self.p.coord[1] < self.c.parallel.pp - 1:
            return self.p.gather_sequence(streams)
        final = self.b.emit("HC.final_mixer_and_norm", streams)
        # MTP 消费 pre-final-mixer 多路状态，不能把 LM head 单路 hidden 代替它。
        return self.p.gather_sequence(final), self.p.gather_sequence(streams)

    # 计算词表分片 logits 并按需完成 TP 汇集。
    def compute_logits(self, hidden):
        local = self.fine_tp.logits(hidden)
        return self.p.collective("all_gather_vocab", local) if self.p.c.tp > 1 else local
