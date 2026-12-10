"""框架级能力入口：python -m examples.framework_features <name>。
所有主链示例仍使用唯一 Qwen3.8 模型；不适用的 FA/KVPP 用独立机制演示。
"""
import sys
from vllm.config import VllmConfig, ParallelConfig
from vllm.demo_backend import SymbolicBackend
from vllm.v1.engine.core import EngineCore
from vllm.entrypoints.openai.api_server import OpenAIServing
from vllm.multimodal.processing import MultiModalProcessor
from vllm_ascend.distributed.ec_transfer.ec_connector.cpu.connector import ECCPUConnector
from vllm_ascend.distributed.kvpp import KVPPManager
from vllm_ascend.attention.flash_attention import FlashAttentionBackend, flash_attention_row
from vllm_ascend.attention.cache_block_size import (
    AttentionKernelLayout,
    plan_hybrid_block_size,
)
from vllm_ascend.attention.head_sharing import (
    HeadLayout,
    HeadSharingAttention,
    MultiLatentAttention,
)
from vllm_ascend.attention.patterns import AttentionPatterns
from vllm_ascend.attention.recurrent_state import (
    RecurrentStateLayer,
    gdn_spec,
    mamba_spec,
    ssm_spec,
)
from vllm_ascend.model_loader.rfork.rfork_loader import RForkModelLoader
from vllm_ascend.distributed.finegrained_tp import FineGrainedTP
from dataclasses import replace


SCENARIOS = ("mtp", "dspark", "dflash", "adaptive", "ngram", "suffix", "cpu-kv",
             "ascendstore", "mooncake", "layerwise", "encoder-offload", "ple-offload",
             "shared-ple", "fine-tp", "batch-invariance", "rfork", "rfork-fallback", "flash", "kvpp",
             "fine-tp-components", "rfork-shared", "attention-variants")


# 创建单个示意服务、运行请求并按需接入外部缓存或多模态输入。
def run_engine(config, backend, prompt=None, external=None, embeddings=None):
    engine = EngineCore(config, backend)
    if external is not None:
        engine.cache.external = external
    req = OpenAIServing(engine).add_request("demo", prompt or [10, 11, 12, 13, 14, 15, 16, 17],
                                           max_tokens=1 if config.role == "prefill" else 5)
    if embeddings is not None:
        engine.executor.embeddings[req.request_id] = embeddings
    engine.run()
    if config.role == "prefill":
        engine.connector.release_source(req.request_id)  # 示例接收 ACK 后回收传输引用
    print("request:", req.status, req.output)
    return engine


# 按场景展开框架级能力，区分模型主链与独立机制示例。
def main(name="adaptive"):
    if name not in SCENARIOS:
        raise ValueError(SCENARIOS)
    c, b = VllmConfig(), SymbolicBackend()
    if name == "kvpp":
        manager = KVPPManager(b, replicas=2)  # 抽象非混合 MLA cache，不实例化另一个模型
        for layer in range(4):
            view = manager.before_attention(layer, local_rank=0)
            updated = b.emit("KVPP.example_attention_compute", view)
            manager.after_attention(layer, updated)
    elif name == "attention-variants":
        hidden = b.emit("AttentionVariants.hidden")
        positions = b.emit("AttentionVariants.positions")
        metadata = b.emit("AttentionVariants.block_tables_lengths_and_state_slots")
        for layout in (HeadLayout(8, 8, 4), HeadLayout(8, 2, 4), HeadLayout(8, 1, 4)):
            HeadSharingAttention(b, layout).forward(hidden, metadata)
        mla = MultiLatentAttention(b)
        mla.forward(hidden, positions, metadata, is_prefill=False)
        for layout in (
            AttentionKernelLayout(),
            AttentionKernelLayout(use_mla=True, backend="ASCEND_MLA"),
            AttentionKernelLayout(use_mla=True, backend="CUTLASS_MLA"),
        ):
            for mode in ("all", "align"):
                plan = plan_hybrid_block_size(
                    layout=layout,
                    mamba_cache_mode=mode,
                    attention_bytes_per_token=2 * 1024,
                    mamba_state_page_bytes=788 * 1024,
                    mamba_chunk_size=256,
                )
                b.emit(
                    "HybridCache.plan_block_size",
                    attention_kind="MLA" if layout.use_mla else "ordinary",
                    backend=layout.backend,
                    mode=mode,
                    kernel_alignment=plan.kernel_alignment,
                    rounding_granularity=plan.rounding_granularity,
                    attention_block_size=plan.attention_block_size,
                    mamba_block_size=plan.mamba_block_size,
                    mamba_padding_bytes=plan.mamba_padding_bytes,
                )
        for spec in (ssm_spec(), mamba_spec(), gdn_spec()):
            RecurrentStateLayer(b, spec).forward(
                hidden, metadata, is_prefill=True, speculative_tokens=3)
        patterns = AttentionPatterns(b)
        paged_kv, query = b.emit("AttentionVariants.paged_KV"), b.emit("AttentionVariants.query")
        patterns.sliding_window(query, paged_kv, metadata, window=4)
        patterns.indexed_sparse(query, paged_kv, metadata, topk=2)
        patterns.cross_attention(query, b.emit("AttentionVariants.encoder_states"), metadata)
        patterns.attention_sink(query, paged_kv, metadata, sink_tokens=1, window=4)
    elif name == "flash":
        fa = FlashAttentionBackend(b)
        fa.forward(b.emit("Q"), b.emit("paged_KV"), b.emit("valid_lengths_and_causal_metadata"))
        print("online softmax row:", flash_attention_row([1., 0.], [[1., 0.], [0., 1.]], [[2., 0.], [0., 4.]]))
    elif name == "rfork-fallback":
        RForkModelLoader(c, b).load(seed_available=False)
    elif name == "rfork-shared":
        RForkModelLoader(c, b).load(shared_target=True)
    elif name == "fine-tp-components":
        c = replace(c, role="decode", parallel=ParallelConfig(dp=2, ep=True))
        for component in ("o_proj", "dense_mlp"):
            FineGrainedTP(c, b).decode_component(b.emit("activation"), component, 2, [4, 4])
    elif name in ("cpu-kv", "ascendstore", "mooncake"):
        c.cache_backend = "cpu" if name == "cpu-kv" else name
        first = run_engine(c, b)
        # 第二个 engine 没有任何 HBM prefix，复用外部逻辑块；目的物理页重新分配。
        run_engine(c, b, prompt=[10, 11, 12, 13, 30, 31, 32, 33], external=first.cache.external)
    else:
        if name in ("mtp", "dspark", "dflash", "adaptive", "ngram", "suffix"):
            c.speculative_tokens = 3
            c.speculative_method = "dspark" if name == "adaptive" else name
            c.adaptive_verification = name == "adaptive"
        elif name == "layerwise":
            c.role, c.layerwise_offload, c.cache_backend = "prefill", True, "ascendstore"
            c.layers = c.layers * 2  # 同一模型两个 indexed 层，展示跨层等待后复用
        elif name == "shared-ple":
            c.shared_ple = True
        elif name == "fine-tp":
            c.parallel = ParallelConfig(dp=2, ep=True)
            c.finegrained_embedding_tp = c.finegrained_lmhead_tp = 2
        elif name == "batch-invariance":
            c.batch_invariant = True
        elif name == "rfork":
            c.load_format = "rfork"
        if name == "encoder-offload":
            mm = MultiModalProcessor(b, ECCPUConnector(b))
            mm.encode("image+processor-config", "pixels")
            mm.encoder_cache.clear()  # 模拟 NPU encoder cache 淘汰；Host 副本仍在
            restored = mm.encode("image+processor-config", "same pixels")
            embeddings, _ = mm.merge([10, 11, 12, 13], "image+processor-config", restored)
            run_engine(c, b, prompt=[10, 11, 12, 13], embeddings=embeddings)
        else:
            prompt = [2, 2, 2, 2, 2, 2, 2, 2] if name in ("ngram", "suffix") else None
            run_engine(c, b, prompt=prompt)
    b.dump()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "adaptive")
