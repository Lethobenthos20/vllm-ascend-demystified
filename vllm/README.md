# 在 vLLM 目录里如何找到各项特性

Status: current — 源码参考提交见仓库根 README。

vLLM 的目录主要按职责分层，而不是按特性命名。一项特性通常贯穿 config、scheduler、cache、runner、model/backend；只看模型文件或搜索同名文件，会漏掉公共链路。

上一版教学代码还把部分通用逻辑合并进 Ascend 文件，例如只有 `ACLGraphManager`，因此难以看出 vLLM 的职责。本次补出通用 graph descriptor/dispatch、InputBatch/RequestStates、KVCacheSpec/Group 和 AttentionGroup，并让 NPU runner 继承它们。部分设备算子仍按已有教学压缩直接注入模型，并未重新复制一套生产注册系统。

| 你想找的能力 | 本仓 vLLM 骨干 | Ascend 接入或专用部分 |
|---|---|---|
| Prefix / Chunked Prefill / KV | [scheduler](v1/core/sched/scheduler.py)、[调度逐段阅读](v1/core/sched/README.md)、[KVCacheManager](v1/core/kv_cache_manager.py) | 外部 Store、NPU 格式、搬运/connector |
| MRV2 | [GPUModelRunner](v1/worker/gpu/model_runner.py)、[InputBatch](v1/worker/gpu/input_batch.py) | `vllm_ascend/worker/v2/model_runner.py` 继承与 padding 钩子 |
| Graph / 档位 | [CudaGraphManager](v1/worker/gpu/cudagraph_utils.py) | `ACLGraphManager` 复用策略，替换 compiler/runtime |
| CacheSpec / Group | [kv_cache_interface.py](v1/kv_cache_interface.py)、[attn_utils.py](v1/worker/gpu/attn_utils.py) | attention backend 的布局、kernel block 和参数更新 |
| Hybrid block size | [模型配置校正](model_executor/models/config.py)：Attention/MLA 对齐、Mamba page 容量、`all`/`align` 规划 | Ascend backend 消费结果并选择设备 kernel；不重复决定通用 block size |
| Attention 结构与状态 | 通用层接口、KVCacheSpec、Mamba/MLA backend 由上游分层承载 | [教学导航](../vllm_ascend/attention/README.md)：MHA/GQA/MQA、MLA、SSM/Mamba/GDN、滑窗/稀疏/Cross 与 Flash/Paged |
| TP/PP/DP/EP/SP/PCP/DCP | [parallel_state](distributed/parallel_state.py)、executor 与模型边界 | HCCL、Ascend PCP metadata、细粒度子组 |
| Speculative decoding | [spec_decode](v1/spec_decode/README.md)、sampler 与 scheduler | NPU draft metadata、graph、设备算子和匹配的 draft checkpoint |
| Pooling / MM | pooler、[multimodal](multimodal/processing.py) | NPU 算子、EC 传输与 Host offload |
| EPLB / Quant / HiSparse | 实际上游也有公共接口/机制；本教学版未逐层复刻全部公共类 | 教学实现集中在 `vllm_ascend` 对应文件，见根目录能力表 |

不要把“教学文件未完整镜像”误认为“上游 vLLM 没有该功能”。例如，上游有 `vllm/distributed/eplb/`、`vllm/model_executor/layers/quantization/` 和 `vllm/v1/hisparse/`；本仓只选了说明流程所需的骨干。

读 Attention 时先判断问题属于哪一层：模型头布局/可见性、KV 或 recurrent state 表示、CacheSpec/manager、backend metadata，还是 Flash/Paged/NPU kernel。跨层使用同一个“attention”名称并不表示它们可互相替代；例如 GQA 降低 KV heads，FlashAttention 降低中间 IO，PagedAttention 管理物理页，三者可以叠加但职责不同。

建议按 `LLM/API → EngineCore → Scheduler/Cache → Executor/Worker → MRV2 → Model/backend → Sample/Pool → Commit` 读。先看[MRV2 及缓存/图管理](v1/worker/gpu/README.md)，再回各特性模块，而不是从 `qwen4_exp` 文件反推整个框架。

官方入口：[Usage](https://docs.vllm.ai/en/stable/usage/)、[API](https://docs.vllm.ai/en/stable/api/)、[Contributing](https://docs.vllm.ai/en/stable/contributing/#job-board)。文档会变化，具体实现以根 README 的固定提交为准。

## 调度案例补充 · PR #26599

从 [Mamba 停点与请求等宽](v1/core/sched/README.md#mtp-tail) 读到 [Ascend 占位恢复](../vllm_ascend/core/README.md)，再运行 `python -m examples.mtp_tail`。观察同一个请求为何只差 1 个真实 token，却需要 4 个验证位置。
