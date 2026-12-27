# vLLM / vLLM-Ascend 看得懂的源码骨干

Status: current — 教学代码，参考快照固定于 2026-12-10。

“2026-12-10”是本仓选择、核对参考快照的日期，不是上游提交日期。时间统一按北京时间（UTC+08:00）列出：

| 参考仓库 | 固定 commit | AuthorDate | CommitDate |
|---|---|---|---|
| vLLM | [`650396c3f6a5680ebe20f9eee1a154050ea76f19`](https://github.com/vllm-project/vllm/commit/650396c3f6a5680ebe20f9eee1a154050ea76f19) | 2026-12-09 09:29:04 | 2026-12-09 09:29:04 |
| vLLM-Ascend | [`cccd7e7fc6b33d043213679be8b239e3f7a0d047`](https://github.com/vllm-project/vllm-ascend/commit/cccd7e7fc6b33d043213679be8b239e3f7a0d047) | 2026-12-09 23:08:14 | 2026-12-09 23:08:14 |

教学仓库维护与本次提交署名：[Lethobenthos20](https://github.com/Lethobenthos20)。参考源码的作者和贡献者归属仍见上游及 NOTICE。

以 **Qwen3.8-Flash-Next** 为唯一模型，沿着请求、调度、缓存、并行执行、模型、采样和回传读懂推理框架。保留原仓库的关键目录与类名，中文注释解释状态为什么在这里改变。没有测试目录、模型权重、训练代码和模型家族集合。

这是**符号教学实现**：Python 控制流与请求/页池状态能够运行；张量操作记录为有依赖的节点，不产生模型数值，也不连接真实通信、NPU、Mooncake 或 ACL Graph。输出 token `2` 来自显式固定的小词表示例，绝不是模型预测。文件里的 `emit(...)` 是数值/设备边界；调度、分配、映射、接受/拒绝和分支写在边界之外。

## AISBench 真实服务压测专题

编译与图模式专题：[Qwen4：torch.compile、增强图、静态内核与 Decode 图回放](docs/qwen4-compile-graph.md)，附公开上游真实源码及来源哈希。说明两个优化开关与 `FULL_DECODE_ONLY` 的区别、为什么启动时会编译，以及怎样证明优化实际生效；该补充单独固定 2026-12-27 版本，不改变本仓教学引擎的原参考快照。

[RR、burstiness、并发与延迟](docs/rr-burstiness.md) 解释不限速、均匀和随机发包，以及单条 E2E 与整组测试时间的区别，附泊松分布图和已核对的 20 条实测对照。[实际使用的客户端脚本](tools/aisbench_test/README.md) 收录用户提供的完整真实测试脚本、配置与辅助模块，保留来源哈希，提供脱敏路径配置和离线结果读取。该客户端需要真实 AISBench 与模型服务，独立于本仓的符号教学引擎。

## 调度补充案例 · PR #26599

[原讲义全文 · 15 页可检索 Markdown 与原版图](vllm/v1/core/sched/mamba-prefix-mtp.md) · [前缀查找和检查点](vllm/v1/core/sched/README.md#hybrid-prefix) · [Worker 选图](vllm/v1/worker/gpu/README.md#mixed-width)

先运行 `python -m examples.mamba_prefix`，观察 KV 页齐全时为何还要找 S8，以及 100 个真实 token 如何分成 24 和 76 两步。

为什么只剩一个真实 token，仍要保留四个验证位置？从 [vLLM 的 Mamba 状态停点](vllm/v1/core/sched/README.md#mtp-tail) 读到 [vLLM-Ascend 的占位恢复与 DP 选图](vllm_ascend/core/README.md)，再运行 [示例](examples/mtp_tail.py) `python -m examples.mtp_tail`。案例单独标注[上游 PR](https://github.com/vllm-project/vllm-ascend/pull/26599) 与实验版本。

## 先读这四个地方

TP／PCP 通信专题：[从 QKV 到 O 投影：分片、维度与通信量](docs/tp-pcp-qkv.md)。含 7 张重绘彩色图，统一以 D 表示 hidden size；运行 `python -m examples.tp_pcp_communication` 核对 TP 部分和、交错 token、QKV 与位置恢复。

KV 布局专题：[页管理、Head/Token 轴序与 K/V 交织](vllm/v1/core/KV_LAYOUT.md)。运行 `python -m examples.kv_page_layout` 查看非连续物理页及 HiSparse Host 行重排；此补充不改变原固定快照。

1. [examples/read_flow.py](examples/read_flow.py)：创建配置、模型执行器、请求，跑完循环。
2. [vllm/v1/engine/core.py](vllm/v1/engine/core.py)：`schedule → execute_model → sample/pool → update_from_output`。
3. [vllm/models/qwen4_exp/amd/model.py](vllm/models/qwen4_exp/amd/model.py)：`PLE → HC → GDN/QSA → HC → MoE → final mixer`。
4. [vllm_ascend/attention/README.md](vllm_ascend/attention/README.md)：区分 MHA/GQA/MQA、MLA、SSM/Mamba/GDN、稀疏/滑窗，以及 Flash/Paged 执行机制。

源码阅读路线和状态变化见 [核心链路](#appendix-core-flow)。截图各课程与新增特性逐项见 [特性覆盖表](#appendix-features)。全部源码依据见 [固定提交对照表](#appendix-sources)。

公开 API 入口见 [examples/offline_api.py](examples/offline_api.py)：`from vllm import LLM, SamplingParams`，从 `generate/encode` 进入同一个 EngineCore。官方文档导航和本仓代码的对应见 [官方文档对照](#official-docs)。

看不到某个特性时，先读 [vLLM 特性导航](vllm/README.md)：上游按职责分层，特性会横跨多个目录；本仓也合并了一部分公共层，不能把教学文件省略理解为上游不支持。专题入口包括 [Attention 结构与递归状态](vllm_ascend/attention/README.md)、[MRV2、档位、padding、CacheSpec/Group](vllm/v1/worker/gpu/README.md) 和 [CUDA/Ascend 图路径对照](vllm_ascend/compilation/README.md)。

## 模型名称为何叫 Qwen4Exp

用户所说的 Qwen3.8Next，在官方 `Qwen/Qwen3.8-Flash-Next` 的配置里，`architectures` 是 `Qwen4ExpForConditionalGeneration`、`model_type` 是 `qwen4_exp`。上游实现位于 **`vllm/models/qwen4_exp/`**，不在旧的 `vllm/model_executor/models/qwen3_next.py`。Ascend 包装复用上游 `amd/model.py` 的控制流，替换设备算子。这也是本仓保留 `amd` 路径的原因。

参考：[官方模型配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json)、[模型家族说明](https://github.com/QwenLM/Qwen3.8)。这里把 48 层缩成四层，把 hidden/expert 数缩小；保留 GDN、QSA、PLE、HC、MoE、视觉和 MTP 的分支关系。参数规模不用于模拟性能。

## 一张图定位调用

```mermaid
flowchart TD
    API[OpenAI 输入 / token / 多模态身份] --> EC[EngineCore]
    EC --> S[Scheduler: token budget / chunk / draft]
    S <--> KV[KVCacheManager: 页池 / prefix / hybrid states]
    S --> EX[Executor → NPUWorker → NPUModelRunner]
    EX --> META[MRV2 状态 / slots / block tables / PCP / DP padding]
    META --> GRAPH[ACL graph dispatch / eager]
    GRAPH --> M[Qwen4Exp: PLE → HC → GDN 或 QSA → MoE]
    M --> OUT{输出任务}
    OUT --> SAMPLE[LM head → grammar / sampling / rejection]
    OUT --> POOL[LAST / MEAN / CLS pooling]
    SAMPLE --> COMMIT[提交 accepted 状态 / 释放页 / 流式输出]
    POOL --> COMMIT
    COMMIT --> S
    SAMPLE --> MTP[MTP 草稿 → 下轮 target 验证]
    MTP --> S
    M --> HOT[QSA TopK → HiSparse 热页 → GBSA]
    E[Encoder E] -->|EC features| P[Prefill P]
    P -->|Hybrid KV connector| D[Decode D]
```

## 运行阅读轨迹

Python 3.11+，从仓库根目录执行，不需要安装 vLLM 或 torch：

```bash
python -m examples.read_flow basic
python -m examples.read_flow prefix
python -m examples.read_flow spec
python -m examples.read_flow hisparse
python -m examples.read_flow parallel
python -m examples.read_flow pcp
python -m examples.read_flow dcp
python -m examples.read_flow pool
python -m examples.read_flow async
python -m examples.read_flow adapters
python -m examples.read_flow epd
python -m examples.read_flow eplb
python -m examples.read_flow offload
python -m examples.read_flow pool-mean
python -m examples.read_flow lifecycle
python -m examples.offline_api
python -m examples.mrv2_layout
python -m examples.framework_features attention-variants
python -m examples.framework_features flash
```

每行 `%id = operation(%dependency...)` 表示一个语义节点。轨迹较长，可按 `QSA`、`MTP`、`ACL`、`HCCL`、`Pool` 搜索；先看入口源代码再按需展开轨迹。

## 目录和上游的对应

```text
vllm/
  config.py                         精简配置与组合约束
  entrypoints/openai/api_server.py   输入与流式输出边界
  platforms/                        插件发现入口
  v1/engine/core.py                 控制循环、异步队列
  v1/core/sched/                     token 调度与抢占
  v1/core/{block_pool,kv_cache_manager}.py
  v1/executor/                      多 rank/PP 执行边界
  v1/worker/gpu/                    MRV2 通用骨干，Ascend 继承它
  v1/{sample,spec_decode}/           target 验证与 MTP
  distributed/parallel_state.py     TP/PP/DP/PCP/DCP/EP/SP
  models/qwen4_exp/{amd,common}/     唯一模型和组件
  model_executor/layers/            通用 Attention、GDN、pooler
  multimodal/                       视觉编码与占位 embedding 合并
vllm_ascend/
  platform.py                       配置、OOT 替换入口
  worker/{worker.py,v2/}             NPU 生命周期、MRV2、PCP
  attention/                        头共享、MLA、递归状态、可见性模式与 Flash 后端
  models/qwen4_exp/                  QSA Union/GBSA 调度边界
  ops/{fused_moe,triton}/            MoE 和示意 Triton RMSNorm
  quantization/                     method 选择、打包、scale
  compilation/                      ACL capture/replay
  hisparse/                         Host/热页解析
  distributed/{eplb,kv_transfer,ec_transfer}/
```

为减少跨文件跳转，多个上游小类合并进一个文件；设备无关教学模型直接持有 Ascend 教学算子，真实工程的注册器则在启动阶段完成绑定。所有这些压缩见 [差异与适用范围](#appendix-simplifications)。

## 阅读材料

- [核心链路：一个请求的生命周期](#appendix-core-flow)
- [特性覆盖、入口与调用关系](#appendix-features)
- [Attention 结构、递归状态与执行后端](vllm_ascend/attention/README.md)
- [缓存、HiSparse、PD 与 EPD](#appendix-cache)
- [并行、MoE 与 EPLB](#appendix-parallel)
- [异步调度与投机状态](#appendix-async)
- [NPU、算子和模型结构](#appendix-hardware)
- [源码提交与符号对照](#appendix-sources)
- [压缩方式、组合边界和验证记录](#appendix-simplifications)

范围以覆盖表中逐项列出的机制为准。两个生产仓库还有大量其他模型专属功能、后端变体和运维选项；本仓不会把一个教学模型描述成支持所有模型、所有配置组合的生产实现。

许可证：Apache-2.0；归属与参考见 [NOTICE](NOTICE)。


<a id="appendix-core-flow"></a>

## 顺着一个请求读代码


### 1. 启动先决定“谁执行”

`VllmConfig → resolve_current_platform → NPUPlatform → MultiprocExecutor → NPUWorker → NPUModelRunner`。

平台插件先校验配置并绑定 OOT 算子、模型与 connector。Worker 绑定 NPU 和通信组，加载本 rank 的参数，再 profile 可用内存、规划 hybrid cache、编译和 capture。教学代码把 profile 与设备初始化记录成节点；真实实现需要设备返回内存数据。缓存页数绝不等于总显存直接除普通 KV 每 token 大小，因为 QSA indexer、GDN、PLE、图池、通信缓冲也要占内存。

### 2. 输入变成请求状态

API 在 `Request` 放入 prompt IDs、生成上限、adapter 与多模态身份。真实入口还包括 tokenizer、chat template、参数校验、OpenAI 协议与输入进程，这里用已有 token IDs 缩短路径。请求进入 waiting，不直接调用模型。

多模态先跑视觉编码器，placeholder 与 feature 行数要匹配，MRoPE 带空间/时间位置。EPD 时 feature 来自 E 的 EC connector；未就绪的请求继续等待。

### 3. Scheduler 追赶 token 数

统一需求：`len(prompt + output + draft) - computed - reserved`。prefill 是差距较大，decode 通常差一个位置，投机时差 `1+草稿数`。Scheduler 给 running 优先分预算，再 admission waiting。

先查完整前缀块和对应 hybrid 状态；只算剩余位置。长 prompt 分 chunk，每个中间 chunk 受 block 对齐约束。分配物理页失败则抢占低优先级、没有在途引用的请求，释放页、重置 computed，稍后重算。分配成功才增加 reserved，预算只扣真实 token，padding 由 runner 负责。

调度输出 `Work` 是不可变快照：request/epoch、起始位置、token IDs、prefill 标记、页表与 draft。调度进程的逻辑页描述经 worker 转成设备 block table 和 slot mapping。

### 4. Runner 把“算哪些位置”变成“如何执行”

MRV2 更新持久 request state，清理完成/抢占的条目，构造 packed batch、query_start_loc、seq_lens、slot mappings。选择图 descriptor，必要时同步 DP 的图模式和容量，再 PCP 切分、准备各注意力组的 metadata。

教学版每个 Work 单独生成子图；真实 MRV2 把它们打包一起执行。两者都需要区分真实 token 数、padding 后容量、request 槽位和物理 KV 页号。

PP 第一段做 embedding，后段接收 HC 中间状态；只算本 stage 的层。最后一段产生采样单路 hidden 和 MTP 多路 hidden，采样结果及 accepted 数广播给前面各段。

### 5. 模型内部

四层中三层走 GDN，一层走 indexed QSA。第二层先运行 PLE。每层顺序是：

`可选 PLE → HC mix → GDN/QSA → HC combine → HC mix → MoE → HC combine`。

这里的 GDN 是带 conv history 和矩阵状态的递归线性注意力，QSA 是 indexer 选 Top-K 后读取原始 K/V 的稀疏注意力。通用 MHA/GQA/MQA、MLA、Mamba 和滑窗等机制放在 [独立 Attention 教学目录](vllm_ascend/attention/README.md)，用于比较模型语义与缓存形态，不会替换 Qwen3.8 的真实 GDN/QSA 分支。

SP 下 HC 保留本地 token，attention/MLP 边界根据权重切分需求 gather，输出 reduce_scatter 回本地；不能同时再做一次完整 TP all_reduce。模型层无需知道请求来自 HTTP 还是离线 API，它只消费张量和 forward metadata。

### 6. 输出与下一轮

生成分支：hidden → LM head → grammar/logits processors → sampler 或 rejection sampler。中间 prompt chunk 不采样。接受的草稿和 correction/bonus 才进入 output；刚采出的 token 尚未计算其 KV，要留到下一轮输入。

池化分支：hidden → LAST/MEAN/CLS → 可选 head/normalize → 直接结束，没有 LM head 和下一轮 decode。这里给原模型附加教学 pooler，用于解释框架，并未宣称原 checkpoint 是 embedding 模型。

结果回到 Scheduler 后，reserved 清零，computed 只前进到已验证位置，发布完整块的 prefix hash 和状态快照。达到 EOS/长度/取消条件就释放请求引用，零引用的缓存页可暂存待复用。页回收时 HiSparse 和异步传输也必须完成失效/释放协议。

### 数字例子

block=4、prompt=8、chunk=4、max_new=4：

| 轮次 | 输入位置 | 提交后 computed | 新输出 | 说明 |
|---|---|---:|---|---|
| 1 | prompt 0..3 | 4 | 无 | chunk 尚未覆盖完整 prompt |
| 2 | prompt 4..7 | 8 | y0 | KV 包含 prompt，不含 y0 |
| 3 | y0 的位置 8 | 9 | y1 | continuous batching 可混入别人的 prefill |
| 4 | y1 的位置 9 | 10 | y2 | 图回放使用固定 buffer、更新实际长度 |
| 5 | y2 的位置 10 | 11 | y3 | 达上限；y3 的 KV 无需再计算 |

如果下一请求的前四个 token 相同并且所有 hybrid 状态可命中，它可以从 computed=4 开始。若 prompt 全命中，也至少留出一个位置重算 logits，完整块对齐可能使重算多于一个 token。


<a id="appendix-features"></a>

## 框架级能力最小子集

按框架能力列目录；模型内部 QSA/GDN/HC、Union GBSA、单个 kernel 不再作为同级特性。它们仍保留在唯一模型骨干与注释中，用来说明这些能力如何落到模型。

表中的代码都保留入口和调用位置；设备/网络以符号节点表达。KVPP、通用 Flash Attention 以及受模型约束的细粒度子模块用独立机制示例，不能解释成 Qwen3.8 支持所有组合。异步 demo 每请求最多一批在途，完整同请求流水另有骨干说明。

| 框架级能力 | 主要代码入口 | 保留的过程 |
|---|---|---|
| TP / DP / EP | [vllm/distributed/parallel_state.py](vllm/distributed/parallel_state.py) | 通道/请求/专家划分；通信组与 MoE dispatch/combine |
| PP | [vllm/v1/executor/multiproc_executor.py](vllm/v1/executor/multiproc_executor.py) | 按层分 stage→传中间状态→末段采样→广播接受长度 |
| SP | [vllm/distributed/parallel_state.py](vllm/distributed/parallel_state.py) | token 轴 shard→边界 gather→reduce_scatter，避免重复 TP 规约 |
| PCP | [vllm_ascend/worker/v2/pcp_manager.py](vllm_ascend/worker/v2/pcp_manager.py) | prefill 上下文分配、局部 metadata 与全局顺序恢复 |
| DCP | [vllm/distributed/parallel_state.py](vllm/distributed/parallel_state.py) | TP 内 context shard、稳定合并局部 softmax 统计 |
| Fine-grained TP | [vllm_ascend/distributed/finegrained_tp.py](vllm_ascend/distributed/finegrained_tp.py) | 子模块独立 DP-axis TP 组；embedding/LMhead 接模型，其他模块有独立约束示例 |
| EPLB | [vllm_ascend/distributed/eplb/eplb_state.py](vllm_ascend/distributed/eplb/eplb_state.py) | 负载统计→物理放置/副本→权重与 scale 迁移→边界发布 |
| KV Cache 管理 | [vllm/v1/core/kv_cache_manager.py](vllm/v1/core/kv_cache_manager.py) | 页分配/refcount、hybrid 状态共同边界、抢占与回收 |
| Prefix Cache | [vllm/v1/core/kv_cache_manager.py](vllm/v1/core/kv_cache_manager.py) | 完整前缀身份→本地/外部命中→已验证快照恢复→跳过重算 |
| Chunked Prefill | [vllm/v1/core/sched/scheduler.py](vllm/v1/core/sched/scheduler.py) | token 预算切 chunk，与 decode 混合调度，保留跨块状态 |
| 异步调度 | [vllm/v1/core/sched/async_scheduler.py](vllm/v1/core/sched/async_scheduler.py) | future 队列、reserved/placeholders、按序提交、epoch；demo 每请求一批在途 |
| 投机推理：MTP / DSpark / DFlash / 变长验证 | [vllm/v1/spec_decode/strategies.py](vllm/v1/spec_decode/strategies.py) | 策略→草稿→target 验证→接受/回滚；adaptive 在请求间分配实际验证长度 |
| 池化 | [vllm/model_executor/layers/pooler/seqwise/methods.py](vllm/model_executor/layers/pooler/seqwise/methods.py) | hidden→pool/head/normalize，跳过自回归 LM head；本模型教学适配 |
| 量化（权重 / activation / KV） | [vllm_ascend/quantization/modelslim_config.py](vllm_ascend/quantization/modelslim_config.py) | method 选择、weight packing/scales、量化计算与 cache dtype 分开 |
| 多模态 | [vllm/multimodal/processing.py](vllm/multimodal/processing.py) | encoder→features/cache→placeholder embedding→位置→decoder |
| HiSparse | [vllm_ascend/hisparse/backend.py](vllm_ascend/hisparse/backend.py) | resident/Host/hot→选行 miss→DMA→物理映射→attention |
| PD 分离 | [vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py](vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py) | P 源 pin→ticket→D 本地页→完整状态传输→ready→ACK |
| EPD 分离 | [vllm_ascend/distributed/ec_transfer/ec_connector/mooncake/connector.py](vllm_ascend/distributed/ec_transfer/ec_connector/mooncake/connector.py) | E features 的 EC 传输与 P→D 的 KV 传输衔接 |
| Mooncake | [vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_transfer.py](vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_transfer.py) | TransferEngine 地址传输；另有 Mooncake Store 对象 key 缓存分支 |
| AscendStore / 外部 KV Pool | [vllm_ascend/distributed/kv_transfer/kv_pool/store.py](vllm_ascend/distributed/kv_transfer/kv_pool/store.py) | 外部块 key→分配目的页→异步加载→完成后增加 computed，跨 engine 复用 |
| Layerwise KV Cache Offload | [vllm_ascend/worker/layerwise_offload.py](vllm_ascend/worker/layerwise_offload.py) | 逐层 KV ready→store/send→完成后允许兼容 buffer 复用 |
| Sparse KV Cache Offload | [vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py](vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py) | Host 全量主 KV→TopK/LRU→当前 KV 注入→D2H/H2D→重映射 |
| KV Cache CPU Offload | [vllm_ascend/distributed/kv_transfer/kv_pool/store.py](vllm_ascend/distributed/kv_transfer/kv_pool/store.py) | pinned Host LRU 与 D2H/H2D，独立于 PLE 权重 offload |
| PLE Offload | [vllm_ascend/models/qwen4_exp/ple_embedding.py](vllm_ascend/models/qwen4_exp/ple_embedding.py) | 大权重表放 Host，仅取选中行；请求 ngram/conv 状态仍独立 |
| 共享 Qwen PLE 表 | [vllm_ascend/models/qwen4_exp/ple_embedding.py](vllm_ascend/models/qwen4_exp/ple_embedding.py) | 不可变 BF16 owner→attach identity/generation→选行 fetch→last-use/lease |
| KVPP | [vllm_ascend/distributed/kvpp.py](vllm_ascend/distributed/kvpp.py) | KV 层存储 owner 与计算并行分开；非混合 MLA/SFA 独立示例，禁止接 Qwen4Exp |
| Encoder Cache Offload | [vllm_ascend/distributed/ec_transfer/ec_connector/cpu/connector.py](vllm_ascend/distributed/ec_transfer/ec_connector/cpu/connector.py) | encoder features→CPU mmap/LRU→H2D 恢复，buffer 由完成事件保护 |
| 特殊 Attention / 递归状态 | [vllm_ascend/attention/README.md](vllm_ascend/attention/README.md) | MHA/GQA/MQA 头共享、MLA latent cache、SSM/Mamba/GDN 状态、滑窗/稀疏/Cross/sink；区分模型语义与执行后端 |
| Flash Attention | [vllm_ascend/attention/flash_attention.py](vllm_ascend/attention/flash_attention.py) | 分 tile 在线 softmax 与 FA3 后端入口；独立于当前模型的稀疏层实现 |
| RFork | [vllm_ascend/model_loader/rfork/rfork_loader.py](vllm_ascend/model_loader/rfork/rfork_loader.py) | 兼容 seed/lease→注册/传输→完成；清理后 fallback；shared_target 复用 |
| 批次不变性 | [vllm_ascend/batch_invariant.py](vllm_ascend/batch_invariant.py) | 算子/tiling/规约/通信分派与每请求 RNG；符号轨迹不构成数值保证 |
| 图模式 / 编译 | [vLLM graph manager](vllm/v1/worker/gpu/cudagraph_utils.py)、[Ascend adapter](vllm_ascend/compilation/acl_graph.py) | 多维 descriptor、request/token 档位、DP 对齐、CUDA/ACL 编译捕获与参数更新 |
| LoRA / 结构化输出 | [vllm_ascend/quantization/modelslim_config.py](vllm_ascend/quantization/modelslim_config.py) | 低秩增量、请求身份；grammar mask 与 accepted token 更新 |
| Weight Offload / DBO / Sleep | [vllm_ascend/worker/lifecycle.py](vllm_ascend/worker/lifecycle.py) | prefetch/event、微批通信计算重叠边界、drain 与恢复 |

### 模块旁的细节与官方链接

- [投机策略与变长验证](vllm/v1/spec_decode/README.md)
- [缓存、Mooncake、AscendStore、卸载与 KVPP](vllm_ascend/distributed/kv_transfer/README.md)
- [并行与 Fine-grained TP](vllm_ascend/distributed/README.md)
- [PLE Offload 与共享表](vllm_ascend/models/qwen4_exp/README.md)
- [RFork](vllm_ascend/model_loader/rfork/README.md)
- [Attention 结构、递归状态、Flash Attention 与批次不变性](vllm_ascend/attention/README.md)

新机制入口为 `python -m examples.framework_features <name>`。可选：`mtp`、`dspark`、`dflash`、`adaptive`、`ngram`、`suffix`、`cpu-kv`、`ascendstore`、`mooncake`、`layerwise`、`encoder-offload`、`ple-offload`、`shared-ple`、`fine-tp`、`fine-tp-components`、`batch-invariance`、`rfork`、`rfork-fallback`、`rfork-shared`、`flash`、`kvpp`、`attention-variants`。所有设备操作依然是教学符号节点，没有增加测试代码。

### 特性之间最容易误解的关系

| 组合 | 必须一致的状态 |
|---|---|
| Prefix + Hybrid | KV 命中长度与 GDN/PLE/indexer 可恢复位置取共同边界 |
| Chunk + PLE/GDN | chunk 边界保留历史；中途不能重置 conv/SSM/ngram |
| Spec + Hybrid | 接受长度约束 KV 发布、SSM、conv、indexer partial group |
| MHA/GQA/MQA + Paged/Flash | 头共享决定物理 KV 头数；Paged 管页，Flash 管计算 IO，二者不改变模型头语义 |
| MLA + CacheSpec | 每 token 保存 latent + RoPE 分量，不能按普通 `K+V × KV heads` 估算页大小 |
| Mamba/GDN + Prefix/Spec | 固定形状递归 state 要在共同边界 checkpoint；投机接受任意前缀时需保留候选状态 |
| Graph + PCP/SP/DP | 逻辑 token、局部 token、物理 bucket 容量不同；mask/slots 不能混用 |
| QSA + HiSparse | 先逻辑 TopK，再 cache resolve，再物理 KV attention；不能跳过 DMA event |
| EP + EPLB + Quant | 迁移权重及 scale，完成后原子发布映射；padding 不计负载 |
| PP + HC + SP | 边界传物化的全 token HC 状态；采样数/accepted 数回传各段 |
| EPD + Prefix | E features 的身份参与缓存；P/D 页号独立，hybrid 状态完整传输 |
| Pool + Chunk | LAST 可等最后 chunk，MEAN/CLS 按实现约束禁用 partial 或维护累计 |
| Async + Abort | 结果可能晚到；epoch 防旧结果，释放页还需 completion drain |

各类硬件专属融合变体、其他模型的 MLA/滑窗/跨层共享/DeepSeek 特定路由等，没有伪装成 Qwen3.8-Flash-Next 的必经流程。若要继续扩展，应在这张表增加独立条目、源码依据和实际调用位置。


<a id="appendix-cache"></a>

## 缓存、HiSparse 与 EPD


### 先分清七种编号

| 名称 | 谁产生 | 用途 |
|---|---|---|
| request ID / epoch | API / scheduler | 生命周期与过期结果过滤 |
| request state slot | MRV2 | 查找该请求 GDN/PLE 的持久状态 |
| logical token position | scheduler | prompt/output 的全局位置 |
| logical KV block | cache manager | token 位置除 block size |
| physical KV block | block pool | HBM 的真实页槽；可回收复用 |
| QSA group / logical TopK | indexer | 压缩组或尾 token 的逻辑位置 |
| HiSparse physical hot row | cache resolver | DMA 后当前可读的 NPU 热槽 |

`slot = block_table[position // B] * B + position % B`。PCP 后 request slot 和 token 分布发生变化，逻辑位置仍需正确。一个 rank 的 block ID 不能直接给另一个 rank 或另一个服务使用。

### Hybrid 不只是两张 K/V

普通 Attention 的缓存随上下文长度增长。GDN 的 conv history 与 recurrent matrix 是递推状态，需要知道“这个矩阵对应算到哪个 token”。PLE 还需要 ngram 上文和 short-conv 历史；QSA 的 raw KV、压缩 indexer key 和不完整组也不是同一缓存。

| 层类型 | 每 token 追加 | 每请求/边界状态 | 恢复时最关键的信息 |
|---|---|---|---|
| MHA/GQA/MQA | K/V；数量由独立 KV heads 决定 | 通常无额外递归 state | block table、有效长度、Q→KV 头映射 |
| MLA | 压缩 KV latent + 解耦 RoPE key | 通常无 GDN 式矩阵状态 | MLA 专用页布局与上/下投影关系 |
| Sliding/Indexed Sparse | 窗口 KV 或候选池中的 KV/索引 | indexer、热页映射可能另有状态 | 可见窗口或逻辑 Top-K 到物理页的映射 |
| SSM/Mamba/GDN | 不追加普通 K/V | 固定形状 recurrent/conv state checkpoint | state 对应的 token 边界及 accepted 长度 |

Prefix Cache 只有在这些组能共同恢复时才可跳过计算。教学版给每个已提交完整块记录一个状态存在标记；上游通过 CacheSpec、manager/coordinator、布局和状态拷贝函数实现，不会无条件保存所有中间状态。页大小、窗口、状态拷贝和共享 allocation 均依赖对应 spec。

投机验证一次前向可能写入未来位置。接受前 a 个草稿后，新的 computed 是旧 computed + 1 + a，bonus/correction token 尚未计算。不能只截断 token 列表而让 SSM 保留完整草稿后的状态。教学节点 `Hybrid.commit_or_restore` 显式写出这项责任。

### HiSparse 的闭环

`QSA TopK → 查驻留/热页 → 缺页规划 → Host→NPU DMA → 等事件 → 逻辑/物理重映射 → GBSA`。

新 KV 先写 resident，然后完成 Host 存储与状态更新。Decode 把压缩组索引展开成逻辑 token 行，按需 swap-in 热页。Prefill 走 bounded staging，不能假设整段上下文都装进热缓存。回收页时用 request/generation 失效，防止旧映射指向新请求的数据。

Prefix Cache 负责“已算过没有”，HiSparse 负责“数据现在在哪里”，QSA 负责“本次注意力需要哪些位置”。三者都可能命中/未命中，不能互相替代。

在此 Ascend 快照中 QSA HiSparse 要 BF16 KV，并和独立 sparse KV offload 互斥。独立 sparse KV offload 也有 TopK miss、Host 权威页、LRU、异步 D2H/H2D，但 manager 与状态格式是另一套。不要把两套管理器同时指向同一份页表。

### PD：控制元数据和数据传输分开

1. P 完成 prefill，产生第一个输出 token，固定请求身份与已算长度。
2. P pin 源页，发 transfer ticket，描述每个 hybrid group 的数据与布局。
3. D admission 时分配自己的页；通过请求逻辑位置把源页映射到目的页。
4. worker 数据面异步传输；scheduler 此时保持 waiting-for-remote-KV。
5. 所有必需组完成后标记 ready，D 从第一个输出 token 开始 decode。
6. ACK 后 P 才释放传输引用。前缀缓存的零引用语义和传输引用要共同正确。

教学 EPD 示例确实先 P 调度，再建立 D 请求并接续 decode；中间的网络与状态数值是符号传输。页池 pin/free 是真实 Python 引用计数更新。

### EPD：把视觉 Encoder 也拆出来

`媒体 → E 视觉编码 → EC cache/transfer → P 合并 embedding 并 prefill → KV transfer → D decode`。

EC key 是媒体/处理配置的身份，传的是 encoder features；KV transfer key 是文本请求与 cache group 的身份，传的是注意力/递推状态。EPD 的 E 不是 Expert Parallel。E 可以复用 encoder cache，而 P 的 prefix key 也必须带媒体身份，否则同文本不同图片会错误复用。

工程上还需路由、超时、重试、带宽/容量控制和故障恢复；本仓保留握手/就绪/回收的核心协议，未实现代理服务与网络可靠性机制。


<a id="appendix-parallel"></a>

## 并行、MoE 与 EPLB


### 各种并行切什么

| 并行 | 切分维度 | 模型中的通信边界 |
|---|---|---|
| TP | 权重输入/输出通道、attention heads、词表 | column 本地输出，row 部分和 all_reduce；SP 可改为 reduce_scatter |
| PP | 层范围 | stage 间传 intermediate；最后 stage 采样并广播结果 |
| DP | 请求/模型副本 | 一般请求独立；共享 EP 时需同步 collective 与 padding |
| EP | 专家权重 | TopK 后 dispatch，专家 MLP 后 combine |
| SP | token 轴上的激活 | HC/Norm 本地化，所需边界 all_gather / reduce_scatter |
| PCP | prefill 上下文计算与缓存分布 | 长 prompt 切分、负载平衡、attention KV 可见性、还原输出位置 |
| DCP | decode 上下文缓存 | 在 TP 内组分片，合并各片 attention softmax 统计 |

rank 布局示意 `DP × PP × PCP × TP`。DCP 复用 TP rank，不再乘 world size。EP 对同一 PP 层的 DP/PCP/TP 维展平。各模型可能覆盖具体的子组划分，不能把这个示意当所有硬件拓扑的 group constructor。

TP=2、PP=2、DP=1、PCP=1 时：TP 组 `[0,1]`、`[2,3]`；PP 组 `[0,2]`、`[1,3]`。`ParallelState.ranks` 显式保留这个映射。

### TP 与 SP 的规约位置

column-parallel 产生本地 heads/通道；row-parallel 产生部分和。普通 TP 在 row 后 all_reduce。HC-SP 路径让 row 先不规约，随后 reduce_scatter，把部分和规约并切回本地 token。两者都做会重复规约，少做则模型结果缺少其他 rank 的贡献。

PP 传输前把上层延迟 HC combine 物化；Ascend 的 HC-SP 包装还 gather 成全 token，下一段再 shard。模型还需要原始 token/ngram metadata，不能只传 hidden 就认为 PLE 一定有输入。

### DCP softmax 为什么不是平均

每片保存 max `m_r`、指数和 `l_r`、未归一化输出 `o_r`。全局 `m=max(m_r)`，令 `f_r=exp(m_r-m)`，最终 `O=sum(f_r*o_r)/sum(f_r*l_r)`。若实现返回的是归一化局部 O，分子还需乘局部 l。教学 `merge_dcp_attention` 以未归一化输出为契约。

### MoE 的完整数据流

router 为每个 token 给出逻辑专家概率；TopK 得到 ID 与权重。每个 token 复制 K 份，按物理目的 rank/专家重排。dispatch 搬到持有对应权重的 rank，grouped GEMM1 → SwiGLU → grouped GEMM2，然后 combine 回原 token 顺序并按 TopK 权重求和。共享专家单独计算并门控加回。

MC2 是可融合通信/计算的后端实现选择，不应在教学中被当成另一种 router 算法。量化 method 决定 GMM 对 activation/weight/scale 的要求，dispatch 也必须携带所需 scale。

### EPLB 不改模型的逻辑专家

有效 token 负载统计 → 窗口汇总 → 规划物理放置与冗余副本 → 迁移权重和量化 scale → 通信完成 → 所有 rank 在 step 边界发布新映射。逻辑专家编号不变；一个 token 选择一个副本计算，不能对所有副本重复求和。

`EPLBState.rebalance` 用贪心容量装箱演示规划；它不是上游 Stair 的完整风险/代价模型。冗余专家数要满足容量可整除，真实放置还约束同 rank 重复、迁移来源、拓扑和设备内存。

### 组合限制

Ascend Qwen4Exp 包装显式要求 PCP>1 时 DCP=1，GDN key/value heads 要整除 TP×PCP。图模式对 query 形状、pooling 和多流 scratch 还有条件。示意 DCP 提供合并算法，并不声称这个 checkpoint 的任意 DCP/PCP/HiSparse/量化组合在设备上可用。


<a id="appendix-async"></a>

## 异步调度和投机状态


### 两种重叠

Engine 的 future 队列可让 CPU 准备下一批时，上一批仍在设备运行。Worker 的多 stream/DBO 可让一份 microbatch 通信和另一份计算重叠。二者是不同层次；Python 线程并不等于 NPU kernel 并发。

教学 `step_with_batch_queue` 有长度 2 的队列、按序 commit、每请求 reserved 与 epoch。为压低代码量，Python 演示限制每请求最多一批在途；多个请求可以交错。生产 AsyncScheduler 还允许同一请求在 CPU 收到上一轮结果前继续派发：

```python
## 源码算法的阅读骨干，非本仓 runnable Scheduler 的实现：
on_schedule(request, spec_count):
    request.num_output_placeholders += 1 + spec_count
    request.spec_token_ids = [-1] * spec_count
    # scheduler 只需要未来 token 数；真实 ID 保存在 worker GPU state

worker_prepare_next_inputs():
    # 从上一轮设备输出直接填输入，不等 D2H 再走 CPU→H2D
    use_device_sampled_ids_and_accepted_lengths()

on_result(request, accepted_output):
    request.num_output_placeholders -= len(accepted_output)
    publish_prefix_only_through_verified_position()
```

PP 还按 stage 数 stagger 下一轮 decode 的可调度 step。Structured output 需要上一轮接受 token 才能更新 grammar bitmask；Async Spec 必须把 accepted/rejected 长度同步给下一轮 metadata。生产实现因此不能简单地把同步 engine 放进线程池就结束。

### 同一请求的时间顺序

```mermaid
sequenceDiagram
    participant S as CPU Scheduler
    participant W as Worker device state
    participant C as Cache / states
    S->>W: step n: 已有 token + draft
    S->>S: 记录未来 output placeholders
    W->>W: target forward + rejection + bonus
    W->>C: 提交 accepted KV / 恢复 GDN,PLE,indexer
    W->>W: 设备结果准备 step n+1 输入
    W-->>S: 异步 D2H 返回 accepted token 与长度
    S->>S: placeholders 对账 / EOS / grammar FSM
```

### 取消、抢占与回收

取消有两个不同问题：epoch 解决“旧结果不能写回新请求状态”；completion event 解决“旧 kernel 不能再访问被复用的页”。仅检查 epoch 仍不能防设备读写冲突。教学 engine 先 drain 在途队列再 free，以最少代码表达安全顺序。

投机时 KV 和状态可提前预留，但只能发布已验证的完整前缀块；被拒绝的状态必须失效或回滚。EOS 若出现在接受序列中，还应裁剪 EOS 后 token 并按对应位置对账。本仓固定数值例子没有产生 EOS 的随机模型数据，生产细节见上游 scheduler/rejection sampler。


<a id="appendix-hardware"></a>

## NPU、算子与模型骨干


### NPU 是模型调用链的哪一层

Python scheduler 在 CPU 做请求与页管理。Runner 在 CPU 准备设备输入与 launch。torch_npu/自定义算子/Triton 发起 NPU 工作；HCCL 提供跨设备集合通信。ACL Graph 减少重复 launch/control 开销，不减少模型需要执行的数学运算。

HBM 存权重、KV 与大张量，MTE 搬运数据到本地存储；Vector 做 norm/activation 等，Cube 做矩阵乘，Scalar 负责地址/控制。具体设备的本地存储层次和容量不同，不能给所有 Ascend 硬件套一个常数。

`ops/triton/rms_norm.py` 保留一份真正的 Triton 写法：grid 分 token、tile 覆盖 hidden、mask 避免 padding 越界、FP32 做平方和、归一化后写回。这个 kernel 独立阅读，未编译/运行验证；真实大 hidden 需要按照 UB 容量、核数和搬运流水调整 tile。`SymbolicBackend` 不偷偷导入或执行它。

### 从 Transformer 到本模型

传统 decoder 用 Attention + MLP 与残差。MoE 以稀疏专家替换部分/全部 MLP；混合模型再让多数层走 GDN、少数层走 indexed Attention；本模型增加 HC 多路残差和 PLE ngram 表，MTP 加速生成，视觉分支提供条件 embedding。

GDN 每请求保存 conv history 和递推矩阵，长 prompt 走 chunk 算法，短 decode 走 recurrent update。QSA 通过 indexer 对压缩组评分选 TopK，最后仍用原始 K/V 做稀疏 attention。PLE 使用 token 历史查大表并做短卷积；这个 Host 表和 HiSparse Host KV 是不同对象。

### Attention 的模型语义、缓存和 kernel 是三层

MHA/GQA/MQA 改变 Q 头如何共享 K/V 头；MLA 改变每 token 缓存为低秩 latent；滑窗、sink、indexed sparse 改变 query 的可见集合；SSM/Mamba 与 GDN 则分别用状态空间或 delta-rule 递归 state 传播历史。这些属于模型语义或状态表示。

PagedAttention 负责 block table 与非连续物理页寻址，FlashAttention 负责 tile/online-softmax 和中间 IO；它们属于执行层。Ascend 后端还要根据 dtype、head layout、prefill/decode、图模式和并行拓扑选择具体 kernel。不能因为用了 FA3 就推断模型变成 GQA，也不能因为用了 PagedAttention 就按普通 KV 公式估算 MLA/GDN 缓存。

教学落点分别是 [头共享与 MLA](vllm_ascend/attention/head_sharing.py)、[SSM/Mamba/GDN 状态](vllm_ascend/attention/recurrent_state.py)、[滑窗/稀疏/Cross/sink](vllm_ascend/attention/patterns.py) 和 [Flash 后端](vllm_ascend/attention/flash_attention.py)。它们使用符号节点展示调用和状态边界，没有实现真实 NPU 数值 kernel。

HC 将多个残差流 mix 成一个 block 输入，再将输出按动态门控注入多个流。上游把 combine 延迟到下一次 mix 以融合；教学版每层显式 combine，让读者能直接看见依赖。PLE、deepstack 外部注入和 PP 边界都要求先物化待合并状态。

### 量化没有改变调用链归属

Linear 的构造先选择 quant method，loader 加载量化权重及 scale，后处理转换成 backend 所需布局。Forward 时 W8A8 动态量化按 token 计算 activation scale，矩阵乘 int32 累加后反量化。W4A16/W8A16 保持 activation 高精度，由 weight-only 后端处理权重。

MoE 的 group GEMM、LoRA 增量、EPLB 权重迁移都必须携带正确 scales/shards。KV quant 是另一组配置和 cache spec；GDN recurrent matrix 常需更高精度，不应因为线性层 W8A8 就一并转成 int8。

### 图模式

NONE 用 eager；PIECEWISE 将可捕获子图与动态图边界分开；FULL 捕获整个可支持的执行路径；FULL_DECODE_ONLY 只在 decode 使用 FULL；FULL_AND_PIECEWISE 在 uniform decode 使用 FULL、mixed 使用 PIECEWISE，并按 backend 能力收窄。静态 input 地址不变，但 token IDs、seq_lens、block tables、QSA indices 等内容每步变化。输入复制与参数更新在 replay 前发生。

逻辑 token 数不能被 bucket 容量替代。padding token 不能写真实 KV、参与 router load 或产生用户输出。图池和 workspace 要保持生命周期，weight offload、DMA 与多 stream 还需要在 capture/replay 前后正确同步。


<a id="appendix-sources"></a>

## 固定源码对照与阅读范围


核对日期：2026-12-10。本文链接固定提交，避免 main 后续变更造成讲解漂移。

- vLLM：`650396c3f6a5680ebe20f9eee1a154050ea76f19`，提交时间 2026-12-09 09:29:04 +08:00。
- vLLM-Ascend：`cccd7e7fc6b33d043213679be8b239e3f7a0d047`，提交时间 2026-12-09 23:08:14 +08:00。
- 初期还对照过 vLLM `bcf2be96120005e9aea171927f85055a6a5c0cf6` 的旧目录；最终 Qwen3.8 与主链按上述新快照组织。旧路径的合并/移动见教学目录。

读取方式为 Git 对象中的干净源码；没有将本地工作区未提交改动或内部实验代码复制到此仓。两个快照用于流程教学，未验证它们组成生产可部署版本对。

### 主链与特性入口

这里列出本次实际定位和核对的入口、核心函数与有关分支；不是对两个仓库全部文件逐行阅读完毕的声明。行号优先定位定义，少数入口定位引用。

| 机制 | 上游文件与固定行号 | 关键符号 |
|---|---|---|
| 请求入口 | [vllm/entrypoints/openai/api_server.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/entrypoints/openai/api_server.py#L8) | `build_async_engine_client` |
| 核心循环 | [vllm/v1/engine/core.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/engine/core.py#L717) | `step` |
| 统一预算调度 | [vllm/v1/core/sched/scheduler.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/core/sched/scheduler.py#L744) | `schedule` |
| 异步 placeholders | [vllm/v1/core/sched/async_scheduler.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/core/sched/async_scheduler.py#L18) | `_update_after_schedule` |
| 页与前缀 | [vllm/v1/core/kv_cache_manager.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/core/kv_cache_manager.py#L315) | `get_computed_blocks` |
| 页池 | [vllm/v1/core/block_pool.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/core/block_pool.py#L107) | `BlockPool` |
| Hybrid CacheSpec | [vllm/v1/kv_cache_interface.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/kv_cache_interface.py#L678) | `MambaSpec` |
| GQA/MQA 头映射 | [vllm/v1/attention/backends/triton_attn.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/attention/backends/triton_attn.py) | `num_queries_per_kv` |
| MLA | [vllm/model_executor/layers/attention/mla_attention.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/model_executor/layers/attention/mla_attention.py) | `MLAAttention` |
| Mamba/Mamba2 | [vllm/model_executor/layers/mamba/](https://github.com/vllm-project/vllm/tree/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/model_executor/layers/mamba) | scan/SSD 与 recurrent state |
| GDN Ascend 后端 | [vllm_ascend/attention/gdn.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/attention/gdn.py) | prefill/decode GDN dispatch |
| MRV2 | [vllm/v1/worker/gpu/model_runner.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/worker/gpu/model_runner.py#L1867) | `execute_model` |
| 并行组 | [vllm/distributed/parallel_state.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/distributed/parallel_state.py#L2127) | `initialize_model_parallel` |
| Qwen3Next 基础对照 | [vllm/model_executor/models/qwen3_next.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/model_executor/models/qwen3_next.py#L849) | `Qwen3NextForCausalLM` |
| Qwen3.8 模型主干 | [vllm/models/qwen4_exp/amd/model.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/models/qwen4_exp/amd/model.py#L183) | `Qwen4ExpDecoderLayer` |
| HC | [vllm/models/qwen4_exp/common/hyperconnection.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/models/qwen4_exp/common/hyperconnection.py#L150) | `GatedResidual` |
| PLE | [vllm/models/qwen4_exp/amd/ple_layer.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/models/qwen4_exp/amd/ple_layer.py#L419) | `Qwen4ExpPLELayer` |
| QSA | [vllm/models/qwen4_exp/amd/qsa.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/models/qwen4_exp/amd/qsa.py#L518) | `Qwen4ExpQSAAttention` |
| MTP | [vllm/models/qwen4_exp/amd/mtp.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/models/qwen4_exp/amd/mtp.py#L185) | `Qwen4ExpMultiTokenPredictor` |
| 拒绝采样 | [vllm/v1/worker/gpu/spec_decode/rejection_sampler.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L23) | `rejection_sample` |
| 池化 | [vllm/model_executor/layers/pooler/seqwise/methods.py](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/model_executor/layers/pooler/seqwise/methods.py#L61) | `MeanPool` |
| Ascend 插件 | [setup.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/setup.py#L506) | `entry_points` |
| Ascend 平台约束 | [vllm_ascend/platform.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/platform.py#L345) | `get_hisparse_backend_cls` |
| NPUWorker | [vllm_ascend/worker/worker.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/worker/worker.py#L680) | `init_device` |
| NPU MRV2 | [vllm_ascend/worker/v2/model_runner.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/worker/v2/model_runner.py#L873) | `execute_model` |
| PCP | [vllm_ascend/worker/v2/pcp_manager.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/worker/v2/pcp_manager.py#L421) | `partition_batch` |
| EPLB controller | [vllm_ascend/worker/v2/eplb.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/worker/v2/eplb.py#L57) | `AscendEPLBController` |
| EPLB placement | [vllm_ascend/distributed/eplb/placement.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/distributed/eplb/placement.py#L68) | `validate_placement_snapshot` |
| Stair 策略 | [vllm_ascend/distributed/eplb/policy/stair.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/distributed/eplb/policy/stair.py#L107) | `StairEplbPolicy` |
| MoE | [vllm_ascend/ops/fused_moe/fused_moe.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/ops/fused_moe/fused_moe.py#L219) | `forward` |
| MoE MLP | [vllm_ascend/ops/fused_moe/moe_mlp.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/ops/fused_moe/moe_mlp.py#L49) | `apply_moe_mlp` |
| 量化选择 | [vllm_ascend/quantization/configs/modelslim_config.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/quantization/configs/modelslim_config.py#L840) | `get_quant_method` |
| W8A8 method | [vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py#L160) | `process_weights_after_loading` |
| 图捕获 | [vllm_ascend/compilation/acl_graph.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/compilation/acl_graph.py#L67) | `ACLGraphWrapper` |
| Qwen3.8 Ascend 绑定 | [vllm_ascend/models/qwen4_exp/model.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/models/qwen4_exp/model.py#L203) | `AscendQwen4ExpForCausalLM` |
| QSA Ascend | [vllm_ascend/models/qwen4_exp/qsa.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/models/qwen4_exp/qsa.py#L964) | `AscendQwen4ExpQSAAttention` |
| HiSparse QSA | [vllm_ascend/models/qwen4_exp/hisparse.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/models/qwen4_exp/hisparse.py#L202) | `run_qsa_hisparse` |
| Union 调度 | [vllm_ascend/models/qwen4_exp/attention_dispatch.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/models/qwen4_exp/attention_dispatch.py#L59) | `build_qsa_request_plan` |
| Union 算子 | [vllm_ascend/models/qwen4_exp/gbsa_union.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/models/qwen4_exp/gbsa_union.py#L175) | `qsa_union_gbsa_attention` |
| Hybrid PD | [vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py#L138) | `_reconstruct_shared_pages` |
| EC connector | [vllm_ascend/distributed/ec_transfer/ec_connector/mooncake/connector.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/distributed/ec_transfer/ec_connector/mooncake/connector.py#L29) | `AscendECMooncakeConnector` |
| EC 调度 | [vllm_ascend/distributed/ec_transfer/ec_connector/mooncake/scheduler.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/distributed/ec_transfer/ec_connector/mooncake/scheduler.py#L150) | `request_finished` |
| Sparse KV offload | [vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py#L519) | `SparseKVOffloadManager` |

### 模型身份的外部依据

[官方配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json) 在核对时返回 `Qwen4ExpForConditionalGeneration`；包含 GDN/Attention layer types、indexer、HC、PLE/ngram、MTP、vision config。模型权重和配置未复制进仓库。

### 从源码到教学代码的重写

本仓保留函数间责任和状态交接，重新写成小型 Python 类；不机械删减上游代码。设备 API、模型注册、异步进程协议压缩为显式符号边界。数学公式、组合限制与路径会随快照变化，优先以此表的原始代码条件为准。



<a id="appendix-simplifications"></a>

## 教学压缩与验证范围


### 为什么能压缩

本仓保留决定“谁调用谁、改变什么状态、消费哪种 metadata”的代码。去掉 checkpoint 权重文件、多模型分派集合、真实网络/RPC、真实张量 kernel 库、工程兼容 shim 和测试。底层数学/设备操作用 `emit` 显式标注，不能把这些节点视作可用算子实现。

| 压缩 | 保留 | 不能据此推断 |
|---|---|---|
| 四层、hidden=64、8 专家 | 3 GDN + 1 QSA、PLE/HC/MoE/MTP | 实际参数量、速度、精度 |
| 一个 graph descriptor 内逐 Work 展开模型子图 | 真正打包的 Python IDs/offsets/mask、request state slot、分支、状态提交 | 真实 packed tensor 内核效率 |
| 每请求一批在途 | future 队列、reserved、epoch、drain | 已实现上游同请求 placeholder 流水 |
| 抽象 hybrid 快照 | 共同可恢复边界、拒绝后回滚责任 | 实际显存分配与所有状态拷贝实现 |
| 固定小词表概率 | 接受/拒绝算法、bonus 和 computed 关系 | 模型生成能力 |
| Python 页池 | 引用计数、前缀键、淘汰与 pin | 多进程安全、生产 LRU 策略 |
| 顺序生成 PP 符号图 | 层范围、传输与结果广播位置 | 多设备 PP 调度/数值正确性 |
| 泛化通信节点 | 组和规约语义、dispatch/combine | 所有后端/拓扑都支持对应组合 |
| HC 每层立即 combine | mix/combine 原理与 PP 物化边界 | 原实现相同融合性能 |
| Pool 教学适配器 | 框架 hidden→pool 分支 | checkpoint 原生支持 embedding 任务 |
| 视觉编码器单节点组 | patch/encoder/merge/cache/EPD | ViT 每个数值层的完整实现 |
| 特殊 Attention 符号骨干 | 头共享、latent cache、recurrent state、可见性模式和执行层边界 | 任一模型已支持这些机制的任意组合或达到生产 kernel 性能 |

模型 MTP 与通用 `qwen3_next` 的公式不同；此仓按 Qwen4Exp 保留 embedding projection 与 per-branch hidden projection相加的路径。QSA 的 indexed_attention 名称也保留源码内部用法，不能直接把官方 config 原始 full_attention 字符串当成所有后端的已归一化层类型。

### 其他上游特性的边界

Elastic EP、在线权重更新、其他 loader（netloader/bigtensor）、多租户 LoRA 管理、distributed Ray 容错、性能监控/exporter、分布式 tracing、音频/语音、diffusion，以及各模型专属 Attention 的生产后端没有逐个复刻。MLA、滑窗、Mamba 等已有独立语义骨干，但没有接入唯一 Qwen3.8 模型，也不表示支持任意组合。RFork、共享 PLE、外部缓存与细粒度 TP 同样以独立教学骨干说明边界。源码表是本次实际核对的主链范围，并非“逐行读完两个仓库全部文件”的声明。

要求“一眼可读”与“两个生产仓库每项实现完全保真”不能同时满足；这里对压缩处逐项公开，避免用空类名冒充完整实现。进一步阅读可直接沿固定提交链接定位真实条件分支。

### 验证记录

验证仅针对本仓 Python 语法、导入、符号示例完成、文档链接和源码路径存在。没有增加或提交任何测试代码；没有运行真实 NPU，没有验证精度、性能、通信、图捕获或量化 kernel。详细交付检查结果写在仓库提交说明与交付消息中。

<a id="official-docs"></a>

## 官方文档与代码对照（2026-12-10 补充）

文档用于解释公开接口和用户可见语义，固定提交源码用于定位实现。`stable`、`latest` 和 `main` 会变化，因此文档中列出的功能不自动成为本仓模型或所有组合的支持承诺。

| 官方入口 | 本仓对应 | 这次落实的内容 |
|---|---|---|
| [Contributing / Job Board](https://docs.vllm.ai/en/stable/contributing/#job-board) | 维护与继续阅读的入口 | Job Board 是社区入门任务导航，不是推理特性清单；不把待办任务描述成已实现功能 |
| [Using vLLM](https://docs.vllm.ai/en/stable/usage/) | `entrypoints/llm.py` 与 `entrypoints/openai/api_server.py` | 离线与服务入口都汇合到同一调度/执行链，避免把两种调用方式误解成两个模型执行实现 |
| [API Reference](https://docs.vllm.ai/en/stable/api/) | `config.py`、`sampling_params.py`、`v1/request.py` | 全局 engine 配置、每请求生成参数、调度状态分别传递；pooling 教学任务仍用 config.task 选择 |
| [Ascend 中文用户指南（用户提供的地址）](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/user_guide/index.html) | Ascend 平台、worker、graph、connector | 直接访问已核对到概览；浏览工具未能展开时使用官方新路径与仓库中的对应指南交叉核对 |
| [Ascend 中文用户指南（新路径）](https://docs.vllm.ai/projects/ascend/zh-cn/latest/user_guide/index.html) | 框架级能力目录与模块旁 Markdown | 同时参考模型支持、单特性支持、组合矩阵；细节链接放入各能力对应代码目录 |

### 公开入口与请求参数

`LLM.generate(prompts, SamplingParams) → OpenAIServing.add_request → Request.sampling → SchedulerOutput.Work.sampling → runner → sampler`。`LLM.encode` 用相同模型 forward，但切到 pool 分支。这里共用 `OpenAIServing` 的小型输入适配器以省去一层重复封装，不代表上游离线接口依赖 HTTP 服务。

`SamplingParams` 是每请求参数，不能放进全局 `VllmConfig` 后让整个 batch 被迫共用同一 temperature。新示例演示同一 engine 多次生成和池化适配器入口；输出仍然来自玩具 logits。

采样函数保留 repetition penalty、temperature、top-k、top-p 的数值顺序，seed 控制每请求 RNG。投机验证按各候选位置扩展已确认历史，再取对应 target 分布；草稿分布仍为显式固定示例。真实上游还有更多 processors、输出类型和加速实现，见 [SamplingParams 文档](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/) 与 [固定源码中的 Sampler](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/worker/gpu/sample/sampler.py)。

请求 prompt logprobs 时需要重算 prompt 对应 hidden/logits，因此本仓禁用该请求的 prefix **读命中**；已计算块仍可正常发布给后续请求。只保留 log-softmax/shift/gather 的符号节点，未提供数值 logprob API 返回。源码入口：[LLM](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/entrypoints/llm.py)、[SamplingParams](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/sampling_params.py)。

### Ascend：分别核对模型、单特性和组合

继续阅读时依次检查 [支持的模型](https://docs.vllm.ai/projects/ascend/zh-cn/main/user_guide/support_matrix/supported_models.html)、[支持的特性](https://docs.vllm.ai/projects/ascend/zh-cn/main/user_guide/support_matrix/supported_features.html) 和 [特性矩阵](https://docs.vllm.ai/projects/ascend/zh-cn/main/user_guide/support_matrix/feature_matrix.html)。本仓覆盖表描述教学代码的展开程度，和官方生产支持矩阵不是同一张表。

| 需要特别区分 | 代码/原理边界 |
|---|---|
| 通用 HiSparse 与 QSA HiSparse | 通用 MLA/SFA 文档有按硬件和 KV dtype 划分的路径；本仓 BF16 校验来自固定快照 `models/qwen4_exp/hisparse.py`，不能推广成“所有 HiSparse 都只支持 BF16” |
| KV Cache Pool 与 Prefix Cache | Prefix 在本实例识别已计算前缀；外部 KV pool 还需查存储、分配本地页、加载完成后推进 computed。不能只增加一个 hash dict 就声称实现外部池 |
| KVPP 与 PP | KVPP 分配历史 KV 的存储/传输归属，PP 分配模型层计算；此快照 KVPP 面向非混合 MLA/SFA，不能直接给当前混合 Qwen4Exp 添加开关宣称支持 |
| Pooling 与模型能力 | 框架的 encode/embed/classify/score 等任务需要对应 pooler/head 和受支持模型；本仓只提供同一模型上的教学 pooler |
| 细粒度 TP 与普通 TP | embedding/LMhead 的 DP-axis 交换已接模型；o_proj/MLP 有带条件的独立机制示例，没有复刻设备权重重分片实现 |
| Runtime Guard、CPU binding、指标与 tracing | 属于运行时观察/资源与故障诊断层；不改变 decoder 数学流程，本仓未模拟其生产后端 |

这些新增阅读入口来自 [Ascend 特性指南](https://docs.vllm.ai/projects/ascend/zh-cn/main/user_guide/feature_guide/index.html)。具体限制优先核对固定提交文档：[HiSparse](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/docs/source/user_guide/feature_guide/hisparse.md)、[KVPP](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/docs/source/user_guide/feature_guide/kvpp.md)。未展开的机制继续明确列出，不用文档中的“可用”替代本仓中的实际调用实现。
