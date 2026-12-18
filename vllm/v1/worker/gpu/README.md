# MRV2：批次、图档位与 CacheSpec/Group

Status: current — 参考快照核对日期 2026-12-10。

## 一轮调用真正做什么

`EngineCore.schedule → Executor → NPUWorker → NPUModelRunner → GPUModelRunner.execute_model`。

MRV2 不是一个新的 engine 版本，也不是“每个模型各写一遍调度”。它在 worker 维护持久 request/device state，逐步消费 scheduler 的增量输出，并将其转换成稳定输入 buffer 和本轮 metadata。

1. `RequestStates.update` 回收 finished state slot，加入新请求，stage block table 更新。request ID、持久 state slot、本轮 batch index 是三种编号。
2. `CudaGraphManager.dispatch` 用真实请求数、token 数、query 长度、backend 能力选择 runtime descriptor；共享 collective 的 DP ranks 还要同步。
3. `InputBatch.prepare` 打包连续 input IDs/positions，建立 query_start_loc、seq_lens、padding mask，复制到固定 buffer。
4. `init_attn_backend / prepare_attn` 按 cache group/backend/spec 构造 metadata，将 manager 页表转成 kernel slot、递推 state index。
5. PCP/模型专用状态准备、forward context、完整图/分段图/eager，接模型 forward。多模态 embedding 只在第一 PP 段准备。
6. 保存 `execute_model_state`，随后走 `sample_tokens` 或 `pool`；只有最后 PP 段输出。spec 接受数回传所有段，提交状态后才发布 prefix/回收页。

教学版一个 descriptor 包住整个逻辑 batch；为可读性，在 callback 里逐 Work 展开模型符号子图。真实 MRV2 是一次 packed tensor forward。示意 token 数据和 offsets 是 Python 实际值，设备 tensor/持久地址与拷贝是符号节点。

## 五种配置模式，三种 runtime 模式

| 配置 | uniform decode | prefill / mixed |
|---|---|---|
| NONE | NONE | NONE |
| PIECEWISE | PIECEWISE | PIECEWISE |
| FULL | FULL（后端支持时） | FULL（后端支持 mixed 时，否则收窄） |
| FULL_DECODE_ONLY | FULL | NONE |
| FULL_AND_PIECEWISE | FULL | PIECEWISE |

实际 runtime 只有 NONE/PIECEWISE/FULL；后两项是分开 decode 与 mixed 的配置策略，不是另两种捕获 API。backend 的 ALWAYS/UNIFORM_BATCH/NEVER、query 长度能力、profile/dynamic encoder 等条件还会收窄有效模式。默认示例模型声明 UNIFORM_BATCH，本仓对不支持的 FULL mixed 路径采用保守 eager fallback；上游先进行更完整的配置兼容性协商。

`BatchExecutionDescriptor` 是 graph cache key：mode、padded token/request 容量、uniform query 或 max query bound、active LoRA case、microbatch 数。同 token 数但 query_len、request 数或 ubatch 不同，未必能复用同一个 FULL 图。

### 档位、对齐与 padding 的数字例子

- 普通 decode：3 请求×每请求 1 token，request 档位升到 4，执行容量 4。
- 固定 K=2 投机：3 请求×每请求 anchor+2 draft=3 token；request 档位 4，容量为 **12**，不能简单按普通 decode 的 token 档位取 4。
- prefill：真实 7 token，token 档位 8；PIECEWISE 不必按相同方式 padding request 数。
- 变长验证：最大 K 不变，本轮 query 可为 `[1,3,2]`，实际 token=6，使用 token 档位和 max-query bound；不能套 uniform query=3 的 key。
- DP ranks 若进入共享 EP/细粒度 TP collective，需协商 mode/形状/active masks；不能各自就近挑不同容量然后调用同一个 collective。

`InputBatch` 保留 `num_tokens=9` 和 `num_tokens_after_padding=12`。真实 request 的有效 offsets 为 `[0,3,6,9]`，dummy request 的 seq_len 为 0、padding slots 为 -1。Ascend FIA 某些布局又要求设备 query offsets 覆盖物理 query 张量，例如 `[0,3,6,9,12]`；它和 CPU 有效 offsets 不是同一语义，dummy query 对应 zero-KV sequence，不能推进 computed。代码在 NPU runner 单独显示这一步。

PCP 的局部 token 重排、SP 的 token 对齐、DP 的 collective 容量、graph 的 capture bucket 和 KV page 的字节对齐是不同约束；不能拿其中一个 padding 值覆盖其他逻辑长度。本仓 PCP/DP 设备通信仍是符号节点，`align_dp_descriptors` 用独立小例子展示协商原理。

## spec 与 group 到底是哪种

这里的 **KVCacheSpec** 是存储规格，和 **speculative decoding** 的 spec 缩写无关。

| 对象 | 管什么 | 不管什么 |
|---|---|---|
| KVCacheSpec | 单层 block/state 数、dtype、components、page bytes、byte alignment、DCP sharding | 请求调度优先级 |
| ManagerConfig | append、window/recurrent 等分配/复用策略及参数 | attention kernel 选择 |
| KVCacheLayerConfig | 某层的 manager policy + spec | CUDA/HCCL 进程组 |
| KVCacheGroup | 共享 manager policy、block_size、DCP 分片方式的层；共享一张逻辑 block table | 不要求所有层有相同 backend/张量 shape |
| AttentionGroup | 在某 KV group 内，按 backend+spec+Q-head 数再分，复用 metadata builder | 不等于 KV group，也不等于 TP/EP 通信组 |
| TP/EP/PP 等 group | ranks 与 collective 拓扑 | cache 页的内容布局 |

`build_cache_config` 以唯一模型建立 Attention KV、压缩 indexer、GDN conv/SSM、PLE conv 的演示 specs。Attention 与 indexer 可共享 append policy 的 KV group，却拆成不同 AttentionGroup；recurrent state 不写成逐 token K/V。Indexer 仅在完整压缩组末尾写一个 state slot，未满组状态要延续。

流程是：模型层声明需求→backend customize spec/layout→按 policy 分组→profile/预算规划页数与物理 tensor→建立 layer views→metadata builder 绑定 block tables→forward→提交已验证状态。Prefix 命中长度需取各状态组共同可恢复的边界。

本仓保留 spec/page byte 计算、grouping、layer_to_group 和 metadata 消费；维度是缩小演示值，不是实际 Qwen checkpoint 显存。原单页池仍把一个 ID 当作各 group 的一束页，未复刻上游按组独立分配、跨 PP 投影、所有布局 alias/packing。不能据演示页字节数推算生产 HBM。

## 对照源码

- [MRV2 model_runner](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/worker/gpu/model_runner.py)
- [InputBatch / InputBuffers](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/worker/gpu/input_batch.py)
- [Graph descriptor / dispatch](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/worker/gpu/cudagraph_utils.py)
- [KVCacheSpec / Group / ManagerConfig](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/kv_cache_interface.py)
- [AttentionGroup 初始化](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/worker/gpu/attn_utils.py)
- [官方 CUDA Graphs 设计](https://docs.vllm.ai/en/stable/design/cuda_graphs/)

运行：`python -m examples.mrv2_layout`；它打印模式对照、spec K=2 档位、padding、DP 协商和两种 group 划分。

<a id="mixed-width"></a>
## 从 13 行判断本步能否重放

[讲义第 10–14 页](../../core/sched/mamba-prefix-mtp.md#page-10) · [教学实现](cudagraph_utils.py) · [调度来源](../../../../vllm_ascend/core/README.md#handoff)

在固定宽度 MTP3、FULL_DECODE_ONLY、无自适应验证且有匹配图档位的示例中，四条请求 [4,4,4,1] 总计 13 行，达不到 4 × 4。恢复三个无效占位后，四条请求均为 4 行。整批末尾额外填三行无法修复第四条请求的查询偏移。

| 生产函数 | 断点处检查 |
|---|---|
| [get_uniform_decode_token_count](https://github.com/vllm-project/vllm/blob/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71/vllm/v1/worker/utils.py#L1103-L1120) | Decode 资格和等宽同时满足才返回宽度，混合时返回 None |
| [CudaGraphManager.dispatch](https://github.com/vllm-project/vllm/blob/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71/vllm/v1/worker/gpu/cudagraph_utils.py#L557-L601) | 等宽时优先尝试固定图。其他候选仍可匹配，兼容时提前 return desc，全部失败才返回 NONE |
| [sync_cudagraph_and_dp_padding](https://github.com/vllm-project/vllm/blob/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71/vllm/v1/worker/gpu/dp_utils.py#L186-L224) | 普通 DP 路径协调模式与宽度。一个 rank 投 NONE 可使全组退图 |
| [execute_model](https://github.com/vllm-project/vllm/blob/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71/vllm/v1/worker/gpu/model_runner.py#L2212-L2250) | FULL 显式 replay，其他分支还需区分 PIECEWISE 和 NONE |

运行 `python -m examples.mtp_tail` 对照四请求断言和 DP4 输出。日志中同时看每条请求的宽度、协调前后的模式及主模型 replay。草稿模型独立选图。
