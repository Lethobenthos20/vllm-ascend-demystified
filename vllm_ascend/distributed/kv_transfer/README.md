# KV 缓存、外部池与卸载

Status: current

页表与页内字节排列的区别见 [KV 布局专题](../../../../vllm/v1/core/KV_LAYOUT.md)，可运行 `python -m examples.kv_page_layout`。教学重排代码位于 `vllm_ascend/hisparse/page_transfer.py`，不代表普通 Mooncake 注册限制已经放开。

这里按“管理什么对象、谁持有权威数据、何时允许复用”组织能力，而不是按模型内核名组织。数值和网络是符号节点，页引用与外部 key/LRU 的教学控制流是真实 Python。

| 能力 | 骨干 | 调用位置与关键依赖 |
|---|---|---|
| KV Cache / Prefix | `vllm/v1/core/kv_cache_manager.py` | Scheduler admission/allocate→Runner slots→提交完整已验证块→free/refcount |
| AscendStore / KV Pool | `kv_pool/store.py` | 查外部块 key→分配本地页→载入所有必需状态组→完成后增加 computed；写回完成后才能释放传输 pin |
| Mooncake Store | 同上 `MooncakeStoreConnector` | AscendStore 可选外部存储后端，按对象 key 存取块 |
| Mooncake PD | `kv_p2p/mooncake_transfer.py` | register segments→交换远端 metadata→TransferEngine batch read/write→completion→ACK |
| PD / EPD | `kv_p2p/mooncake_hybrid_connector.py`、`ec_transfer` | P/D 页号不同；E 传 encoder features，P/D 传 decoder 缓存与 hybrid 状态 |
| KV Cache CPU Offload | `kv_pool/store.py` 的 `CPUOffloadingConnector` | pinned Host primary LRU，D2H save/H2D restore；省略 filesystem 二级 tier 后端 |
| Layerwise KV Offload | `worker/layerwise_offload.py` | P 侧按 cache group 使用兼容 buffer，逐层存/传完成后才让后层复用 |
| Sparse KV Offload | `sparse_kv_offload/sparse_kv_offload_manager.py` | Host 保留完整主 KV，TopK 选行→LRU miss→DMA→物理重映射→attention |
| HiSparse | `hisparse/backend.py` | resident/hot/Host resolver；独立于 sparse offload manager，配置互斥 |
| KVPP | `distributed/kvpp.py` | KV 按层指定存储 owner，非 owner 分阶段接收；模型计算并行方案不因此变成 PP |

## 三种复用不能混淆

Prefix hit 表示前缀已经计算；外部 KV hit 还需要恢复到本实例的物理页；HiSparse hit 表示本次选中的 KV 已在可读 resident/hot 行。外部块 key 必须反映模型身份、缓存布局、quant、并行 shard 与 prefix 身份，不能用源物理地址作为跨实例 key。

教学 `ExternalBlockStore` 用一个有界 Python 字典代替真实 Store/CPU 分配器，保存 payload 节点和 hybrid 快照标记。它没有实现 RPC、物理多组 buffer、超时重试和跨主机共享内存。CPU、AscendStore、Mooncake 后端共用读写协议骨干，分别在轨迹中标出数据面；并未把它们宣称为可互换的生产后端实现。

## Layerwise 与 Sparse 是两种节省 HBM 的方式

Layerwise P 端在当前层 KV 已送出/存入 backing store 后，复用临时 attention KV buffer。GDN/PLE 递推状态不能和其他层混用。本仓将完整 hybrid 状态的存取放在 CacheManager，逐层复用只标注兼容 attention buffer 的依赖。

Sparse D 端保留 Host 全量数据，按当前 attention 选择的行搬入 NPU。它并不表示丢弃未选择 token 的逻辑历史，也不意味着 Prefix Cache 可以跳过状态恢复。

## KVPP 的模型边界

当前固定快照的 KVPP 支持非混合 MLA/SFA、eager/PIECEWISE、DCP=1。Qwen3.8Next 是混合模型，因此 `framework_features kvpp` 用独立 cache owner/transfer 机制示例，**不把它挂到 Qwen forward**，也不添加第二个模型。`KVPPManager(hybrid=True)` 明确拒绝。

## 官方细节与实现入口

- [KV Pool / AscendStore](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md)
- [Layerwise and Sparse KV Offload](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/docs/source/user_guide/feature_guide/layerwise_and_sparse_kv_cache_offloading.md)
- [CPU Offload](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/docs/source/user_guide/feature_guide/kv_cache_cpu_offload.md)
- [Mooncake Hybrid Attention](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/docs/source/user_guide/feature_guide/mooncake_hybrid_attention.md)
- [KVPP 限制](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/docs/source/user_guide/feature_guide/kvpp.md)
- [Encoder Cache Offload](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/docs/source/user_guide/feature_guide/encoder_cache_offload.md)：`ECCPUConnector` 缓存视觉输出，和 decoder KV 分开；D2H 等计算事件，计算流等 H2D 完成。
