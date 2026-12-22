# KV 页管理、页内布局与 HiSparse 传输

Status: current — 教学补充核对于 2026-12-22；不改变根 README 的固定源码快照。

## 三个独立层次

| 层次 | 管理的问题 | 教学入口 |
|---|---|---|
| 页管理 | 逻辑 token 属于哪个物理页，何时分配、引用、复用和回收 | `kv_cache_manager.py`、`block_pool.py` |
| Head/Token 排列 | 每页按 `[H,N,D]` 或 `[N,H,D]` 解释 | `kv_page_layout.py` |
| K/V 排列 | 独立 K/V 视图，还是每个 head 的 K/V 紧邻 | [page_transfer.py](../../../vllm_ascend/hisparse/page_transfer.py) |

前缀缓存管理的是可复用内容和页引用；物理页号不是跨实例的缓存身份。
同一请求可以使用物理页 `[7,2]`。每页四个 token 时，逻辑 token 5 位于物理页 2 的页内位置 1；不要求物理页 7 和 2 连续。

## “按页”与“交织”没有冲突

以下只画一层、单 head、一页四个 token。每个 K 或 V 是一个完整向量。

```text
普通 QSA 的独立视图：
K 页：[K0 | K1 | K2 | K3]
V 页：[V0 | V1 | V2 | V3]

HiSparse 的交织宽行：
KV页：[K0 V0 | K1 V1 | K2 V2 | K3 V3]
                   ↑一个 token 的连续行
```

两种表示都可按页分配和回收。上图不表示整个模型所有 K、所有 V 分别占一整段内存；真实对象可能是独立张量，也可能是共享分配的不同视图，必须检查 shape、stride 和地址。

对多 head，本文的 HiSparse 行定义是 `[K_h0,V_h0,K_h1,V_h1,...]`，并不是无条件把所有 K head 拼完再拼所有 V。padding、量化 scale 和其他缓存组不在这个紧密等宽示例内。

## BLHNC 与 K/V 交织不是一回事

`BLHNC` 中 B/L/H/N/C 分别表示 block/layer/head/token/channel；讨论单层页时看 H/N/C 的顺序。HND 是 head-major，NHD 是 token-major。K/V 分量是否独立是另一项契约，不能仅从 H/N 顺序推断。

单 head 时 `[1,N,D]` 与 `[N,1,D]` 的有效数据顺序可相同，但 `[K0,K1,...]`、`[V0,V1,...]` 仍不会自动变成 `[K0,V0,K1,V1,...]`。多 head 时 HND 与 NHD 通常也不再等价。

## P/D 和 HiSparse 的交接

```text
P：页表 -> 按已协商布局写入 K/V -> 注册页面及传输元数据
                               ↓ Pull / Push
D：传输适配层 -> 正确解释 head/token 和 K/V -> HiSparse Host 行
                                                        ↓ resolver
                                              选中行 -> NPU hot -> Attention
```

普通 Mooncake 的受限 NHD 路径要求每 TP rank 一个 KV head；这是连接器页面解释的限制，不能据此声称底层通信无法搬运多 head 字节。#27481 的多 head 传输适配属于 PR 能力，不是本仓固定 main 快照原有功能；PR 状态、生产端布局配置以 PR 当前说明为准。

本仓 `page_transfer.py` 仅用 Python 序列展示边界重排，不实现网络、并发、Push/Pull 协议或生产连接器校验。`pack_host_page` 同时接受两种输入轴序，是教学 oracle，**不表示普通 Mooncake 已支持多 head NHD 注册**。

## 为什么不直接改 QSA 格式

可以研究让 QSA 原生读写交织缓存，但需要同时核实分配、写入、Attention 读取、融合存储、stride 支持和图模式。仅改变 `view` 不会重排实际字节。保持现有算子契约、在 HiSparse 交接层转换是改动边界较小的方案；是否更快必须实测。

## 运行与源码依据

运行 `python -m examples.kv_page_layout`，实际检查非连续页号、单/多 head 轴序、两种源排列得到相同 Host 行。它不需要 torch/NPU，不产生模型输出或性能数据。

- [Core KV 管理](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py)
- [Core CacheSpec](https://github.com/vllm-project/vllm/blob/main/vllm/v1/kv_cache_interface.py)
- [Ascend QSA](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/qsa.py)
- [Ascend HiSparse 绑定](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/hisparse.py)
- [多 head PD 适配 PR #27481](https://github.com/vllm-project/vllm-ascend/pull/27481)

以上 main 链接是可变化的补充阅读入口，不替代根 README 的固定快照，也不承诺 PR 已合并。
