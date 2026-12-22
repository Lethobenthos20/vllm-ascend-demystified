# Attention 结构、递归状态与执行后端

Status: current

QKV 的 TP 分片、O 投影后的 `[T,D]` 归约，以及 PCP 的 query 分工、KV 收集与位置恢复，见[彩色图文专题](../../docs/tp-pcp-qkv.md)。其中 D=hidden size，d=head_dim。

本节教学整理与维护：[Lethobenthos20](https://github.com/Lethobenthos20)。上游实现的作者与归属仍以固定源码和仓库许可证为准。

这一目录把容易混用的概念分为三层：**模型语义**决定每个 token 与什么信息交互，**缓存表示**决定跨 step 保存什么，**执行后端**决定如何在设备上高效计算。同一个模型结构可以使用不同 kernel；同一个 Flash/Paged 后端也可以服务多种头布局。

运行全部符号路径：

```bash
python -m examples.framework_features attention-variants
python -m examples.framework_features flash
```

## 一张表先分清

| 机制 | 改变什么 | 跨 step 保存 | 主要收益/代价 |
|---|---|---|---|
| MHA | 每个 Q 头有独立 K/V 头 | 每 token 全部 K/V 头 | 表达直接，KV cache 最大 |
| GQA | 一组 Q 头共享一个 K/V 头 | 每 token 较少 K/V 头 | 降 KV 容量与带宽，仍保留多组 KV |
| MQA | 所有 Q 头共享一组 K/V | 每 token 一组 K/V | KV 最小；共享更强，kernel/并行布局需匹配 |
| MLA | K/V 先压到低秩 latent，RoPE 部分解耦 | 每 token latent + 共享 RoPE key | 比普通 K/V 更紧凑；需重建或权重吸收 |
| SSM | 用递归状态传播历史 | 固定形状 state | decode 状态不随序列增长；不能像 KV 一样任意截断 |
| Mamba/Mamba2 | 选择性 SSM，通常带 causal-conv 历史 | conv state + SSM state | prefill 可 scan/SSD，decode 递推；状态需 checkpoint/回滚 |
| GDN | gated delta-rule 线性注意力 | conv state + 矩阵状态 | prefill chunk 并行、decode 递推；它不是经典 Mamba SSM |
| Sliding/Local | 限定 query 的可见窗口 | 最近窗口 K/V | 计算/缓存受窗口限制，但丢失窗口外直接连接 |
| Indexed Sparse | indexer 先选 Top-K，再做注意力 | 全量或分层/卸载 KV + 索引状态 | 少读 KV；选择质量和 gather 成为新瓶颈 |
| Cross-Attention | Q 与 K/V 来自不同序列 | encoder K/V 或 features | decoder 读取 encoder；通常不是因果 self-attention |
| Attention Sink | 窗口之外保留少量前缀 token | sink + 最近窗口 K/V | 支持稳定流式窗口；是可见性策略，不是新头布局 |
| FlashAttention | 不改变上述数学语义 | 取决于模型结构 | tile + online softmax，减少中间矩阵 IO |
| PagedAttention | 不改变注意力公式 | 分页 KV/block table | 解决动态请求的物理存储与寻址 |

## MHA、GQA、MQA：改变 K/V 头共享

[head_sharing.py](head_sharing.py) 用一个 `HeadLayout(q_heads, kv_heads, head_dim)` 覆盖三者：

```text
MHA: q_heads = kv_heads
GQA: 1 < kv_heads < q_heads，且 q_heads % kv_heads == 0
MQA: kv_heads = 1
```

三者的注意力公式仍是 `softmax(QKᵀ/√d + mask)V`。区别在于 query head 到 KV head 的映射，以及每 token 写入多少组 K/V。忽略量化 scale、页填充和 TP 复制时，相对同 Q 头数 MHA 的 KV 元素比例约为 `kv_heads / q_heads`。例如 `8Q/2KV` 的 GQA 约为 MHA 的四分之一，`8Q/1KV` 的 MQA 约为八分之一。

这不是“把 K/V 在 cache 中复制给每个 Q 头”。物理 cache 仍只存独立 KV heads，kernel 根据 `query_head // queries_per_kv` 读取对应组。真实 vLLM 后端也显式维护 `num_queries_per_kv = num_query_heads // num_kv_heads`。

## MLA：压缩的是每 token 的 KV 表示

MLA 与 MQA/GQA 不只是同一个“减少 KV heads”旋钮。MLA 把每 token 的 K/V 信息下投影为低秩 latent `c_KV`，并单独保存共享的 RoPE key 分量：

```text
cache[token] = [c_KV(token), k_PE(token)]
```

用省略 bias、归一化与位置编码的简化式表示：

```text
h                    : [hidden_dim]
c_KV = W_DKV · h     : [kv_lora_rank]
K_nope = W_UK · c_KV : [num_heads × qk_nope_head_dim]
V = W_UV · c_KV      : [num_heads × v_head_dim]
```

这里首先压缩的是特征维度：`hidden_dim → kv_lora_rank`，并不是把 query head 数压少。上投影后，特征再 reshape 为各个 head 的 K/V；所有 head 共享同一份低维 `c_KV` 作为信息来源。RoPE key 分量 `k_PE` 单独缓存，是因为位置相关的旋转变换不能直接按普通低秩 K/V 路径处理。

prefill 后端可以重建多头 K/V；decode 常把 K 的上投影权重吸收到 Q 路径，在 latent 空间执行形似 MQA 的等价计算，再通过 V 上投影恢复多头输出。[head_sharing.py](head_sharing.py) 同时画出这两条语义路径，但不固定某个设备后端必须选哪一条。

MLA 的页大小应按 `kv_lora_rank + qk_rope_head_dim` 等实际布局计算，不能继续套用普通 `2 × num_kv_heads × head_dim`。上游也使用独立 `MLAAttentionSpec`。

### MLA 与 hybrid cache block size

MLA 的 block 对齐粒度来自具体 backend kernel 的 tile/page 布局，不是 MLA 数学定义强制为某个数。当前上游 `HybridAttentionMambaModelConfig` 对普通 Attention 使用 16-token 对齐，对 MLA 使用更大的粒度：CUTLASS MLA 为 128，其他 MLA backend 为 64。换一种 kernel 实现，这些数字也可能变化。

[vLLM 模型配置骨干](../../vllm/model_executor/models/config.py) 保留了这段选择逻辑；[Ascend 入口](cache_block_size.py) 只复用通用结果，不复制规划算法：

```python
if layout.use_mla:
    kernel_alignment = 128 if layout.backend == "CUTLASS_MLA" else 64
else:
    kernel_alignment = 16
```

在 Attention + Mamba/GDN hybrid 模型中，vLLM 先计算一个 Attention token 的 cache 字节数，再选择能够容纳一个 recurrent state page、同时满足 backend 对齐的最小 block：

```text
required_tokens = ceil(mamba_state_page_bytes / attention_bytes_per_token)
attn_block_size = ceil(required_tokens / kernel_alignment) × kernel_alignment
```

`mamba_cache_mode="all"` 还要求同时对齐 Mamba kernel 的 `chunk_size`，实际使用 `lcm(mamba_chunk_size, kernel_alignment)` 作为取整粒度；`align` 路径只取满足 Attention backend 对齐和 page 容量的最小合法值，随后令 `mamba_block_size = attention_block_size`。因此较大的 MLA 对齐粒度可能让最终 block size 更大、prefix cache 命中粒度更粗，但能满足对应 kernel 的访存和分块约束。

对应的两条骨干分支是：

```python
if mamba_cache_mode == "all":
    granularity = lcm(mamba_chunk_size, kernel_alignment)
    attn_block_size = granularity * cdiv(required_tokens, granularity)
else:
    attn_block_size = kernel_alignment * cdiv(
        mamba_state_page_bytes,
        kernel_alignment * attention_bytes_per_token,
    )

assert attn_block_size * attention_bytes_per_token >= mamba_state_page_bytes
```

运行 `python -m examples.framework_features attention-variants` 可以同时看到普通 Attention、64 对齐 MLA、128 对齐 CUTLASS MLA 在 `all` 和 `align` 下的规划结果。

## SSM、Mamba、GDN：固定形状 state，不是逐 token KV

[recurrent_state.py](recurrent_state.py) 将共同生命周期展开为：

```text
读 S(t) → prefill scan/chunk 或 decode recurrence → 得到 S(t+n) → commit/checkpoint
```

state tensor 的 shape 由层维度决定，不等于 token 位置。`S4608` 表示“处理完前 4608 个 token 的状态”，不是 state 有 4608 个元素。

- 通用 SSM 用隐状态递推概括历史。
- Mamba/Mamba2 是选择性 SSM；常同时维护短卷积历史和 SSM state。长 prefill 可用 selective scan 或 SSD chunk 算法，decode 使用单步递推。
- GDN 使用 gated delta rule 的矩阵状态。它不等同于 Mamba，但在 vLLM 中复用相近的 Mamba cache manager/metadata，因为状态的分配、prefix checkpoint、抢占恢复和投机回滚问题相同。

递推一般不可逆。MTP/EAGLE 向前试算 `N` 个候选 token 时，验证可能接受任意前缀，因此需要临时保留各可能接受终点的状态。普通 align 更新还需 previous/current 双缓冲；这解释了状态页容量中的 `2 + speculative_blocks`，并不表示一份 state 的长度随序列增长。

prefix cache 若要从 block 边界恢复，所有 recurrent 层都必须有同一边界的 checkpoint。普通 fused forward 只导出 final state 时，scheduler 要在边界切 step；支持 internal prefill checkpoint 的算子则可在一次 forward 中复制中间 state 后继续计算。

## 滑窗、稀疏、Cross 与 sink：改变可见集合

[patterns.py](patterns.py) 记录四类独立语义：

- Sliding/Local Attention 只访问最近窗口。旧 KV 能否立即释放还受 hybrid layer、prefix cache、chunked prefill 和共享页约束。
- Indexed Sparse Attention 用 indexer 选择 token/block，再 gather 选中 KV。QSA、DSA、Sparse MLA 属于这一大类，但索引器、训练目标和 cache layout 并不相同，不能互换名字。
- Cross-Attention 的 Q 来自 decoder，K/V 来自 encoder；其缓存身份与 decoder self-attention 不同。
- Attention Sink 保留少量固定前缀和最近窗口，属于 mask/cache-retention 策略。

Qwen3.8-Flash-Next 的 indexed QSA 和 GDN 继续走模型自己的 [attention_dispatch.py](../models/qwen4_exp/attention_dispatch.py)，这些通用示例不声明能替换该模型层。

RoPE、ALiBi 属于位置编码/偏置，TP、DCP、PCP 属于并行切分，量化属于表示格式；它们都可能影响 attention kernel 和 cache layout，但不应单独冒充一种新的注意力数学结构。

## FlashAttention 与 PagedAttention 为什么另列

[flash_attention.py](flash_attention.py) 的 `flash_attention_row` 显式写出分 tile 在线 softmax：更新 running max，重缩放旧分母/分子，再加入新 tile 的贡献，最后归一化。它避免物化完整 attention 矩阵，但不把 MHA 变成 GQA，也不把 dense attention 变成 sparse attention。

`FlashAttentionBackend` 显示模型 Attention→后端→FA3 算子的接口。固定 Ascend FA3 指南只支持 eager/PIECEWISE，full ACL capture 不可用，RoPE 在 attention 外完成。PagedAttention 解决 block table/物理页寻址，也不改变注意力数学语义。

批次不变性见 `vllm_ascend/batch_invariant.py`：除每请求 RNG 外，还需要与 batch 大小/顺序无关的 tiling、规约顺序、通信与确定性算子。`EngineCore → SymbolicBackend.emit → BatchInvariantPolicy.select` 将支持表达的节点切到稳定算子语义；其余节点不被自动宣称稳定。没有 NPU 数值执行，不能用轨迹或 toy token 相同作为实际 bitwise invariance 的证据。

## 固定源码与原始论文入口

- [vLLM GQA/MQA 后端头映射](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/attention/backends/triton_attn.py)
- [vLLM MLA layer](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/model_executor/layers/attention/mla_attention.py)
- [vLLM hybrid Attention/Mamba block size 计算](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/model_executor/models/config.py#L103-L248)
- [vLLM Mamba/Mamba2 layers](https://github.com/vllm-project/vllm/tree/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/model_executor/layers/mamba)
- [vLLM recurrent state cache spec](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/kv_cache_interface.py)
- [固定 vLLM-Ascend GDN backend](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/attention/gdn.py)
- [固定 vLLM-Ascend MLA backend](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/attention/mla_v1.py)
- [Multi-Query Attention](https://arxiv.org/abs/1911.02150)、[Grouped-Query Attention](https://arxiv.org/abs/2305.13245)
- [DeepSeek-V2 / MLA](https://arxiv.org/abs/2405.04434)
- [Mamba](https://arxiv.org/abs/2312.00752)、[Mamba-2 / SSD](https://arxiv.org/abs/2405.21060)
- [Gated Delta Networks](https://arxiv.org/abs/2412.06464)
- [FlashAttention](https://arxiv.org/abs/2205.14135)、[PagedAttention/vLLM](https://arxiv.org/abs/2309.06180)
- [Flash Attention 官方指南](https://docs.vllm.ai/projects/ascend/zh-cn/latest/user_guide/feature_guide/flash_attention.html)
- [固定 FA3 限制](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/docs/source/user_guide/feature_guide/flash_attention.md)
- [批次不变性官方指南](https://docs.vllm.ai/projects/ascend/zh-cn/latest/user_guide/feature_guide/batch_invariance.html)
- [固定算子分派实现](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/batch_invariant.py)
