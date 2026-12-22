# 从 QKV 到 O 投影：TP、PCP 的计算分工与通信量

Status: current — 2026-12-22 补充专题；不改变仓库首页的原始源码快照。

**通信量由实际跨卡传输的张量 shape 决定。** TP 的常见 O 投影后归约传递输出激活；PCP 的 hidden-state 交换传递 token 的 hidden 向量，KV 交换则传递 K/V。先确定通信发生在哪一步，再计算数据量。

## 1. 符号和完整计算链

全文使用 **D 表示 hidden size**，使用小写 d 表示每个 head 的维度，避免混淆。

| 符号 | 含义 |
| --- | --- |
| T | 当前序列或计算批次的 token 数；矩阵示例先按单序列说明 |
| D | hidden size，每个 token 的模型隐藏向量宽度 |
| n_q、n_kv | query head 数、KV head 数 |
| d | head_dim；本专题示例的 Q/K/V head_dim 相同 |
| A = n_q × d | Q 和 Attention 输出的完整宽度 |
| B = n_kv × d | K、V 各自的完整宽度 |
| p、s | 相应通信组的卡数、每个元素的字节数 |

采用数学右乘约定：

```text
X [T,D]
  ├─ × Wq [D,A] → Q [T,A]
  ├─ × Wk [D,B] → K [T,B]
  └─ × Wv [D,B] → V [T,B]
              ↓ 分 head 的 Attention
           Z [T,A]
              ↓ × Wₒ [A,D]
           Y [T,D]
```

![QKV 投影与 MHA/GQA 宽度](assets/tp-pcp/qkv-widths.svg)

### 为什么不能将 Wq、Wk、Wv 的宽度都写为 A

MHA 的 query head 和 KV head 数相同，因此 A=B；GQA 的 KV head 更少，A 与 B 不同。

例如 n_q=32、n_kv=8、d=128：A=4096，B=1024。

```text
Q = X[T,D] × Wq[D,4096] → [T,4096]
K = X[T,D] × Wk[D,1024] → [T,1024]
V = X[T,D] × Wv[D,1024] → [T,1024]
```

D 与 A 不要求相等；O 投影负责将 Attention 输出宽度 A 映射回 D。

## 2. TP：从 QKV 权重分片到 O 后归约

TP2 让两张卡处理相同 token，分别负责一部分 head。下面先用 MHA、head 数可均匀切分的情况说明。

完整 Wq 为 [D,A]，按数学矩阵的输出列切分：

```text
Wq [D,A]
  ├─ Wq₀ [D,A/2] → 卡0
  └─ Wq₁ [D,A/2] → 卡1

卡0：X[T,D] × Wq₀[D,A/2] = Q₀[T,A/2]
卡1：X[T,D] × Wq₁[D,A/2] = Q₁[T,A/2]
```

K/V 同样按其各自宽度切分。GQA 中不能机械地将三者都写成 A/2；KV head 不足时还可能复制 KV head。

![TP2 的 QKV、Attention、O 投影与 AllReduce](assets/tp-pcp/tp-qkv-allreduce.svg)

### 为什么 Attention 的本地输出是 [T,A/2]

每卡 Q 对应 n_q/2 个 head。单个 head 的计算是：

```text
Q_h [T,d] × K_hᵀ [d,T] → 分数 [T,T]
softmax(分数) [T,T] × V_h [T,d] → 输出 [T,d]
```

将本卡所有 head 合并，得到 [T,(n_q/2)×d]，即 [T,A/2]。A/2 来自 QKV 投影权重及 head 分片，不是输入 X 自动减少一半宽度。

### “O 矩阵第二维”究竟指哪里

这是 **Attention 之后的输出投影**，不是输入端的 QKV 投影：

$$
Z_i[T,A/2]\;W_{o,i}[A/2,D]=Y_i[T,D]
$$

![O 投影乘法的维度收缩](assets/tp-pcp/o-projection-dimensions.svg)

中间两个 A/2 对应做乘加，结果保留 T 和 D。因此 **数学写法中 O 权重的第二维 D 决定每个 token 输出多少个元素，也决定后续归约张量的宽度**。

两张卡得到的是同一输出的不同部分和：

$$Y=Y_0+Y_1$$

例如 T=100、A=4096、D=3072、TP=2：

```text
[100,2048] × [2048,3072] = [100,3072]
```

每卡得到 100×3072 个部分结果元素，随后跨卡相加。**通信的是这些结果，不是 O 权重。**

PyTorch `Linear.weight` 通常存储为 [out_features,in_features]；本地 O 权重存为 [D,A/2]，执行 `Z_i @ weight.T`。同一个输出宽度 D 在这个存储约定中是第一维，所以“第二维”必须结合乘法约定解释。

### TP 通信量怎么算

这一次归约的逻辑张量大小为：

$$M_{\mathrm{TP}}=T D s$$

逻辑张量大小不是整个网络的实际传输总字节数。以 p 卡 ring AllReduce 为例，每 rank 发送约 2(p−1)/p × M，接收也约这么多；若统计收发合计，再乘 2。算法、拓扑和 TP+SP 的 ReduceScatter 路径会改变实际流量及输出分布。

## 3. PCP：分 token，不是每卡重复计算完整 Attention

PCP2 将 token 分配给不同卡，本卡计算本地 token 的 QKV。下面使用“本地 Q＋AllGather KV”说明 query 分工：

![PCP2 本地 Q、跨卡 KV 与本地 Attention](assets/tp-pcp/pcp-kv-attention.svg)

- 卡0、卡1各有 T/2 个 query。
- 本地 query 需要访问其他卡 token 的 key/value，因此收集所需 K/V。
- 每卡只输出本地 query 的结果 [T/2,A]，不是每卡计算 T 个 query。

**访问全局 KV，不等于计算全部 query 的输出。** 图中为了说明 shape 使用 dense Attention；因果可见性和稀疏选择仍决定真正需要访问的 key。

### 为什么每卡是 T²/2

忽略 causal mask，一个完整分数矩阵有 T 个 query × T 个 key。PCP2 每卡负责 T/2 个 query：

$$\frac{T}{2}\times T=\frac{T^2}{2}$$

![8 个 query 与 8 个 key 的按行分工](assets/tp-pcp/attention-score-partition.svg)

例如 T=8，原来 8×8=64 对；每卡 4×8=32 对。T²/2 是每 head、每卡负责的分数矩阵元素数，不是完整 FLOPs；每对 Q/K 还要做长度 d 的点积，后续还要计算 softmax 和乘 V。FlashAttention 不要求把这个完整分数矩阵写入显存。

causal Attention 仅下三角有效。若简单按前后半段分配，后半段 query 的可见 key 更多，工作量不均衡；交错或前后配对分块可改善平衡。

## 4. 交错 token 后，QKV 和位置如何对应

**交错分配的是 token 位置，因此对应的 X、Q/K/V、输出和位置元数据要一起保持对应关系，不是只把 Q 单独排序。**

![交错 token、QKV 与 AllGather 后的位置恢复](assets/tp-pcp/interleaved-tokens.svg)

示例按奇偶位置分配：卡0拥有 0、2、4、6，卡1拥有 1、3、5、7。投影只改变每个 token 的特征，不改变它对应的原始位置。

```text
卡0：X₀ X₂ X₄ X₆ → Q₀ Q₂ Q₄ Q₆、K₀ K₂ K₄ K₆、V₀ V₂ V₄ V₆
卡1：X₁ X₃ X₅ X₇ → Q₁ Q₃ Q₅ Q₇、K₁ K₃ K₅ K₇、V₁ V₃ V₅ V₇
```

下标表示原始 token 位置，不是 rank。若按 rank 顺序 AllGather，K 可能暂时排列为：

```text
K₀ K₂ K₄ K₆ | K₁ K₃ K₅ K₇
```

需通过重排或位置映射恢复对应关系。**RoPE 和 causal mask 使用原始位置，不能将卡内第 2 个 token 当作原序列位置 1。** 奇偶分配用于展示映射；实际前后配对分块不等于固定奇偶切分，也不保证所有请求都严格等负载。

## 5. AllGather 到底收集什么

### 路径一：收集 K/V

在第 3 节方案中，Q 保留在本卡；AllGather 收集各卡本地 token 的 K/V 张量。每卡随后用自己的 Q 和所需全局 K/V 做 Attention。

当 K、V 各有宽度 B，使用相同 dtype、忽略 padding 和打包元数据时，完整 K/V 有效数据大小为 2TBs，p 卡均匀切分后每 rank 接收：

$$R_{\mathrm{KV}}=\frac{p-1}{p}\;2TBs$$

PCP2 每卡接收另一半 K 和另一半 V，合计 TBs。这里收集的是 K/V 张量或打包 payload，不意味着每一步重新传输全部历史分页 KV cache。

### 路径二：收集投影前的 X

“投影前 X”指尚未乘 Wq/Wk/Wv 的 hidden states。若某个阶段收集 X，则每个 token 携带 D 个元素：

```text
token 0：[x₀,x₁,…,xD₋₁]  ← D 个元素
token 1：[x₀,x₁,…,xD₋₁]
```

![hidden-state AllGather 的传输对象与后续计算分工](assets/tp-pcp/hidden-allgather.svg)

p 卡均匀切分时，每 rank 接收的有效数据为：

$$R_X=\frac{p-1}{p}\;TDs$$

PCP2 就是 T/2 × D × s。这解释了 **hidden-state 交换为什么与 hidden size D 有关**。

收集完整 X 后仍需按 query、head 或其他维度分工，才能减少重复计算。如果每卡拿完整 X、完整权重并计算全部 Attention，就没有这部分计算加速收益。**PCP 不要求必须在 Attention 前 AllGather X**；也可以交换 KV、轮转 KV 或转换 token/head 分片布局。

### 三种通信不要混淆

| 通信位置 | 对象 | 维度／逻辑大小 | 操作含义 |
| --- | --- | --- | --- |
| TP O 投影后 | 部分输出激活 Y_i | [T,D]，TDs | 相加同一输出的不同贡献 |
| hidden-state gather | 投影前或其他边界的 X | 完整 [T,D] | 拼接不同 token 行 |
| KV gather | 本地 token 的 K 和 V | 各 [T,B]，合计 2TBs | 补齐本地 query 所需的 K/V |

上述公式只统计指定 collective 的有效 payload，不是整层、整模型、整个网络的总通信量；GQA、TP 叠加、量化、padding、metadata 和通信实现需按实际张量计入。

## 6. 与教学代码及真实源码的对应

### 本仓 vLLM 骨干

- [`ParallelState.column_linear`](../vllm/distributed/parallel_state.py)：QKV 按输出宽度分片。
- [`ParallelState.row_linear`](../vllm/distributed/parallel_state.py)：O 按输入宽度分片，普通 TP 路径归约部分结果。
- [`QSAAttention.forward`](../vllm/models/qwen4_exp/common/qsa.py)：QKV → QK norm/RoPE → KV 写入 → Attention → O 投影。
- [`Qwen4ExpDecoderLayer.forward`](../vllm/models/qwen4_exp/amd/model.py)：SP gather/reduce 的调用位置；SP 的 TP 组通信不能直接标为 PCP KV 通信。

### 本仓 vLLM-Ascend 骨干

- [`PCPManager.partition`](../vllm_ascend/worker/v2/pcp_manager.py)：token 分配以及原始位置、slot 和恢复映射。
- [`PCPManager.restore`](../vllm_ascend/worker/v2/pcp_manager.py)：hidden states 恢复到全局采样顺序。这是 hidden 恢复边界，不是把所有 Attention 都放到每张卡上重算。
- 新增 [`examples/tp_pcp_communication.py`](../examples/tp_pcp_communication.py)：用实际小矩阵演示 TP 部分和等价、交错投影、KV 收集与恢复、causal mask 的位置语义，并打印通信 payload。

运行：

```bash
python -m examples.tp_pcp_communication
```

### 真实源码入口

1. [vLLM `QKVParallelLinear`、`RowParallelLinear`](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/model_executor/layers/linear.py)：权重分片、KV head 复制条件和输出归约。
2. [Ascend Qwen4 QSA](https://github.com/vllm-project/vllm-ascend/blob/2999d77736881429116f9985d41a62bb89431e11/vllm_ascend/models/qwen4_exp/qsa.py)：`_gather_pcp_cache_rows_for_store` 收集本地 cache rows，并使用 `hidden_restore_idx` 恢复或保留 source-row 映射；调用点区分 raw/indexer 数据和 packed payload。不能把不同 payload 都按 D 宽度计费。
3. [Ascend `pcp_manager.py`](https://github.com/vllm-project/vllm-ascend/blob/2999d77736881429116f9985d41a62bb89431e11/vllm_ascend/worker/v2/pcp_manager.py)：PCP 上下文、位置/恢复索引及 hidden states 恢复。

本仓是符号教学骨干；新增小矩阵例子验证数学和位置关系，不运行真实 HCCL/NPU，也不是实测性能报告。新增源码入口按各链接固定版本阅读，不替换首页原快照。
