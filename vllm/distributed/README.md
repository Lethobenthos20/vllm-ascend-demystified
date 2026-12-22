# TP 的权重分片与激活通信

Status: current

[QKV、TP、PCP 彩色专题](../../docs/tp-pcp-qkv.md)完整解释下列调用的 shape。

| 教学入口 | 数学含义 | 通信 |
| --- | --- | --- |
| `ParallelState.column_linear` | QKV 投影按输出宽度分片 | 后续使用本地 head 时无需立即 gather |
| `ParallelState.row_linear` | O 权重按输入宽度分片，[T,A/p] × [A/p,D] | 普通 TP 对 [T,D] 部分和 AllReduce |
| `gather_sequence` / `reduce_sequence` | TP 组上的 SP token gather / 归约散发 | 不能误认为 PCP 组的 KV AllGather |

D 是 hidden size；数学 O 权重第二维为 D，PyTorch 转置存储后的第一维为 D。通信的是输出激活，不是 O 权重。

运行 `python -m examples.tp_pcp_communication` 查看小矩阵部分和与 payload。
