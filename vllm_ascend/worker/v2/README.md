# PCP 的 token 分配与恢复

Status: current

[QKV、TP、PCP 彩色专题](../../../docs/tp-pcp-qkv.md)展示 token、QKV、位置与通信的对应关系。

- `PCPManager.partition`：按 token 分配 prefill 工作，保留全局位置、slot 和恢复映射。交错 X 的本地 QKV 仍对应原始 token。
- Attention 内的“本地 Q＋KV gather”按 query 分摊计算：本地 Q 不参加该 KV AllGather。教学骨干不在 `partition` 中模拟真实 KV 通信。
- `PCPManager.restore`：恢复采样所需的 hidden 顺序；这类激活宽度为 D，与 K/V 投影宽度 B 是不同计量对象。

运行 `python -m examples.tp_pcp_communication` 核对投影/恢复及 causal 可见位置；图中的奇偶分配用于解释身份映射，真实前后配对分块不必采用相同编号规则。
