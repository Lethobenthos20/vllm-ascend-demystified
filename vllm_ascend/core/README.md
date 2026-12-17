# RecomputeScheduler：Mamba 对齐后，MTP 占位还能恢复吗？

Status: dated — 2026-12-17，案例取自 [vLLM-Ascend PR #26599](https://github.com/vllm-project/vllm-ascend/pull/26599)，源码固定到 `762912ae4`。本例不改变根目录的参考快照。

先读 [vLLM 的状态停点与等宽判断](../../vllm/v1/core/sched/README.md#mtp-tail)，再从仓库根目录运行：

```bash
python -m examples.mtp_tail
```

[示例](../../examples/mtp_tail.py)调用[教学调度器](recompute_scheduler.py)、[ACLGraphManager](../compilation/acl_graph.py) 和 [DP 描述符协调](../../vllm/v1/worker/gpu/cudagraph_utils.py)。假定 D 端首次接入请求、已满足 Decode 资格且有匹配图档位。采用固定 MTP3、块长 512、FULL_DECODE_ONLY。下表行数只计发生变化的 DP，模式是四个 DP 协调后的结果。

| 实际提示长度 | 对齐前 → 后 | 旧逻辑行数 / 模式 | 修复后行数 / 模式 |
|---:|---:|---|---|
| 131069 | 4 → 4 | 128 / FULL | 128 / FULL |
| 131070 | 4 → 3 | 125 / NONE | 128 / FULL |
| 131071 | 4 → 2 | 125 / NONE | 128 / FULL |
| 131072 | 4 → 1 | 125 / NONE | 128 / FULL |
| 131124 | 4 → 4 | 128 / FULL | 128 / FULL |

## 三个数如何定位裁剪来源

[准入阶段](https://github.com/vllm-project/vllm-ascend/blob/762912ae49fe4e852910931d49346658efa50a73/vllm_ascend/core/recompute_scheduler.py#L735-L794)已检查固定投机宽度、只剩一个真实 token、此前未调度 Prefill、模型长度和本步预算。教学示例从准入后开始。普通块对齐只看位置，无法区分真实提示和无效占位。旧逻辑遇到不完整验证窗口就撤销所有占位，因而裁后 2 行、3 行也都会变为 1 行。

[修复分支](https://github.com/vllm-project/vllm-ascend/blob/762912ae49fe4e852910931d49346658efa50a73/vllm_ascend/core/recompute_scheduler.py#L795-L822)在对齐前保存宽度。下式只在已补齐且宽度变化、裁后仍有工作时求值。

```python
only_mamba_clipped = num_new_tokens < tokens_before_split == padded_num_tokens
```

| 裁后 < 裁前 == 目标 | 如何处理 |
|---|---|
| `1 < 4 == 4` | 只有对齐裁掉了占位，继续检查能否恢复。 |
| `1 < 2 == 4` | 显式阈值已先把宽度限到 2，不能借恢复越过限制。 |
| `4 < 4 == 4` | 没有发生裁剪，原分支直接保留 4 行。 |

即使第一行成立，还要求已有计算前缀、尚未生成输出、没有 Encoder 输入，且提示末尾没有必须保存的共享前缀检查点。恢复后[写入三个 −1](https://github.com/vllm-project/vllm-ascend/blob/762912ae49fe4e852910931d49346658efa50a73/vllm_ascend/core/recompute_scheduler.py#L1014-L1016)，仅表示验证占位，不能据此推进三个有效状态。教学函数用 `shared_boundary=0` 表示无共享停点，不模拟实际状态写回。

## 从单请求到整组

```text
新请求尾部       受影响的 DP         共享图选择（本例）
撤销占位         31 × 4 + 1 = 125    宽度混合 → NONE → 整组 Eager
保留占位         32 × 4     = 128    宽度一致 → 匹配 FULL → 整组重放
```

[DP 同步代码](https://github.com/vllm-project/vllm/blob/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71/vllm/v1/worker/gpu/dp_utils.py#L68-L114)交换行数、图模式和统一宽度等元数据。[共享图匹配](https://github.com/vllm-project/vllm/blob/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71/vllm/v1/worker/gpu/dp_utils.py#L186-L224)仍可能因其他 rank 投 NONE 或没有合适图档位回退。修复消除了这一种退图原因，不能保证任意批次都走 FULL。

## 如何核验

- [PR 差异](https://github.com/vllm-project/vllm-ascend/pull/26599/files) · [上游参数化 UT](https://github.com/vllm-project/vllm-ascend/blob/762912ae49fe4e852910931d49346658efa50a73/tests/ut/core/test_mamba_split_scheduler.py#L243-L293)。示例额外断言阈值、共享检查点、Encoder 输入和关闭对齐的行为。
- [调试问答、八卡证据与六组 AISBench 对照](https://github.com/Lethobenthos20/vllm-ascend-launch-configs/blob/main/documents/调度/GDN状态与前缀缓存-Mamba块对齐为何导致MTP解码退图.md)。PR 报告的四组独立采集里，实际长度 16384、131070、131071、131072 的主模型 Eager 完整步数均从每 rank 6 步降到 0 步。上表来自教学程序，不计时，也不复现设备性能。
- 区分命令行输入长度与服务实际收到的长度。原实验模板增加 52 个 token，设置 131072 得到 131124，属于未跨块对照。常规长度未观察到稳定吞吐提升。
