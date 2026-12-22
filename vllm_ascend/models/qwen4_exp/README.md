# 唯一模型与 PLE 存储

Status: current

并行维度补充：[QKV → Attention → O 投影与 TP/PCP 通信](../../../docs/tp-pcp-qkv.md)。对应教学入口是上游骨干的 `common/qsa.py`、`ParallelState` 和 Ascend 的 `PCPManager`；示例区分本地 Q 与收集的 KV。

QSA、GDN、HC 和 Union GBSA 是模型内部组件/内核选路，保留在代码里解释模型 forward，**不列为框架级特性**。模型主入口是 `vllm/models/qwen4_exp/amd/model.py`。

## PLE Offload 与共享 Qwen PLE 表

[ple_embedding.py](ple_embedding.py) 的 `PLETable.lookup` 有三条路径：NPU resident table；本进程 Host table 中选行并 H2D；独立 owner 的共享不可变 BF16 table 中选行并取回。它们只改变大表权重存储，不改变每请求的 ngram context、短卷积状态、TP/DP 规约、Prefix/KV 管理。

共享 owner 只持有一份表，consumer 启动时 attach 并记录 table identity/generation。lookup 按本 rank 的词表范围过滤 IDs、获取选中行、复制成局部结果、等待最后使用事件再允许回收租约。owner 重启后的 generation 变化不能被旧 consumer 静默忽略。教学代码标注这些依赖，不实现真正 BM/HIXL reader。

固定快照的共享 Qwen PLE 适用于单个不可变 BF16 PLE 层；A3 用 MemFabric BM，A2/A5 用 HIXL。MRV2、shutdown timeout、checkpoint identity、Host 容量和传输库都要匹配。HIXL 路径有 ETP=TP、PCP=DCP=1 等要求；指南不承诺 sleep、speculative、DBO、elastic EP 叠加。本仓采用保守启动校验，也没有 owner failover。

示例：`python -m examples.framework_features ple-offload`、`shared-ple`。普通 `basic` 默认也走 Host PLE 行选取路径。

- [共享 Qwen PLE 表指南](https://docs.vllm.ai/projects/ascend/zh-cn/latest/user_guide/feature_guide/qwen_shared_ple.html)
- [固定提交指南](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/docs/source/user_guide/feature_guide/qwen_shared_ple.md)
- [上游 Host/共享 lookup](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/models/qwen4_exp/ple_embedding.py)

## GDN 状态与 MTP 验证行

GDN 运行状态和可复用的前缀快照有不同生命周期。参见 [vLLM 状态停点](../../../vllm/v1/core/sched/README.md#mtp-tail) 和 [Ascend 调度案例](../../core/README.md)。这条路径按 MambaSpec 和前缀缓存配置启用，不依赖 Qwen 模型名。
