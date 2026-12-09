# 投机推理：策略、验证与变长预算

Status: current

代码从 [strategies.py](strategies.py) 的 `Speculator.propose` 读起。`GPUModelRunner.sample_tokens` 先验证当前草稿，再把 target 状态交给 speculator；EngineCore 将下一轮草稿送给 Scheduler。每种策略都汇合到同一 rejection sampler，不能绕过验证直接输出草稿。

| 策略 | 草稿来源与主要步骤 | 保留位置 |
|---|---|---|
| MTP | target 多路 hidden + token embedding，投影融合，经辅助层逐步生成 | `mtp.py` |
| DFlash | target 指定层特征→独立 draft context KV→anchor+mask block→并行草稿位置 | `strategies.py` |
| DSpark | target aux 层 mean-pool/main projection→并行 backbone/base logits→顺序 Markov head 修正和采样→词表映射 | `strategies.py` |
| ngram / suffix | 当前历史后缀匹配；suffix 还可用完成请求的有界 corpus | `strategies.py` |

DSpark/DFlash 需要匹配 target 的训练过的 draft checkpoint。本仓只保留接口与计算骨干，用固定 toy IDs/probs 表示草稿；它们不是 Qwen3.8 模型自动自带的功能，也没有添加其他模型家族代码。

## K、变长草稿、adaptive verification

`speculative_tokens` 是最大候选数。历史匹配可能自然返回短于 K 的草稿；adaptive verification 则在有完整候选的情况下决定本轮实际验证多少。两者不应混成同一个计数。

[adaptive.py](adaptive.py) 显式计算条件接受率的累积乘积（survival probability），在多个请求之间选择合法前缀长度，按 `期望有效输出 / step cost` 选预算。真实系统的 cost 来自启动 profile，confidence 来自训练头或在线校准器；本仓使用公开标注的教学 cost 曲线和固定 confidence，用小规模枚举表达预算原理。

固定 graph 容量仍可为最大 K，实际 query 长度和 accepted 长度单独更新。metadata、slots、KV 发布、GDN/PLE/indexer 回滚都用有效位置。代码用 Scheduler 送入的实际草稿长度表示有效 query；没有模拟设备端动态长度 kernel。

## 接受与回滚

随机验证按 `min(1,p(token)/q(token))` 接受；拒绝后从归一化 `max(p-q,0)` 采 correction；全接受时从 target 多出的一行分布采 bonus。Greedy 验证则逐位置比较 target argmax。原 computed 前进 `1+accepted_draft_count`；bonus/correction 自身还没有 KV，要到下一步才计算。

不能只裁 token 列表：递推模型还必须恢复接受位置对应的 conv/SSM 和其他状态，见 `worker/gpu/model_state.py`。同请求多批在途的 production AsyncScheduler 另需 device sampled IDs、placeholders 和 accepted length 对账，本仓异步演示仍限制每请求一批在途。

## 官方文档与源码

- [Ascend 投机指南](https://docs.vllm.ai/projects/ascend/zh-cn/latest/user_guide/feature_guide/speculative_decoding.html)
- [固定提交：Ascend 投机指南](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/docs/source/user_guide/feature_guide/speculative_decoding.md)
- [DSpark 上游骨干](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py)
- [DFlash 上游骨干](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py)
- [Adaptive verification 的要求与算法](https://github.com/vllm-project/vllm/blob/650396c3f6a5680ebe20f9eee1a154050ea76f19/docs/features/speculative_decoding/adaptive_verification.md)

该快照 adaptive verification 需要支持可变 query 长度的 attention backend 和完整 decode graph，不支持 PP/LoRA 组合。教学配置保留主要启动约束，不能由示例完成推断生产 checkpoint 可用。
