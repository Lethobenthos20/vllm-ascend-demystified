# 并行与细粒度 TP

Status: current

普通 TP/PP/DP/EP/SP/PCP/DCP 的组和计算边界见 `vllm/distributed/parallel_state.py` 及总 README。细粒度 TP（Fine-grained TP）是为不同子模块使用不同 TP 组，用户所写的 fine-trained TP 在这里按该能力组织。

[finegrained_tp.py](finegrained_tp.py) 沿 DP 轴对 embedding、LM head 分组，并与普通 TP 形成二维词表 shard。Embedding：pad 固定容量→fine-group all_gather→本地 vocab lookup→reduce_scatter→普通 TP 规约。LM head：pad logits 行→all_gather→vocab-shard GEMM→all_to_all 给请求 owner→trim→普通 TP gather。idle rank 也必须参与，不能按本 rank 是否有请求随意跳过 collective。

o_proj/MLP 等路径另有 decode-only 条件。`decode_component` 显示 gather/GEMM/reduce_scatter，要求 graph-dispatched PD decode、TP=PP=PCP=1 和一致 token counts。独立示例 `fine-tp-components` 展开这一机制，不把其他模型专用 QKV/GProj 切分塞进 Qwen 模型。真实实现还包括 recompute scheduler、各模块不同 capacity、硬件/量化条件。

- [官方 Fine-grained TP](https://docs.vllm.ai/projects/ascend/zh-cn/latest/user_guide/feature_guide/Fine_grained_TP.html)
- [固定提交的完整前提](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/docs/source/user_guide/feature_guide/Fine_grained_TP.md)
- [上游分组](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/distributed/parallel_state.py)
