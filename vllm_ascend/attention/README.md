# Flash Attention 与批次不变性

Status: current

[flash_attention.py](flash_attention.py) 的 `flash_attention_row` 显式写了分 tile 在线 softmax：更新 running max，重缩放旧分母/分子，再加入新 tile 的贡献，最后归一化。无需物化完整 attention 矩阵。输入 keys 应已按 query 的因果/可见范围筛选；这份单行 CPU 公式不实现 paged-kernel 地址计算。

`FlashAttentionBackend` 显示模型 Attention→后端→FA3 算子的接口。该固定 Ascend FA3 指南只支持 eager/PIECEWISE，full ACL capture 不可用，RoPE 在 attention 外完成。Qwen3.8 的 indexed 稀疏层继续使用自己的模型路径，不能拿 FA3 替换后宣称等价；`framework_features flash` 因而是独立机制示例。

批次不变性见 `vllm_ascend/batch_invariant.py`：除每请求 RNG 外，还需要与 batch 大小/顺序无关的 tiling、规约顺序、通信与确定性算子。`EngineCore → SymbolicBackend.emit → BatchInvariantPolicy.select` 将支持表达的节点切到稳定算子语义；其余节点不被自动宣称稳定。没有 NPU 数值执行，不能用轨迹或 toy token 相同作为实际 bitwise invariance 的证据。

- [Flash Attention 官方指南](https://docs.vllm.ai/projects/ascend/zh-cn/latest/user_guide/feature_guide/flash_attention.html)
- [固定 FA3 限制](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/docs/source/user_guide/feature_guide/flash_attention.md)
- [批次不变性官方指南](https://docs.vllm.ai/projects/ascend/zh-cn/latest/user_guide/feature_guide/batch_invariance.html)
- [固定算子分派实现](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/batch_invariant.py)
