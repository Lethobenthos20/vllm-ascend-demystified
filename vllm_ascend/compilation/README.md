# vLLM CUDA Graph 与 Ascend 图路径

补充专题：[Qwen4 的 torch.compile、增强图、静态内核与 FULL_DECODE_ONLY](../../docs/qwen4-compile-graph.md)。该专题单独固定 2026-12-27 的源码，附真实源码阅读附件，回答为什么已有 Decode 捕图仍需要模型编译适配；不替换下文的原教学快照。

Status: current — 以根 README 的固定提交为准。

模式、capture descriptor、档位选择与 fallback 的通用策略在 `vllm/v1/worker/gpu/cudagraph_utils.py`；[acl_graph.py](acl_graph.py) 继承它，替换编译器和 runtime。名字沿用 `cudagraph_mode` 不意味着 Ascend 在调用 CUDA。

教学配置仍默认 `FULL_DECODE_ONLY`，便于先看清 prefill eager / decode FULL；固定快照的 Ascend 指南将一般默认策略描述为 `FULL_AND_PIECEWISE`。最终生效模式还要经过具体模型/backend 的兼容性调整，不能把教学默认当成上游默认。

| 层次 | vLLM CUDA 常见路径 | 本快照 Ascend 路径 |
|---|---|---|
| 模式策略 | NONE / PIECEWISE / FULL；decode/mixed 的组合策略 | 复用相同配置含义，按 Ascend backend 支持收窄 |
| 编译 | torch.compile 与平台编译 backend，CUDA 常见 Inductor 路径 | 自己的 compilation backend，`use_inductor=False` |
| FX 优化 | 上游编译、partition 和平台融合 | 支持硬件上 Npugraph_ex 做 FX 优化；此阶段 force_eager 是编译参数 |
| capture/replay | torch.cuda.CUDAGraph 及平台图池 | ACLGraph / torch.npu 图机制与参数更新 |
| PIECEWISE | 子图捕获；不支持的边界单独执行 | 每 piece 的优化与 ACL capture/replay；不是 FULL 的另一个名字 |
| 可选其他路径 | 随平台/版本变化 | XliteGraph 只用于指定模型/环境；static/super kernel 是相关优化层，不是第六种 runtime mode |

Npugraph_ex 不等于 ACLGraph：前者产生优化后的 callable，后者负责实际捕获与回放。`FULL_AND_PIECEWISE` 的编译走 piecewise 路径，但 uniform decode 可以使用 FULL。NONE 在该指南的默认图路径中关闭编译/捕获；不能泛化为所有 vLLM 自定义编译配置都不存在 compile。

Ascend runner 除通用 InputBatch 外，还调整 FIA query offsets、dummy zero-KV sequence、PCP 恢复与 graph attention 参数/workspace。padding token 不能写真实 KV 或进入 EPLB 统计。图输入、输出、metadata buffer 和 workspace 地址必须活到最后一次 replay；回收、weight offload、PD/HiSparse DMA 都要遵守事件顺序。

本仓只实现上述通用策略与 ACL 符号路径，未实现 XliteGraph、static/super kernel 的设备编译器；各类 capture/support 不可由 Python 示例通过推断。

- [官方 Ascend 图模式指南](https://docs.vllm.ai/projects/ascend/zh-cn/latest/user_guide/feature_guide/graph_mode.html)
- [固定提交指南](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/docs/source/user_guide/feature_guide/graph_mode.md)
- [Ascend MRV2 graph mixin/manager](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/worker/v2/aclgraph_utils.py)

## 跨层案例 · 调度如何影响图重放

[PR #26599 教学示例](../core/README.md)沿用本目录的 ACLGraphManager。先对照 125 行混合宽度与 128 行等宽，再看 DP 协调后的模式。修复位置在请求调度阶段，图管理器本身保持不变。
