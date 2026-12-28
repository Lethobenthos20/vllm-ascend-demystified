# Qwen4：模型编译、增强图、静态内核与 Decode 图回放

Status: dated — 2026-12-28，按下列固定源码解释；不把参数声明当作设备执行证据。

## 先回答最容易混淆的问题

**`FULL_DECODE_ONLY` 决定捕获、回放哪些执行；`torch.compile` 及其后端决定怎样处理模型计算图。两者有关联，但不是同一个开关。**

没有 PR #28749，Qwen4 也可以捕获原有 Decode 执行序列并回放。该 PR 补齐 backbone 的编译注册，以及 PLE、QSA 的编译兼容性；原有 Decode 图模式仍负责捕获与回放。

| 项目 | 控制什么 | 不能单独证明什么 |
|---|---|---|
| `FULL_DECODE_ONLY` | 对满足运行条件的 uniform Decode 使用完整图捕获与回放；其他批次按调度和后端能力处理 | 模型已进入 Dynamo/FX 编译、静态内核已执行 |
| `support_torch_compile` | 声明模型支持 vLLM 的编译包装及动态输入维度 | 每个算子都被优化，或任意输入都能无回退执行 |
| `enable_npugraph_ex` | 在 AscendCompiler 中选择增强图编译后端 | 仅有配置日志不能证明模型抵达该后端 |
| `enable_static_kernel` | 为支持的算子、形状启用静态内核优化；接入点取决于 GraphEx 是否开启 | 所有算子都变成静态内核，或性能必然提高 |

## 两个优化都需要模型编译吗？

**GraphEx 的模型图后端需要模型进入编译流程；static kernel 在这个版本有两种接入方式，不能一概说它必须依赖模型的 `support_torch_compile` 注册。**

本次实验同时开启两个选项，使用下面的模型编译路径：

1. `AscendCompiler.compile()` 收到 FX 图。
2. `enable_npugraph_ex=true` 时进入 `npugraph_ex_compile()`；否则走 `fusion_pass_compile()`。
3. 增强图后端配置中，`enable_static_kernel=true` 才设置 `static_kernel_compile=True`，旧后端接口使用对应的嵌套配置。
4. `initialize_cache()` 只有在 **GraphEx 与 static 同时开启**时才初始化该静态内核运行时。

因此，GraphEx 可以开启而 static 关闭。两个选项同时开启时，不能仅凭捕图完成就断定模型编译及静态优化生效。

**另一路径是 `enable_npugraph_ex=false`、`enable_static_kernel=true`：** `NPUWorker._make_model_runner()` 使用 `capture=True` 初始化静态内核运行时，图管理器的 `_warmup_for_capture()` 调用 `prepare_static_kernels()`，由 `compile_static_kernel()` 在预热执行期间收集并编译算子，再继续捕图。这条路径不以 backbone 的 Dynamo/FX 编译入口为前提，仍然会发生算子编译，并且有 PP=1、隔离安装能力和投机并行配置等限制。它不是“不开 GraphEx 就静态优化无效”。

| 模型进入编译 | GraphEx | Static | 这个版本的接入含义 |
|---|---|---|---|
| 否 | true | 任意 | 这些配置不足以证明模型编译后端执行；独立的图捕获仍可能成功 |
| 不要求 | false | true | 支持条件满足时，在图预热阶段收集、编译静态内核 |
| 是 | false | false | 使用其他 Ascend FX 融合编译路径 |
| 是 | true | false | 增强图后端，无该静态内核优化 |
| 是 | true | true | 增强图后端，并尝试支持范围内的静态内核优化 |
| 是 | false | true | 模型走其他 Ascend FX 路径，静态内核通过图预热入口接入 |

硬件能力不支持时，配置层还可能主动关闭相关选项。最终应核对生效配置和运行路径，不能只看原始命令行。

## 编译究竟为了什么？

模型 Python 代码先被追踪为 FX 计算图，后端据此进行适用的图变换、形状专门化及内核选择，减少重复的运行时准备工作。不同后端的具体融合、生成、缓存能力不同，不能把所有收益统称为“所有算子融合”。

静态内核利用已知或受限的形状信息，对支持的算子进行专门化。当前实现会根据图捕获档位、Decode 查询宽度及模型配置计算相关形状范围；**示例中的 `[1,2,4]` 是实验档位，不应写成模型代码的特判条件**。

编译结果可能混合优化后的内核、原有算子和自定义算子。Python 自定义算子边界能使追踪继续，但也可能隐藏内部计算，不能据此声称边界内部被编译器融合。

## 编译与图捕获、回放有什么区别？

- **编译处理“怎么算”**：接收计算图，生成或组织优化后的执行 callable。
- **捕获处理“把哪段执行录下来”**：记录设备执行及其依赖、缓冲区等；要求满足该图路径的运行约束。
- **回放处理“怎样重复执行”**：复用记录好的序列，减少 CPU 逐算子准备和下发开销。

```mermaid
flowchart TD
    A[模型 Python 与动态维度注册] --> B[Dynamo / FX 计算图]
    B --> C{enable_npugraph_ex}
    C -->|true| D[增强图编译后端]
    C -->|false| E[其他 Ascend FX 融合路径]
    D --> F{enable_static_kernel}
    F -->|true| G[支持算子与形状的静态内核优化]
    F -->|false| H[不启用该静态内核优化]
    G --> I[预热执行]
    H --> I
    E --> I
    I --> J[按 FULL_DECODE_ONLY 等模式捕获]
    J --> K[正式请求选择图并回放]
    L[未进入模型编译的原有执行] --> M{GraphEx 关闭且 Static 开启?}
    M -->|是且支持条件满足| N[预热时收集并编译静态内核]
    N --> J
    M -->|否| J
```

这张图描述两层职责，不表示所有后端都严格只有一次预热、一次编译或一次捕获。实际启动可能为多个形状、层或图分段反复准备。

## 为什么模型启动时还要编译？

启动准备通常包含权重加载、执行预热、编译或缓存加载以及图捕获。开启相关优化后，把部分成本放在启动阶段，是为了让后续大量 Decode 步骤复用结果。

这与“重新编译 vLLM 环境”不同：前者是模型运行时的计算图/内核准备，后者是安装阶段构建 C++/Ascend 扩展。复用预编译容器不代表模型启动时完全不发生编译。

后端配置中的 `force_eager=True` 用于图捕获前的 FX 执行安排，**不能直接解释成整个模型强制 eager、增强图被关闭**。

## “回放静态编译后的算子，所以性能更好”是否正确？

可以作为条件化理解：**模型确实进入编译路径、支持的算子与形状命中优化后，Decode 捕获的执行序列可以包含优化后的内核，后续回放复用它们。**

但不是所有算子都会静态化，也不保证一定更快。收益受覆盖范围、请求形状、编译边界、内存与通信开销影响；启动耗时、缓存、数值正确性同样需要验证。不能把某次包含其他模型优化的历史收益全归因于这个 PR。

## PR #28749 补齐的适配

1. backbone 使用 `support_torch_compile` 注册动态 token 维度，包括 input ids、位置、流水线中间张量和输入 embedding。
2. 追踪期间将 PLE 短卷积包装成模型内自定义算子：执行时从 forward context 查找层，声明 residual 的原地更新；eager 调用保留原实现。
3. QSA 使用请求运行期的自定义算子边界，避免追踪时缺少 attention metadata 导致 BF16 注意力被替换为 profiling 的清零分支。

该封装处理原实现中 NPU 格式选项及请求状态不适合直接由 Dynamo 追踪的问题。它不根据某个测试并发、输入长度或捕图档位决定是否正确执行。

### 为什么 cpu_offload 开启时曾经计算错误？

定位到的根因是请求元数据被错误地固定在追踪阶段，并非已证明 CPU offload 算子本身计算错误。BF16 路径未进入已有的共享量化自定义算子边界，Dynamo 直接追踪 QSA Python 实现；启动 profiling 时 attention metadata 为空，输出与 gate 清零的分支被固化到 FX 图，真实请求的注意力计算没有保留下来。同一问题在 offload 开启和关闭时均复现，单独关闭 static kernel 也未消除。

修复在运行时从 forward context 解析真实层，再执行原 QSA 实现；fake 实现只提供输出形状。投影、注意力数学与缓存处理保持原实现。自定义算子内部不会因此自动获得 FX 融合，正确性边界与性能覆盖范围需要分别判断。

候选 `4bb79571d844dcab31a8389c7ba8f0773f81700c` 的实际验证包括 27 项 CPU 测试，以及 CPU offload 开启、GraphEx/static 开启时的 9 项设备功能检查。修复后的 FX 图保留 QSA 自定义算子，避免上述清零分支。这些证据不能替代完整 GPQA 精度或正式性能结论。

### 配置组合仍需核对有效值

模型编译与捕图在职责上不同，但具体实现可能限制组合。例如本次验证版本中，空捕图档位使图模式解析为 NONE，Ascend 随后关闭相应编译/GraphEx 路径；因此不能用该配置声称完成了“仅编译、不捕图”的隔离实验。应检查解析后的最终配置和实际后端，而非仅比较传入的 JSON。

## 如何证明真正生效

应分层保存证据：

1. 最终生效配置，而不只是脚本中有 `true`。
2. 模型实际进入 `AscendCompiler` 和增强图后端的日志或可复核调用证据。
3. 静态内核初始化、编译/加载与适用形状的证据；安装包加载成功不等于所有正式请求都执行了静态内核。
4. Decode 捕图、正式图回放及无意外回退的证据。
5. 固定输入的 eager/图模式正确性、独立性能对照和完整任务精度。

为单独比较 GraphEx + static，可明确设置 `enable_super_kernel=false`：当前配置兼容逻辑可能在未显式指定 super 时继承 static 的值，避免把 super 的影响一并算入。

## 本次固定版本的性能对照

2026-12-28 的对照使用 main `275cb8061fe63246a08d715643f41101d5c65094` 加候选 `4bb79571d844dcab31a8389c7ba8f0773f81700c`，搭配 verified vLLM `15ed2a49b51113cbb94e5f10b1c2ad35ef31a034`。两侧均使用同一候选代码，只改变 D 的编译模式、GraphEx 和 static 开关。

配置为 A3、BF16、CPU PLE offload、Prefix Cache，无投机解码；P 和 D 各为 TP2/DP1、启用 EP，使用 MooncakeConnectorV2。P 保持关闭模型编译，D 对照为编译模式 0 与模式 3；两者均保留 `FULL_DECODE_ONLY`、捕图上限 4、档位 1/2/4，Super Kernel 关闭。

每个窗口使用 100 条固定 15000-token 输入，公共前缀 2100 token，并发 4、RR=0。纯 P 输出 1 token，PD 输出 500 token。排除预热后，按 A1/B1/B2/A2 执行，每状态两轮；800 条正式请求全部成功，未剔除离群值。下表为两轮汇总值的均值，P90 是两个窗口 P90 的均值。

| 指标 | D 关闭编译特性 | D 开启 GraphEx + Static | 变化 |
|---|---:|---:|---:|
| 纯 P 平均 TTFT（ms） | 3031.00 | 3024.00 | −0.23% |
| PD 平均 TTFT（ms） | 1266.10 | 1258.35 | −0.61% |
| PD TPOT 均值（ms） | 17.60 | **15.80** | **−10.23%** |
| PD TPOT P90（ms） | 17.80 | **16.10** | **−9.55%** |
| PD 输出吞吐（token/s） | 197.56 | **216.32** | **+9.50%** |

P 侧的小幅差异不归因为该编译特性的优化；不同输出长度的纯 P 与 PD 测试也不能相减推算传输耗时。两轮间各指标最大 CV 低于 0.4%，但这不代表所有负载都有相同收益。CANN 9.3.0.P250 下静态内核覆盖是部分的，TextGatedResidual 的部分变体仍回退，不能声称全部算子静态化。精度采用下述完整任务评测，性能结果本身不足以判断精度。

完整条件与各项指标见 [PR #28749 性能表](https://github.com/vllm-project/vllm-ascend/pull/28749)。

## 同一候选的 GPQA Diamond 精度

同一固定候选完成 AISBench 全量 **198 题，173 题正确，正式精度 87.37%**，达到本次大于 86% 的目标。正式 JSON/CSV 与独立使用原后处理、评估器核算的分数一致；198 条输入提示词均与准备的数据逐字一致，全部请求成功，没有剔除样本。

服务保持 BF16、CPU PLE offload、Prefix Cache，无投机解码；P 为 TP2/DP1、关闭模型编译，D 为 TP2/DP1、开启 GraphEx 与 Static Kernel。运行前后源码、原生库和进程身份一致。

生成参数为思考模式开启、`reasoning_effort="xhigh"`、`preserve_thinking=true`、最大输出 140000、并发 4、流式请求、seed 20261219；temperature 1.0、top-p 0.95、top-k 20、min-p 0.0、repetition penalty 1.0、presence penalty 0.0。该服务的流式请求显式设置 `skip_special_tokens=false`，让思考结束控制 token 到达解析器；过滤该 token 可能把最终回答继续归入思考段。此处修正的是请求解析配置，采样分布与原 `extract_non_reasoning_content`、`GPQA_Simple_Eval_postprocess`、`GPQAEvaluator` 均未改动。

请求结束原因核验为 **197 条正常停止、1 条达到 140000 输出上限、零错误或中止**。达到上限的记录仍有可提取的正确答案，计入 198 题分母；没有空最终回答或答案提取失败。完整精度与上述性能结果已写入 [PR #28749](https://github.com/vllm-project/vllm-ascend/pull/28749)。

## 源码版本与阅读入口

- vLLM-Ascend main：[`86f638ed2`](https://github.com/vllm-project/vllm-ascend/commit/86f638ed2)。
- verified vLLM：[`a2bf3a188a584643c9e5ef558afa33badbae3959`](https://github.com/vllm-project/vllm/commit/a2bf3a188a584643c9e5ef558afa33badbae3959)。
- Qwen4 适配：[PR #28749](https://github.com/vllm-project/vllm-ascend/pull/28749)，原始候选 `b7ac44b5f`；本页原理说明不等于该 PR 的设备验证结论。
- [AscendCompiler 与后端选项](https://github.com/vllm-project/vllm-ascend/blob/86f638ed2/vllm_ascend/compilation/compiler_interface.py)：`compile()`、`initialize_cache()`、`_configure_backend()`。
- [配置和硬件降级](https://github.com/vllm-project/vllm-ascend/blob/86f638ed2/vllm_ascend/ascend_config.py)：`AscendCompilationConfig`。
- [图预热静态内核入口](https://github.com/vllm-project/vllm-ascend/blob/86f638ed2/vllm_ascend/worker/worker.py#L676)、[预热分支](https://github.com/vllm-project/vllm-ascend/blob/86f638ed2/vllm_ascend/worker/v2/aclgraph_utils.py#L73)及[静态内核运行时](https://github.com/vllm-project/vllm-ascend/blob/86f638ed2/vllm_ascend/compilation/static_kernel.py)。
- [实际源码快照及来源清单](../references/qwen4-compile/README.md)。这些是阅读材料，独立于本仓无需 NPU 的符号教学引擎。
- [当前候选的完整适配补丁](../references/qwen4-compile/pr28749-current/integration.patch)，含 backbone、PLE、QSA、对应回归测试和发布说明；固定基线与校验值见附件清单。
