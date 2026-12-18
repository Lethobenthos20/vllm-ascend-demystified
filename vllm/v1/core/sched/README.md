# Scheduler：从 token 进度读懂一轮调度

Status: current — 学习笔记核对于 2026-12-13；以下生产代码说明固定对应 vLLM `9d86a6a39254f81fc16a0d45b6c1c4c6162f9d27`。

本仓是符号教学实现，参考快照见根 README，不能将这里引用的生产字段、行号和配置直接套到教学代码上。生产源码入口：[scheduler.py](https://github.com/vllm-project/vllm/blob/9d86a6a39254f81fc16a0d45b6c1c4c6162f9d27/vllm/v1/core/sched/scheduler.py)；本仓对应骨干：[scheduler.py](scheduler.py)、[Request](../../request.py)、[EngineCore](../../engine/core.py)。

## 先定位职责

一次请求是一次生成任务：prompt、生成参数、输出 token 和执行状态都属于同一个请求；每生成一个 token 不会新建请求。

`Scheduler` 决定本轮算谁、算多少、分配哪些缓存；Executor / Worker / Model Runner 执行模型。主链路是：

```text
add_request → schedule → Executor / Worker / Model Runner
                  ↑                     ↓
                  └── update_from_output
```

生产入口为：

```python
def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
```

它既包含主要循环和策略，也调用 `self._preempt_request()` 等内部方法，以及 `self.kv_cache_manager.allocate_slots()` 等组件方法。返回的 `SchedulerOutput` 是计算计划，不是模型生成结果。

建议按 `add_request → schedule → update_from_output → 抢占与释放` 阅读。本仓简化为 `add_request / schedule / update_from_output / preempt`。

## 两个 token 数为什么要“追上”

生产调度器用统一的 token 进度描述 prefill、decode 和 draft 验证，而不是把整个调度过程分成互斥的两个阶段；代码仍会判断是否为 prefill，并应用相应策略。

```python
num_tokens_with_spec = (
    len(prompt_token_ids)
    + len(output_token_ids)
    + len(spec_token_ids)
)
```

| 字段 | 含义 |
|---|---|
| `prompt_token_ids` | prompt 的 token ID 列表，`len(...)` 才是数量 |
| `num_tokens_with_spec` | 当前确认序列加上候选 draft 的长度；draft 尚未保证被接受 |
| `num_computed_tokens` | 调度器记录的计算进度；同步、结果已提交时可理解为已算位置，异步时还要结合在途任务和 placeholder 理解 |

请求并非“只维护这两个字段”；这两个数是理解 token 需求的主线。缓存复用、抢占、推测接受/拒绝和异步预留都会影响实际状态。

以普通同步、无推测解码为例：

| 时刻 | 已有 token | 已算位置 | 下一步 |
|---|---|---:|---|
| 初始 | 我、喜欢、吃 | 0 | 计算 3 个 prompt token |
| prefill 计算并采样后 | 我、喜欢、吃、苹果 | 3 | 将“苹果”作为输入计算 |
| 下一轮计算并采样后 | 我、喜欢、吃、苹果、。 | 4 | 将“。”作为输入计算，或按停止条件结束 |

“苹果”被预测出 ID，不表示它自身已经经过前向计算。计算它才能继续预测下一个 token。因此“追上”是处理本轮开始时已有但尚未计算的 token；分配计算额度本身不会增加序列长度，采样才可能增加。生成期间通常留下一个新采样 token 待下一轮处理，不要求两个数永久相等。

在恰好完成 prompt 计算时，已算位置可等于 prompt 长度；decode 推进后可超过它。异步、推测解码和缓存路径不能机械套用“永远差 1”。教学版用 `computed`、`reserved`、`tokens`、`draft` 表达这些区别：

```python
demand = len(tokens) + len(draft) - computed - reserved
```

统一进度模型可表达 chunked prefill、prefix caching 和 speculative decoding；源码注释还将 jump decoding 列为未来优化方向，并非此处已实现的功能承诺。

## 每轮初始化的列表与字典

以下都是生产 `schedule()` 的局部记录，每轮重新创建。

| 变量 | 记录内容 |
|---|---|
| `scheduled_new_reqs` | 本轮首次安排执行的新请求 |
| `scheduled_running_reqs` | 已在运行，本轮继续安排执行的请求 |
| `preempted_reqs` | 本轮被抢占的请求，例如 KV 容量不足而暂停、重新排队 |
| `req_to_new_blocks: dict[str, KVCacheBlocks]` | 请求 ID → 本轮新分配的 KV blocks，不是请求全部已有缓存 |
| `num_scheduled_tokens: dict[str, int]` | 请求 ID → 本轮安排计算的 token 数，不是本轮生成输出数 |

例如 A 继续 decode，B 首次处理 32 个 prompt token，C 被抢占：A 属于 running 列表，B 属于 new 列表，C 属于 preempted 列表；token 数可以是 `{"A": 1, "B": 32}`。恢复被抢占请求还有专门的 resumed 路径，不能把所有从 waiting 进入运行的请求都理解为首次新请求。

## 计算预算与 draft 预留

```python
token_budget = self.max_num_scheduled_tokens
spec = self.vllm_config.speculative_config
draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
input_budget = self.scheduler_config.max_num_batched_tokens
```

| 变量 | 作用 |
|---|---|
| `token_budget` | 本轮可安排的计算 token 总额度，可被暂停、PP microbatch 等策略收窄 |
| `spec` | 推测解码配置；没有配置时为 `None` |
| `draft_slots` | 每个被调度请求为 drafting 预留的最大新增槽位数量，不是已经生成的 draft 数量 |
| `input_budget` | 整个 batch 的输入容量剩余额度，初始值来自 `max_num_batched_tokens` |

两种预算不能简单视为同义变量。该提交会用 `min(num_new_tokens, token_budget, input_budget - draft_slots)` 限制请求，并在安排后扣除 `input_budget -= num_new_tokens + draft_slots`。预留空间会参与输入容量和后续缓存分配相关约束；不能仅理解为“额外 KV 空间”。

```python
if input_budget <= draft_slots:
    break
```

表示扣除 draft 预留后，连 1 个计算 token 都无法再安排，结束当前循环；不是退出整个 `schedule()`。例如剩余输入容量 4、draft 预留 4，就不能继续。无推测配置时相当于检查剩余容量是否为 0。

## PP、DP 和长 prefill 限制

```python
if self.pp_microbatch_cap is not None and token_budget > 0:
    token_budget = self.pp_microbatch_cap.apply(token_budget)
```

`pp_microbatch_cap` 是生产 `pp_utils.py` 中的 `PPMicrobatchCap` 对象。它根据剩余 prefill、PP stage 数和 decode 需求计算上限，让可拆分的 prefill 分多个批次进入流水线。近似公式为：

```text
min(原预算, max(最小额度, prefill lookahead, ceil(prefill 积压 / PP 数)) + decode 需求)
```

功能未启用时对象为 `None`；没有 prefill 可拆分时保持原预算。`apply()` 只改额度，不决定具体选谁。本仓教学版用 `chunk_size` 展示拆分，不完整复刻生产 PP 自适应策略。

`hold = self.prefill_hold` 只是取出 DP prefill 暂缓控制对象。后续条件决定是否暂缓：

```python
defer_prefills = (
    hold.hold if hold is not None
    else throttle_prefills and not self.prefill_capacity_bound
) and any(not r.is_prefill_chunk for r in self.running)
```

有控制对象就用其决策，否则结合限流和容量条件判断；还要求运行队列里存在非 prefill 请求（通常为 decode），使本轮暂缓 prefill 后仍有其他工作可做。

```python
num_running, num_waiting = self.get_request_counts()
long_prefill_token_threshold = self._effective_long_prefill_threshold(
    num_running + num_waiting
)
```

长 prompt 的单请求额度避免它耗尽本轮预算。未开启 chunked prefill 或只有一个请求时返回 0，表示不施加此项额外限制；多个请求时使用配置阈值，自适应模式还会考虑输入容量的公平份额。即使取消此限制，仍受总预算、上下文长度和 KV 容量限制。

## Encoder、推测解码及每轮状态

| 变量 / 调用 | 含义 |
|---|---|
| `scheduled_encoder_inputs` | 请求 ID → 本轮安排的 encoder 输入索引，例如图片或音频对应的输入 |
| `running_encoder_evictions` | 请求 ID → 本轮 encoder 调度相关的缓存淘汰记录，条目包含媒体标识和大小信息 |
| `num_scheduled_encoder_inputs` | 本轮安排的 encoder 输入条目数，初始为 0；不是 encoder token 数 |
| `encoder_compute_budget` | 本轮 encoder 输入 token 的计算预算 |
| `scheduled_spec_decode_tokens` | 请求 ID → 本轮参与验证的 draft token ID |
| `drafts_needed = not self.can_skip_drafts` | 初始化是否需要后续 draft；之后还会根据本轮请求更新，即使该请求后来被抢占也可能保留标记 |
| `prefill_scheduled = False` | 初始化“本轮是否安排了 prefill”标志 |
| `has_sync_kv_loads = False` | 初始化“是否存在同步 connector KV 加载”标志 |
| `scheduled_timestamp = time.monotonic()` | 保存单调时钟时间，用于记录调度时刻和耗时 |
| `self.kv_cache_manager.new_step_starts()` | 通知 KV 管理器进入新一轮，维护其每轮内部状态 |

Encoder cache 保存编码后的媒体特征，KV cache 保存注意力 Key/Value；二者预算与回收不能混为一谈。

## 运行请求为何本轮被跳过

以下三个分支都会 `req_index += 1; continue`：移向下一个请求，当前请求仍保留，不是取消请求。

| 条件 | 跳过原因 |
|---|---|
| `self._needs_no_more_steps(request)` | 异步在途工作已足以达到输出上限，不必再安排多余计算；避免为凑上限切成不完整 draft，影响 uniform decode 优化 |
| `self.current_step < request.next_decode_eligible_step` | PP + async 下，同一请求的 decode 尚未到允许轮次；保持与 Worker 采样 token 广播槽位环的节奏一致 |
| `defer_prefills and request.is_prefill_chunk` | 本轮暂缓该请求的 prefill，允许其他 decode 请求继续 |

## 沿运行请求循环看 num_new_tokens 如何逐步收窄

下面摘录生产版的关键表达式，按执行顺序阅读；本仓 `schedule()` 使用更短的 `n` 表达本轮计划量，未完整实现以下全部分支。

### 1. 先等到允许 decode 的轮次

```python
if self.current_step < request.next_decode_eligible_step:
    req_index += 1
    continue
```

PP + async 中，一次调度不等于整个流水线已经完成。此条件使同一请求的 decode 保持规定间隔，与 Worker 端采样 token 广播槽位环的节奏一致。不是让整个 batch 停下来：其他符合条件的请求仍可运行。

### 2. 计算需求，再收窄成本轮计划量

```python
num_new_tokens = (
    request.num_tokens_with_spec
    + request.num_output_placeholders
    - request.num_computed_tokens
)
if 0 < long_prefill_token_threshold < num_new_tokens:
    num_new_tokens = long_prefill_token_threshold
num_new_tokens = min(
    num_new_tokens, token_budget, input_budget - draft_slots
)
```

三个 `request` 字段全属于当前请求。`num_output_placeholders` 记录异步在途计算预计产生、但 ID 尚未返回的输出占位；`num_computed_tokens` 是调度进度，异步时不能只看成已返回的实际完成量。

同一个 `num_new_tokens` 变量先表示“还需要算多少”，随后被覆盖为“本轮预算允许先算多少”，后续还可能缩小。例如 prompt 长 1000、已算 200，原需求是 800；若本轮只剩 128 额度，就先安排至多 128。这里的 new 是新增计算，不是新增输出。

输入预算来自 `self.scheduler_config.max_num_batched_tokens`，对应 CLI `--max-num-batched-tokens`；计算预算还有独立配置 `--max-num-scheduled-tokens`。这是每轮 batch 的预算，不是 prompt 长度或剩余显存的直接读数。长 prompt 可以通过 chunked prefill 分轮处理；KV 分配是否成功仍要后续检查。

三项都必须保留。例如请求需求 1000，PP 收窄后的计算预算 256，输入剩余额度 2048，draft 预留 4，则 `min(1000, 256, 2044) = 256`。只比较需求和输入预算会绕过 PP 限制。

### 3. 限制位置，再处理 Mamba 切块

```python
num_new_tokens = min(
    num_new_tokens,
    self.max_model_len
    - request.num_computed_tokens
    - self.num_sampled_tokens_per_step,
)
if self.need_mamba_block_aligned_split:
    num_new_tokens = self._mamba_block_aligned_split(request, num_new_tokens)
```

第一段避免位置超出最大模型长度，并留出每轮采样所需余量；推测解码一次可能安排多个 token，尤其需要限制。若最大长度 100、计算进度 90、采样预留 1，就至多安排 9 个。

第二段处理需要块对齐的 Mamba/SSM 状态切分。递推状态表示处理到某个位置的累积结果；要复用位置 32 的状态，不能直接拿位置 36 的状态替代。这里对齐的是 token 切分位置，不是状态张量的字节大小。例如起点 16、原计划 20、块长 16，中间 chunk 可能缩到 16、结束于 32。实际函数还处理起点、尾块等条件，不能理解成无条件向下取整。本仓的简单块切分只展示这一思想。

### 4. 规划 encoder 输入，必要时缩短文本区间

```python
encoder_inputs_to_schedule = None
external_load_encoder_input: list[int] = []
duplicate_encoder_inputs: list[int] = []
publication_inputs: list[int] | None = [] if self.is_mm_encoder_only else None
evictions: list[tuple[str, int]] = []
new_encoder_compute_budget = encoder_compute_budget
if request.has_encoder_inputs:
    (
        encoder_inputs_to_schedule,
        num_new_tokens,
        new_encoder_compute_budget,
        external_load_encoder_input,
        duplicate_encoder_inputs,
        evictions,
    ) = self._plan_encoder_inputs(
        request,
        request.num_computed_tokens,
        num_new_tokens,
        encoder_compute_budget,
        shift_computed_tokens=self.num_prefill_lookahead,
        publication_inputs=publication_inputs,
    )
```

| 局部变量 | 规划内容 |
|---|---|
| `encoder_inputs_to_schedule` | 要执行 encoder 计算的输入索引 |
| `external_load_encoder_input` | 从外部加载编码特征的输入索引 |
| `duplicate_encoder_inputs` | 可复用相同特征的重复输入索引 |
| `publication_inputs` | encoder-only 模式收集待发布特征的输入；其他模式为 `None` |
| `evictions` | 相关 encoder 缓存淘汰记录 |
| `new_encoder_compute_budget` | 规划后的剩余 encoder 计算预算 |

函数根据本轮起点、长度、encoder 预算及 lookahead 判断需要哪些特征。这里只做规划，不是直接执行 encoder；返回值中的 `num_new_tokens` 可能变小。

例如模型输入位置 0～59 为文字，60 开始是图片对应的特征区间；本轮如果不能准备该图片特征，可能先处理前面 60 个位置。60 只是示意，实际区间由 prompt、模板及多模态处理器决定。图片特征的 encoder 常为 ViT 或变体，还可能包含投影；音频使用对应编码器，不能把这里的 encoder 一律等同于 ViT。

本仓用 `encoder_ready` 表示依赖是否就绪，没有复刻上述逐媒体规划和预算扣减。

### 5. 为多模块 MTP 保留合适的 prefill 尾块

```python
num_new_tokens = self._reserve_prefill_lookahead(
    request, request.num_computed_tokens, num_new_tokens
)
```

此函数避免 chunk 停在距 prefill 终点不足 `num_prefill_lookahead` 的位置。比如 prompt 长 100、lookahead 为 4，起点 80、计划算 18 会停在 98，只留下 2 个 token；函数调整切分，避免形成过短尾块。具体调整遵循生产函数，不意味着额外生成 draft，也不是直接分配 KV。能直接完成 prefill 时与“停在终点附近但未完成”不同。

### 6. 计划量为零时跳过当前请求

```python
if num_new_tokens == 0:
    req_index += 1
    continue
```

经过前面各种限制后，当前请求本轮能计算的 token 数为 0，就跳过它，继续尝试下一个请求。变成 0 可能有以下原因：

| 原因 | 通俗理解 |
|---|---|
| 暂时没有新 token 可安排 | 例如 PP 中 prompt 已全部派发，但还没计算完，需要等待结果 |
| 已到长度限制 | 异步情况下，已安排的工作达到输出长度或模型长度上限 |
| encoder 计算预算不足 | 本轮无法再计算所需的图片、音频特征 |
| encoder 缓存空间不足 | 无法存放所需的编码特征 |
| Mamba 块对齐要求无法满足 | 剩余额度不足以安排一个符合对齐要求的 chunk |
| MTP lookahead 要求无法满足 | 剩余额度不足以形成满足 lookahead 约束的 prefill 切块 |

`continue` 让其他请求仍有机会。例如 A 的图片特征预算不够，B 只需 decode 1 个 token，B 仍可能执行；若用 `break`，B 也无法被考察。这会偏离严格 FCFS，但可以利用剩余资源。跳过不表示取消，也不能仅凭计划量为 0 判断请求已结束。

## 从教学骨干回到生产实现

| 本仓简化字段 / 方法 | 生产阅读主线 |
|---|---|
| `prompt / output / draft` | `prompt_token_ids / output_token_ids / spec_token_ids` |
| `computed / reserved / demand` | 计算进度、在途预留和待计算需求；不保证与生产单个字段一一对应 |
| `out.work` | `SchedulerOutput` 中的新请求、缓存请求、token 数和 block 更新等信息 |
| `cache.allocate_slots`、`preempt` | KV 分配失败、抢占、恢复和缓存释放 |

配套生产辅助文件：`prefill_utils.py` 估算等待请求未缓存的 prefill 工作量；`pp_utils.py` 调整 PP 批次预算；`prefix_lm_scheduler.py` 通过完整前缀摘要隔离 PrefixLM 缓存并限制命中范围。它们的生产版本同样以本文固定提交为准，本仓没有逐一复制。

读完这里可继续看 [MRV2：批次、图档位与 CacheSpec/Group](../../worker/gpu/README.md)，理解调度计划怎样转成 packed 输入和设备执行。

<a id="mtp-tail"></a>
## 补充案例：最后一个提示 token 为什么会改变整组的图模式？

Status: dated — 2026-12-17，配套 vLLM `ebf0f0c00`，独立于上面的固定快照。

在 [PR #26599](https://github.com/vllm-project/vllm-ascend/pull/26599) 的 P/D 分离用例中，D 侧已经拿到前 L−1 个位置的状态。最后一个提示 token 要在 D 上计算，才能取得下一位置的 logits。MTP3 为它预留三个无效草稿位置。**真实进度只差 1，验证窗口却要 4 行。** 这和异步调度记录尚未返回输出的 `num_output_placeholders` 是两件事。

### 沿着三个判断读源码

1. **需要状态停点吗？** [缓存规格](https://github.com/vllm-project/vllm/blob/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71/vllm/v1/kv_cache_interface.py#L1091-L1097)检查是否有 `MambaSpec`。[调度器初始化](https://github.com/vllm-project/vllm/blob/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71/vllm/v1/core/sched/scheduler.py#L465-L470)还要求开启 Prefix Caching。GDN 的递归状态随输入更新，复用前缀需要对应位置的状态快照。关闭前缀缓存仍然要维护运行状态。
2. **哪几行被截掉？** [生产对齐函数](https://github.com/vllm-project/vllm/blob/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71/vllm/v1/core/sched/scheduler.py#L646-L755)取窗口内部最早的必要停点。[教学函数](mamba_tail.py)接收已解析的共享、尾部和内部检查点条件，假定单步预算至少一块。详见[前缀查找和检查点](#hybrid-prefix)。
3. **为什么总行数不够判断？** [等宽检查](https://github.com/vllm-project/vllm/blob/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71/vllm/v1/worker/utils.py#L1103-L1120)要求满足 Decode 资格且 `num_tokens == num_reqs * max_query_len`。30 条各 4 行可以等宽，31 条各 4 行加一条单行却有 `125 != 32 × 4`。在张量末尾填空不会改写请求的查询偏移和草稿索引。

以 L=131070 为例，已处理 131069 个位置，计划终点是 131073。块尾 131072 落在窗口内部，保留 3 行。若 L=131069，终点恰为 131072，无需切分。一般地，普通停点 B 必须满足 `L−1 < B < L+K`，其中 K 为投机宽度。还需确认该停点实际生效。

```text
提示末尾       T 是真实输入，P 是无效占位，│ 是块尾
131069         T P P P │      完整 4 行
131070           T P P │ P    剩 3 行
131071             T P │ P P  剩 2 行
131072               T │ P P P  剩 1 行
```

接着看 [Ascend 如何决定是否恢复占位](../../../../vllm_ascend/core/README.md)。两个教学函数由[独立示例](../../../../examples/mtp_tail.py)串联，原有 `Scheduler.schedule()` 的简化执行路径保持不变。

<a id="hybrid-prefix"></a>
## 从前缀查找到 Mamba 检查点

[原讲义第 3–8 页](mamba-prefix-mtp.md#page-3) · [页池](../block_pool.py) · [查找实现](../hybrid_prefix.py) · [切分实现](mamba_tail.py) · [运行示例](../../../../examples/mamba_prefix.py)

在仓库根目录运行 `python -m examples.mamba_prefix`。先读示例里的两次 `common_prefix`，再跟进 `split_prefill`。

### 相同输入如何定位物理页

以每页 4 个 token 为例。把 A 到 L 看作 token ID。请求一是 ABCD EFGH IJKL，请求二是 ABCD EFGH XYZW。前两页相同，第三页不同。每页键包含父哈希、当前页 token 和额外身份信息。即使 EFGH 相同，父前缀变了也不能共用第二页。查找时再配上缓存组 ID。示例用稳定元组的 SHA-256 演示依赖关系，线上哈希与序列化由配置决定。

| 查找 | 判断 | 结果 |
|---|---|---|
| Attention 组顺序查找 | 从头到第一个缺页为止 | 两个连续物理页，覆盖 8 个 token |
| Mamba 组反向查找 | 在连续 KV 范围内找最近可用状态 | 若只保存 S4，只能从 4 恢复 |
| 增加 S8 快照后重新查询 | 两类状态都覆盖相同前缀 | 从第 9 个 token 开始计算 |

递推状态 S6 已包含 E 和 F。另一个请求 ABCDXY 需要从 S4 接入 X，使用 S6 会多带入 EF。每个位置都参与递推，只有选定位置的状态需要额外保存。关闭前缀复用后，同一请求仍使用 KV 和当前递推状态。

[通用教学缓存管理器](../kv_cache_manager.py)使用完整前缀元组和快照集合。新增示例沿用 BlockPool，单独展示等块长的多组搜索，仅查询页号。实际使用前还需要固定引用、校验缓存身份和限制最大命中长度。远端交接可以补足本地缺失的状态。

### 100 个真实 token 为什么分成两次调度

假设块长 512、提示长度 1100，当前已处理 1000，单步预算充足。若后端只能在本步末尾导出状态，直接算到 1100 会缺少 S1024。下一块尾为 `(1000 // 512 + 1) * 512 = 1024`，严格落在 (1000, 1100) 内。第一个返回值是 24。完成计算并记录状态后，调度器下一轮从 1024 开始，预算足够时返回 76。切分函数只决定本次长度，状态导出由执行后端负责。

| 判断顺序 | 会改变什么 |
|---|---|
| 存在 Mamba 层且启用前缀缓存 | 进入对齐检查，首次请求没有缓存命中也可进入 |
| 已处理长度达到 max(提示长度, 已知总长度 − 1) | 跳过切分，已恢复请求的输出重算可能仍在此范围内 |
| 尚未到达提示末段 | 常规预算下向下对齐，返回 0 时调度器需延后 |
| 从块中间开始、最后可缓存整块、尾部检查点、共享前缀分叉 | 选择窗口内部最早的必要停点，返回与起点的差 |
| 后端能在本次 Forward 内导出所需快照 | 可跳过相应普通停点，仍需尊重强制共享停点 |

教学参数 `internal_checkpoint=True` 表示调用方已验证后端能力、查询起点、哈希粒度及导出对齐。生产实现见 [检查点有效性](https://github.com/vllm-project/vllm/blob/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71/vllm/v1/kv_cache_interface.py#L712-L744) 和 [MambaManager](https://github.com/vllm-project/vllm/blob/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71/vllm/v1/core/single_type_kv_cache_manager.py#L2564)。算例中的 512 为显式配置，不能从后端默认值推断实际块长。

接着读 [D 端接管与宽度恢复](../../../../vllm_ascend/core/README.md#handoff)。
