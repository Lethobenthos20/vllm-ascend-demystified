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

## 从教学骨干回到生产实现

| 本仓简化字段 / 方法 | 生产阅读主线 |
|---|---|
| `prompt / output / draft` | `prompt_token_ids / output_token_ids / spec_token_ids` |
| `computed / reserved / demand` | 计算进度、在途预留和待计算需求；不保证与生产单个字段一一对应 |
| `out.work` | `SchedulerOutput` 中的新请求、缓存请求、token 数和 block 更新等信息 |
| `cache.allocate_slots`、`preempt` | KV 分配失败、抢占、恢复和缓存释放 |

配套生产辅助文件：`prefill_utils.py` 估算等待请求未缓存的 prefill 工作量；`pp_utils.py` 调整 PP 批次预算；`prefix_lm_scheduler.py` 通过完整前缀摘要隔离 PrefixLM 缓存并限制命中范围。它们的生产版本同样以本文固定提交为准，本仓没有逐一复制。

读完这里可继续看 [MRV2：批次、图档位与 CacheSpec/Group](../../worker/gpu/README.md)，理解调度计划怎样转成 packed 输入和设备执行。
