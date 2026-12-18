# 调度 · 带 Mamba 模块的模型 Prefix Cache 和 MTP 调度

[返回调度导读](README.md#mtp-tail) · [查看可运行示例](../../../../examples/mtp_tail.py)

以下按原 PDF 的 15 页转写。保留原文表述及代码片段，省去阅读器按钮与代码行号。跨页代码按原页分段，每页末附原版图。第 1 页的 137071 应为 131071。第 15 页为特定版本的默认值示例，实验配置为 512。

[1](#page-1) · [2](#page-2) · [3](#page-3) · [4](#page-4) · [5](#page-5) · [6](#page-6) · [7](#page-7) · [8](#page-8) · [9](#page-9) · [10](#page-10) · [11](#page-11) · [12](#page-12) · [13](#page-13) · [14](#page-14) · [15](#page-15)

<a id="page-1"></a>

## 第 1 页 · PD 请求交接

### 调度-带Mamba模块的模型prefixcache和MTP调度

acknowledgement: lishaopeng

1，PD分离下的请求调度流程

2，P节点进入D节点的1token回退

3，GDN/Mamba state的保存和prefixcache

4，带MTP下D节点混推导致图模式回退

### PD分离下的请求调度流程

以输入128K个token，也就是131072个token，MTP参数使用3，block size 为512，为例子，代理使用coordinator为例：

- 客户端将131072个token的输入请求发送给coordinator

- P节点会截取最后一个token，也就是说只处理131071个token，最后1个token的处理时交给D节点，也就是说，用D节点 执行prefill的操作。

```python
def truncate_request_for_prefill(...):
    """Leave the last prompt token to D, before P performs prefix lookup."""
    if request.prompt_token_ids is not None:
        request.prompt_token_ids.pop()   # 将最后一个token删除
    request._all_token_ids.pop()
    request.num_prompt_tokens -= 1       # 输入长度减1
    request.max_tokens = 1
```

```text
if params is not None and params.get("do_remote_decode") and self.need_truncate:
    truncate_request_for_prefill(...)
```

- P向D进行交接：当前计算到131071个token，此时的kv cache主要包括：full  attention KV Cache 137071个token的， 此时的Mamba State 是计算到131071个token对应的Mamba state，而发送给D节点的还是真实的131072外加前面的kv cache和mamba state，此时D节点预测131072 token的logits，通过采样得到token 131073, 同时进行MTP投机，产生 131074，131075，131076 token。

<details><summary>查看第 1 页原版</summary>

![第 1 页原版](mamba-pages/01.png)

</details>

<a id="page-2"></a>

## 第 2 页 · MTP 候选与修正

![第 2 页插图](mamba-pages/figure-30.png)

历史 KV[1…131071]、S(131071) 和真实输入 131072 进入主模型。得到 KV(131072)、S(131072) 与 logits，采样 131073 并投机 131074、131075、131076。

- 之后主要就是正常的decode阶段： 以131073 + 3个MTP token (131074，131075，131076) 一起送入主模型。此时尽 管131073已经预测出来了，但是没有经过主模型，因此这个decode的第1次“正常”decode使用的是131072对应的 full attention kv cache以及对应的Mamba state。

- 之后就是投机解码的链路，每步按照主模型判定哪些token应该保留，不保留的删除。对于拒绝的第一个token，采样得到 一个修正token。假设 131075 就是第一个拒绝的，对应的修正token记为：131075′ ，此时的有缓存是： 131074的kv cache, 以及 以131074作为Mamba state S(131074), 此外此时主模型还会有131074对应的hidden states,H(131074) （主模型最后一个有效位置的隐藏向量）. 在具体的解码过程中，MTP会使用自身的注意力缓存。以 H（131074）+ embedding (修正的131075）输入MTP得到3

个token（循环调用产生3个）。假设产生的是131076′，131077′，131078′   此时在主模型验证这三个token的时候，实际输

入的是：131075′，131076′，131077′，131078′ ，基于LM head输出 4个位置的logits ，每个token的logits都是前者用来验

证后者。

![第 2 页插图](mamba-pages/figure-32.png)

用 KV[1…131074] 和 S(131074) 一次验证 131075′ 至 131078′。四个隐藏状态经 LM Head 产生四组 logits，前三组验证后续候选，最后一组用于 Bonus 131079。

<details><summary>查看第 2 页原版</summary>

![第 2 页原版](mamba-pages/02.png)

</details>

<a id="page-3"></a>

## 第 3 页 · 主模型验证和前缀缓存

- 这里的主模型预测出下一个token实际只在一种情况发生：本轮的token全部被接收。

- 因此常说的3+1，从顺序来说是1+3

![第 3 页插图](mamba-pages/figure-35.png)

| MTP 接受数量 | 本轮新确定的 Token | 本轮产出数量 |
|---:|---|---:|
| 0 | 修正 131076 | 1 |
| 1 | 131076′、修正 131077 | 2 |
| 2 | 131076′、131077′、修正 131078 | 3 |
| 3 | 131076′、131077′、131078′、Bonus 131079 | 4 |

然后再次进入 MTP 投机和主模型验证的循环。

### prefixcache的影响

- prefixcache以block为粒度，通过hash来进行历史请求的命中。

- 以block为粒度命中：

- 假设A请求已经计算了1536个token，其mamba state 和 kv cache为：

```text
请求 A：
Token    1～512       513～1024      1025～1536
        ┌─────────┐  ┌─────────┐  ┌─────────┐
        │ Block 1 │  │ Block 2 │  │ Block 3 │
        └─────────┘  └─────────┘  └─────────┘
             ↓            ↓            ↓
           Hash1        Hash2        Hash3
             ↓            ↓            ↓
           KV1          KV2          KV3
           S(512)       S(1024)      S(1536)
```

- 假设请求B的前1200个token与之匹配，也就是说block 1和block 2都命中，block3 部分命中，但是此时只能复用前2 个block的历史kv cache和对应的mamba state。

- 用链式hash来判断是否命中：

- 在计算kv cache的时候，会按照当前的 cache group id，也就是cache的类型，外加当前的block中对应的token，以 及历史hash，附加其他的信息（例如：LoRA、多模态输入）计算当前的hash。之后会维护一张和hash和group和对 应的cache的物理blcok ID 之间的表格。

- 这里hash的计算是链式的，是因为：中间某个blcok可以复用，如果非链式的话，无法保证整个历史cache可以复 用，会导致新请求的cache的计算错误。通过链式，可以保证整个历史的cache的一致。

<details><summary>查看第 3 页原版</summary>

![第 3 页原版](mamba-pages/03.png)

</details>

<a id="page-4"></a>

## 第 4 页 · 哈希与物理块

```python
hash_function(
    (parent_block_hash, curr_block_token_ids_tuple, extra_keys)
)
```

- 缓存映射表格。

![第 4 页插图](mamba-pages/figure-44.png)

| Hash | Group ID | 物理 Block ID |
|---|---:|---:|
| Hash1 | 0 | 38 |
| Hash2 | 0 | 79 |
| Hash3 | 0 | 126 |

```text
原始 Token ID：[A B C D]
                  │
        ┌─────────┴─────────┐
        ↓                   ↓
    计算 Hash           模型 Forward
        ↓                   ↓
      Hash1          [KA,VA][KB,VB]
        │            [KC,VC][KD,VD]
        │                   ↓
        └──────映射────→ Block38
```

- 当新的请求再次输入ABCD，可以计算其对应的hash，加上对应group id，从而得到对应的cache 的位置，之后基于 链式hash，得到下一个block是不是匹配。

```python
for group_id in kv_cache_group_ids:
    block_hash_with_group_id = make_block_hash_with_group_id(
        block_hash, group_id
    )
    block = self.cached_block_hash_to_block.get_one_block(
        block_hash_with_group_id
    )
    if not block:
        return None
    cached_blocks.append(block)
```

<details><summary>查看第 4 页原版</summary>

![第 4 页原版](mamba-pages/04.png)

</details>

<a id="page-5"></a>

## 第 5 页 · 缓存组与共同命中

- full attention和mamba state的命中逻辑是不一样的，最后取二者的交集。

- full attention：从前往后找，因为full  attention 需要完整的历史kv cache,因此从前往后命中

```text
Block 1 → Block 2 → Block 3 → Block 4
  命中       命中      未命中     停止
```

```text
for block_hash in itertools.islice(block_hashes, max_num_blocks):
    if cached_block := block_pool.get_cached_block(
        block_hash, kv_cache_group_ids
    ):
        for computed, cached in zip(computed_blocks, cached_block):
            computed.append(cached)
    else:
        break
```

- Mamba： 从后往前找，因Mamba是递归状态，S（1025）可以直接由S(1024)推导出。

```text
S(512)       S(1024)       S(1536)
                ↑              ↑
              命中    ←      未命中
              停止
```

```python
# Search from right to left and early stop when a match is found.
for i in range(max_num_blocks - 1, -1, -1):
    if cached_block := block_pool.get_cached_block(
        block_hashes[i], kv_cache_group_ids
    ):
        if (
            block_size != alignment_tokens
            and (i + 1) * block_size % alignment_tokens != 0
        ):
            continue
        for computed, cached in zip(computed_blocks, cached_block):
            computed.extend([block_pool.null_block] * i)
            computed.append(cached)
        break
```

- 最后的命中取二者的交集：full  attention和mamba state必须找到可以共同复用的位置

<details><summary>查看第 5 页原版</summary>

![第 5 页原版](mamba-pages/05.png)

</details>

<a id="page-6"></a>

## 第 6 页 · GDN 状态保存

假设：full attention命中位置：Full Attention 的 Prefix Cache 以 Block 为粒度命中，以 Token 为单位统计命中长

度。

```text
[Block 1 ✓][Block 2 ✓][Block 3 ✗]
  1～512    513～1024   1025～1536
```

Mamba命中的位置是：block的边界。也就是说：Mamba 按 Block 边界倒着查找可复用的状态快照，通过链式 Hash 判

断是否命中。 最后的实际命中取二者的交集，也就是前面例子中的1024。

```python
for spec, group_ids, manager_cls in self.attention_groups:
    ...
    hit_blocks = manager_cls.find_longest_cache_hit(
        block_hashes=_get_block_hashes(spec),
        max_length=curr_hit_length,
        kv_cache_group_ids=group_ids,
        block_pool=self.block_pool,
        kv_cache_spec=spec,
        use_eagle=self.use_eagle,
        alignment_tokens=self.lcm_block_size,
    )
    curr_hit_length = len(hit_blocks[0]) * spec.block_size
```

### GDN/Mamba的状态缓存

- Attention KVcache可以按照Token保存历史K，V。

- 而Mamba State是递推状态，这一点来源于SSM的算法设计，可参考：Mamba原始论文

![第 6 页插图](mamba-pages/figure-74.png)

$S_t = f(S_{t-1}, x_t)$

后一个状态需要前一个状态转换出来，但是前一个状态无法被后一个状态反向转换。

### Mamba State在固定位置的保存

- 关闭prefixcache的情况下，Mamba依旧持续更新当前的运行状态，但是不会为了边界复用，而在每个blcok size的边界额 外保存历史快照 Mamba State。 S(511) → S(512) → S(513) → ... → S(131072)

<details><summary>查看第 6 页原版</summary>

![第 6 页原版](mamba-pages/06.png)

</details>

<a id="page-7"></a>

## 第 7 页 · 前缀对齐与退图

```python
cache_config.mamba_cache_mode = "none"
```

- 开启prefixcache的时候，--mamba-cache-mode =“align" （align 模式只在满足条件的调度步末尾保存，并非每个边 界都保存。）, 此时Mamba会在block size的边界额外保存边界token对应的mamba state。这种做法的好处是：当 prefixcache以block为粒度命中token之后，另一个请求可以直接复用之前的边界处的Mamba State.

```text
Token    1 ───── 512 ───── 1024 ───── 1536
                  ↓          ↓          ↓
可缓存状态      S(512)     S(1024)    S(1536)
```

假设一个新的请求进来，命中前1024个token，就可以直接复用： full attention KV Cache [1--1024] Mamba State S(1024) 之后直接从1025token开始直接计算。

- 主要过程是：新请求复用之前命中的请求的KV cache和Mamba State (1024),  之后基于复用的cache，通过prefill forward计算，full attention部分：基于历史 KV，计算并追加 KV [1025～1536]。 Mamba 基于 S(1024)，递推计算 至 S(1536)。  最终拥有整个kv cache和mamba state。

- Prefix Cache 的作用就是省去前 1024 个 Token 的重复 Prefill 计算。

### prefixcache调度，Mamba blocksize 特性叠加的问题-图回退

基于之前的假设，block size 512，假设目前计算到了第1000token，而本次调度申请了100个token进行计算。对于mamba

state而言，其需要保存第1024，也就是blcok边界的token的mamba state。

- 为了保存blcok边界的mamba state，调度器会把本次100个token的调度一分为2,从而保证prefixcache的复用mamba state。

- 在满足必要条件的情况下：mamba模型+开启prefixcache，会将调度一分为2

```python
self.need_mamba_block_aligned_split = (
    self.has_mamba_layers
    and self.cache_config.enable_prefix_caching
)
```

```text
def _mamba_block_aligned_split() ：
    start = (
```

<details><summary>查看第 7 页原版</summary>

![第 7 页原版](mamba-pages/07.png)

</details>

<a id="page-8"></a>

## 第 8 页 · 切分与 Prefill 范围

```text
    request.num_computed_tokens
    + num_new_local_computed_tokens
    + num_external_computed_tokens
)
end = start + num_new_tokens
next_block_boundary = (
    start // block_size + 1
) * block_size
```

- 和第一部分联系起来，在P和D节点的交接的位置，会发生token的切分。 在_mamba_block_aligned_split()中，其中的一段逻辑为：

```text
prefill_end = max(
    request.num_prompt_tokens,
    request.num_tokens - 1
)
if start >= prefill_end:
    return num_new_tokens
```

对于普通的decode阶段，是会直接跳过实际的切分逻辑。 带入一开始的例子，输入131072，当前由于回退1个token的机制，本次计算到131071结束后就会运行在D节点，此时： start = 131071 prefill_end = 131072 因此会进入后续按照block size进行切分的逻辑，得到后一个block的计算边界： 这里也就是 end = 131072

```text
end = start + num_new_tokens
next_block_boundary = (
    start // block_size + 1
) * block_size
```

- padding机制：但是不全面。为了避免D节点的PD混推导致的性能劣化，在_mamba_block_aligned_split 之前已经做了 padding。这段机制发生在切分的前面。 具体来说：这里会将其padding 为 1+投机参数，这么做是为了和Decode阶段的1+3机制对齐，新请求可以和已经正常执

行 MTP3 的请求具有相同的调度宽度，满足 FULL Graph 的执行要求。这里会产生3个padding token。

<details><summary>查看第 8 页原版</summary>

![第 8 页原版](mamba-pages/08.png)

</details>

<a id="page-9"></a>

## 第 9 页 · 补齐和预算

```python
num_new_tokens = request.num_tokens - num_computed_tokens  # 131072 - 131071
```

```python
def RecomputeScheduler.schedule():
    if (
    self.num_spec_tokens > 0
    and self.dynamic_sd_lookup is None
    and self.num_sampled_tokens_per_step > 0
    and num_new_tokens == 1
    and not prefill_scheduled
):
    padded_num_tokens = 1 + self.num_spec_tokens
    # 满足模型长度和调度预算限制后
    num_new_tokens = padded_num_tokens
    pad_spec_decode = True
```

此时的num_new_tokens = 4 已经填充了： 但是这个填充和prefixcache下为mamba的复用命中机制相冲突，后面会被裁剪。

例如：

```text
Padding 前：
[131072]
   真实
Padding 后：           end
[131072][ PAD ][ PAD ][ PAD ]
   真实    占位   占位   占位
实际上：
[真实Token, -1, -1, -1]
```

- padding这里实际填充的是-1

```python
if pad_spec_decode:
    scheduled_spec_decode_tokens[request_id] = (
        [-1] * self.num_spec_tokens
    )
```

- 可以将这个链路串起来： 带入前面的例子：在P和D交接的位置，也就是算完131071个token的时候：切分函数中

<details><summary>查看第 9 页原版</summary>

![第 9 页原版](mamba-pages/09.png)

</details>

<a id="page-10"></a>

## 第 10 页 · 控制流与等宽检查

```text
start = 131071
num_new_tokens = 4
end = 131075
next_block_boundary = 131072
```

```text
def  _mamba_block_aligned_split():
    next_block_boundary = (start // block_size + 1) * block_size
    stops = (
        next_block_boundary
        if start % block_size != 0 and not use_internal_checkpoint
        else 0,
        last_cache_position,
        # 其他检查点
    )
    # 判断是否跨越需要切分的边界
    end = min((s for s in stops if start < s < end), default=end)
    # stops 中存储的是候选切分位置，调度器从中选择当前计算窗口内最早的有效切分点。
    return max(end - start, 0)
```

这个函数最后返回1，也就是num_new_tokens = 1了，重新被裁剪了。

从而造成decode阶段不同请求的decode 宽度不一致。

### decode 退图机制

- full_decode_only:

- 判断decode宽度是否统一：

```python
def is_uniform_query_len(
    num_reqs: int,
    num_tokens: int,
    max_query_len: int,
) -> bool:
    return num_reqs > 0 and num_tokens == max_query_len * num_reqs
```

<details><summary>查看第 10 页原版</summary>

![第 10 页原版](mamba-pages/10.png)

</details>

<a id="page-11"></a>

## 第 11 页 · 图候选匹配

在例子中，最大请求长度4，请求数目4，但是num_tokens = 13 = 4+4+4+1, 因此一个请求返回下面的函数的：None

```python
def get_uniform_decode_token_count(
    num_reqs: int,
    num_tokens: int,
    max_query_len: int,
    decode_graph_eligible: bool,
) -> int | None:
    if decode_graph_eligible and is_uniform_query_len(
        num_reqs, num_tokens, max_query_len
    ):
        return max_query_len
    return None
```

- 匹配已捕获的图，匹配失败的退回eager：

CudaGraphManager.dispatch()

```python
if self._graphs_captured and num_tokens > 0:
    candidates = self._candidates.get(
        (num_tokens, effective_loras), []
    )
    if uniform_token_count is not None:
        decode_descs = self._decode_descs.get(
            (uniform_token_count, effective_loras, num_ubatches),
            [],
        )
        n = cdiv(num_tokens, uniform_token_count)
        if n < len(decode_descs):
            candidates = [decode_descs[n], *candidates]
    for desc in candidates:
        if _is_compatible(
            desc,
            num_reqs,
            num_tokens,
            uniform_token_count,
            effective_loras,
            max_query_len,
            num_ubatches,
        ):
            return desc
```

<details><summary>查看第 11 页原版</summary>

![第 11 页原版](mamba-pages/11.png)

</details>

<a id="page-12"></a>

## 第 12 页 · DP 模式协调

```text
return BatchExecutionDescriptor(
    cg_mode=CUDAGraphMode.NONE,
    num_tokens=num_tokens,
    num_reqs=num_reqs,
    num_active_loras=effective_loras,
    num_ubatches=num_ubatches,
)
```

混合宽度下uniform_token_count = None， 因此跳过固定宽度 Decode 图的查找。存在某一个不匹配，只能赶回最后的单算

子模式。

```python
BatchExecutionDescriptor(
    cg_mode=CUDAGraphMode.NONE,
```

- DP rank间同步： sync_cudagraph_and_dp_padding()

```python
synced_cg_mode = CUDAGraphMode(
    int(cg_mode_across_dp.min())
)
```

同时还会同步各 DP 的统一宽度。最终整组 DP 都可能执行 Eager。

这也解释了为什么只出现一个请求的宽度异常，就可能产生非常明显的整网性能下降。

```python
synced_uniform_token_count = int(
    uniform_token_counts_across_dp[0]
)
if synced_uniform_token_count == 0 or not torch.all(
    uniform_token_counts_across_dp == synced_uniform_token_count
):
    synced_uniform_token_count = None
```

```text
DP0 FULL ──┐
DP1 NONE ──┤
DP2 FULL ──┤── min() ──→ NONE
DP3 FULL ──┘
```

<details><summary>查看第 12 页原版</summary>

![第 12 页原版](mamba-pages/12.png)

</details>

<a id="page-13"></a>

## 第 13 页 · 执行分支

![第 13 页插图](mamba-pages/figure-141.png)

| DP | Query 宽度 | 本地模式 |
|---|---|---|
| DP0 | [4,4,4,4] | FULL |
| DP1 | [4,4,4,1] | NONE |
| DP2 | [4,4,4,4] | FULL |
| DP3 | [4,4,4,4] | FULL |

- 图模式的最终执行： model runner - execute_model()

```python
if batch_desc.cg_mode == CUDAGraphMode.FULL:
    # 图模式执行
    model_output = self.cudagraph_manager.run_fullgraph(
        batch_desc
    )
else:
    # PIECEWISE 或 Eager 执行
    with set_forward_context(...):
        model_output = self.model(...)
```

当 cg_mode = NONE 时，就会进入普通 Eager 模型执行路径。

- 退图的例子：

```text
请求 A   [真实][投机][投机][投机]   4
请求 B   [真实][投机][投机][投机]   4
请求 C   [真实][投机][投机][投机]   4
请求 D   [真实][占位][占位][占位]   4
               ↓
          Uniform Decode
               ↓
          FULL Graph Replay
```

```text
请求 A   [真实][投机][投机][投机]   4
请求 B   [真实][投机][投机][投机]   4
请求 C   [真实][投机][投机][投机]   4
请求D [真实] 1
```

<details><summary>查看第 13 页原版</summary>

![第 13 页原版](mamba-pages/13.png)

</details>

<a id="page-14"></a>

## 第 14 页 · 跨界范围与块长

```text
请求 D   [真实]                    1
               ↓
         非统一 Decode 宽度
               ↓
          FULL Graph 回退
               ↓
            Eager 执行
```

### 为什么 131070、131071 也会退图, 退图的范围

```text
Block 边界 = 131072
实际输入 131070：
[131070][ PAD ][ PAD ] | [ PAD ]
           切分后宽度 3
实际输入 131071：
[131071][ PAD ] | [ PAD ][ PAD ]
      切分后宽度 2
实际输入 131072：
[131072] | [ PAD ][ PAD ][ PAD ]
 切分后宽度 1
实际输入 131124：
[131124][ PAD ][ PAD ][ PAD ]
          未跨越边界
```

### other

- blcok： 缓存管理的基本单元。 Block Size ：一个逻辑缓存块能够容纳的 Token 数量。 通过-- block-size 512显式指定，或者： vllm默认值：64

<details><summary>查看第 14 页原版</summary>

![第 14 页原版](mamba-pages/14.png)

</details>

<a id="page-15"></a>

## 第 15 页 · 块长默认值

```python
DEFAULT_BLOCK_SIZE: ClassVar[int] = 64
if self.block_size is None:
    self.block_size = self.DEFAULT_BLOCK_SIZE
```

ascend后端适配：128

```python
if cache_config.block_size is None:
    cache_config.block_size = 128
```

<details><summary>查看第 15 页原版</summary>

![第 15 页原版](mamba-pages/15.png)

</details>
