"""统一 token 预算表达 prefill / decode / chunk / draft；运行队列优先。

省去真实进程消息协议，但保留 admission、页不足抢占、结果提交和停止。
生产 schedule() 的 placeholder、双预算、Mamba/MTP 和 encoder 规划见同目录 README。
这里保留最小可运行链路，不把尚未实现的生产分支伪装为教学版能力。
"""
from vllm.v1.request import Work, SchedulerOutput


class Scheduler:
    # 保存调度配置、缓存管理器和请求队列。
    def __init__(self, config, cache):
        # self.c：配置
        # self.cache：缓存管理器
        self.c, self.cache = config, cache
        # self.requests：请求索引
        self.requests = {}
        # self.running：运行队列
        # self.waiting：等待队列
        self.running, self.waiting = [], []
        # self.finished：完成请求
        self.finished = []

    # 登记新请求并将其加入 waiting 队列。
    def add_request(self, req):
        self.requests[req.request_id] = req
        self.waiting.append(req)

    # 释放请求页、重置计算状态并将请求重新排队。
    def preempt(self, req):
        self.cache.free(req)
        req.computed = req.reserved = 0
        req.draft.clear()
        req.epoch += 1
        req.status = "WAITING"
        self.running.remove(req)
        self.waiting.append(req)

    # 按预算和缓存容量为可运行请求生成本轮 Work。
    def schedule(self):
        out, budget = SchedulerOutput(finished=self.finished), self.c.token_budget
        self.finished = []
        for req in list(self.running) + list(self.waiting):
            if budget == 0:
                break
            if not req.encoder_ready or not req.remote_kv_ready:
                # 生产 _plan_encoder_inputs 会按 token 区间规划媒体计算/加载/复用，
                # 资源不足时可缩短本轮 chunk；这里用 ready 标志表达前置依赖。
                continue  # E / PD 的异步传输未完成，不能推进 computed
            if req.reserved:
                # 生产还检查 next_decode_eligible_step，使 PP+async 的同请求
                # decode 与采样广播槽位节奏一致；这里不模拟 PP 轮次间隔。
                continue  # 教学版每请求最多一个在途批次；跨请求 CPU/NPU 可重叠
            if req.status == "WAITING":
                req.computed = self.cache.get_computed_blocks(req)
            start = req.computed
            # demand 是当前请求尚未派发的需求，不是新生成输出数；n 是本轮计划量。
            # 生产另有 input_budget - draft_slots，给 drafting 留输入槽位；
            # 这里仅保留一个 budget，不模拟独立 draft 容量预留。
            # 生产长度限制还扣 num_sampled_tokens_per_step；此处简化为输入终点上限。
            n = min(req.demand, budget, self.c.max_length - start)
            prefill = start < len(req.prompt)
            if prefill:
                n = min(n, self.c.chunk_size, len(req.prompt) - start)
                # Hybrid 前缀快照必须对齐：中间 chunk 截在块边界。
                # 这是教学版的统一简化。生产 _mamba_block_aligned_split 按模型
                # 状态与起点处理切分，不能当作状态张量字节数的对齐。
                # 生产还用 _reserve_prefill_lookahead 避免 MTP 尾块过短；此处未复刻。
                if start + n < len(req.prompt):
                    n = n // self.c.block_size * self.c.block_size
            if n <= 0:
                # 当前请求本轮不能运行，后面的请求仍可能满足预算/依赖条件。
                # continue 而非 break 允许后来的请求执行，因此不是严格 FCFS。
                continue
            blocks = self.cache.allocate_slots(req, start + n)
            if blocks is None:
                victims = [r for r in self.running if r is not req and not r.reserved
                           and r.request_id not in {w.request_id for w in out.work}]
                if victims:
                    self.preempt(victims[-1])
                    blocks = self.cache.allocate_slots(req, start + n)
                if blocks is None:
                    continue
            if req.status == "WAITING":
                self.waiting.remove(req)
                self.running.append(req)
                req.status = "RUNNING"
            ids = tuple((req.tokens + req.draft)[start:start + n])
            out.work.append(Work(req.request_id, req.epoch, start, ids, prefill,
                                 start + n == len(req.prompt), blocks,
                                 tuple(req.draft[:max(0, n - 1)]) if not prefill else (),
                                 req.sampling, tuple(req.tokens)))
            req.reserved = n
            budget -= n
        return out

    # 提交接受 token 与状态，发布缓存并结束已完成请求。
    def update_from_output(self, results):
        for result in results:
            w = result.work
            req = self.requests[w.request_id]
            if req.epoch != w.epoch or req.status == "FINISHED":
                continue
            # Decode 输入是上次生成 token + 本轮草稿；bonus/correction 尚未被计算。
            req.computed = w.start + (1 + result.accepted_drafts if w.draft else len(w.token_ids))
            req.reserved = 0
            req.draft.clear()
            req.output.extend(result.sampled[:req.max_tokens - len(req.output)])
            if result.pooled is not None:
                req.pool_output = result.pooled
            self.cache.trim(req)
            self.cache.cache_blocks(req)
            done = (result.pooled is not None or len(req.output) >= req.max_tokens
                    or req.computed >= self.c.max_length or 0 in result.sampled)
            if done:
                req.status = "FINISHED"
                self.finished.append(req.request_id)
                self.running.remove(req)
                self.cache.free(req)

    # 使旧结果失效并终止、移除和释放指定请求。
    def abort(self, request_id):
        req = self.requests[request_id]
        req.epoch += 1
        req.status = "FINISHED"
        self.finished.append(request_id)
        for queue in (self.running, self.waiting):
            if req in queue:
                queue.remove(req)
        # 真正异步设备仍在读写时，应等 completion event 再释放；引擎负责 drain。
        self.cache.free(req)
