"""EngineCore 是控制面与执行面的连接处：schedule -> execute -> commit。

异步队列保留 request epoch、在途引用和按序提交。为降低复杂度每请求仅一批
在途，保留 placeholders 对账骨干，同请求多批流水见 README 的异步章节。
"""
from collections import deque
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.platforms import resolve_current_platform
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector import HybridConnector


class EngineCore:
    def __init__(self, config, backend):
        resolve_current_platform(config, backend)
        self.c, self.b = config, backend
        self.cache = KVCacheManager(config)
        scheduler_cls = AsyncScheduler if config.async_scheduling else Scheduler
        self.scheduler = scheduler_cls(config, self.cache)
        self.executor = MultiprocExecutor(config, backend)
        self.inflight = deque()
        self.connector = HybridConnector(backend)
        self.transfer_tickets = {}

    def commit(self, future):
        result = future.result()
        if self.c.role == "prefill":
            for row in result:
                if row.sampled:
                    rid = row.work.request_id
                    self.connector.pin_source(rid, self.cache)
                    self.transfer_tickets[rid] = self.connector.export_prefill(
                        rid, row.work.blocks, row.sampled[0])
        self.scheduler.update_from_output(result)
        for rid, drafts in self.executor.take_drafts().items():
            req = self.scheduler.requests[rid]
            if req.status != "FINISHED":
                req.draft = drafts
        if self.c.structured_output:
            self.b.emit("grammar.advance_FSM_with_accepted_tokens_only")
        if self.c.eplb:
            p = self.c.parallel
            for worker in self.executor.workers:
                # 符号后端没有数值计数，用显式示例负载演示规划与发布。
                worker.runner.eplb.rebalance(
                    {i: float((i + 1) ** 2) for i in range(self.c.experts)}, p.dp * p.pcp * p.tp)
        return result

    def step(self):
        schedule = self.scheduler.schedule()
        if not schedule.work:
            return []
        grammar = self.b.emit("grammar.build_bitmask") if self.c.structured_output else None
        return self.commit(self.executor.execute_model(schedule, grammar))

    def step_with_batch_queue(self):
        # 优先填队列，再回收最老批次；页仍由 reserved 持有，不能提前 free。
        if len(self.inflight) < 2:
            schedule = self.scheduler.schedule()
            if schedule.work:
                grammar = self.b.emit("grammar.build_bitmask") if self.c.structured_output else None
                self.inflight.append(self.executor.execute_model(schedule, grammar))
        if self.inflight:
            if len(self.inflight) == 2 or self.inflight[0].done() or not self.scheduler.waiting:
                return self.commit(self.inflight.popleft())
        return []

    def abort(self, request_id):
        while self.inflight:
            self.commit(self.inflight.popleft())
        self.scheduler.abort(request_id)

    def run(self, max_steps=128, shutdown_on_exit=True):
        try:
            for _ in range(max_steps):
                if not self.scheduler.running and not self.scheduler.waiting and not self.inflight:
                    return
                if self.c.async_scheduling:
                    self.step_with_batch_queue()
                else:
                    self.step()
            raise RuntimeError("No progress: inspect memory capacity, block/chunk budget or connector readiness")
        finally:
            if shutdown_on_exit:
                self.executor.shutdown()
