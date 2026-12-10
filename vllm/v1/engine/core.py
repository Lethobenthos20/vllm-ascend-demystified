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
from vllm.v1.spec_decode.adaptive import allocate_verification
from vllm_ascend.batch_invariant import BatchInvariantPolicy


class EngineCore:
    # 组装平台、调度器、缓存、执行器及异步传输状态。
    def __init__(self, config, backend):
        backend.invariant_policy = None
        if config.batch_invariant:
            backend.invariant_policy = BatchInvariantPolicy()
            backend.emit("BatchInvariant.configure_deterministic_HCCL_and_operator_dispatch")
        resolve_current_platform(config, backend)
        # self.c：配置
        # self.b：符号后端
        self.c, self.b = config, backend
        # self.cache：缓存管理器
        self.cache = KVCacheManager(config, backend)
        scheduler_cls = AsyncScheduler if config.async_scheduling else Scheduler
        # self.scheduler：调度器
        self.scheduler = scheduler_cls(config, self.cache)
        # self.executor：执行器
        self.executor = MultiprocExecutor(config, backend)
        # self.inflight：在途批次
        self.inflight = deque()
        # self.connector：传输连接器
        self.connector = HybridConnector(backend)
        # self.transfer_tickets：传输票据
        self.transfer_tickets = {}

    # 等待执行结果，提交调度状态并准备后续投机和负载均衡。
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
        proposals = self.executor.take_drafts()
        for rid in list(proposals):
            req = self.scheduler.requests[rid]
            if req.status == "FINISHED":
                self.executor.workers[-1].runner.speculator.finish_request(req.tokens)
                del proposals[rid]
        lengths = {rid: len(ids) for rid, ids in proposals.items()}
        if self.c.adaptive_verification and proposals:
            confidence = self.executor.workers[-1].runner.draft_confidence
            # 展示启动 profile 曲线的消费方式，数值是教学曲线，不是 NPU 测量。
            costs = {n: 1.0 + 0.08 * n * n for n in range(1, self.c.token_budget + 1)}
            lengths = allocate_verification({rid: confidence[rid] for rid in proposals}, costs)
            self.b.emit("AdaptiveVerification.per_request_valid_lengths", lengths=lengths,
                        graph="capacity=max_K, valid lengths decided separately")
        for rid, drafts in proposals.items():
            req = self.scheduler.requests[rid]
            req.draft = drafts[:lengths[rid]]
        if self.c.structured_output:
            self.b.emit("grammar.advance_FSM_with_accepted_tokens_only")
        if self.c.eplb:
            p = self.c.parallel
            for worker in self.executor.workers:
                # 符号后端没有数值计数，用显式示例负载演示规划与发布。
                worker.runner.eplb.rebalance(
                    {i: float((i + 1) ** 2) for i in range(self.c.experts)}, p.dp * p.pcp * p.tp)
        return result

    # 完成一次同步调度、执行和结果提交。
    def step(self):
        schedule = self.scheduler.schedule()
        if not schedule.work:
            return []
        grammar = self.b.emit("grammar.build_bitmask") if self.c.structured_output else None
        return self.commit(self.executor.execute_model(schedule, grammar))

    # 填充异步批次队列并按序提交最早完成的批次。
    def step_with_batch_queue(self):
        # 优先填队列，再回收最老批次；页仍由 reserved 持有，不能提前 free。
        scheduled_new = False
        if len(self.inflight) < 2:
            schedule = self.scheduler.schedule()
            if schedule.work:
                scheduled_new = True
                grammar = self.b.emit("grammar.build_bitmask") if self.c.structured_output else None
                self.inflight.append(self.executor.execute_model(schedule, grammar))
        if self.inflight:
            if len(self.inflight) == 2 or self.inflight[0].done() or not scheduled_new:
                return self.commit(self.inflight.popleft())
        return []

    # 先排空在途批次，再安全终止指定请求。
    def abort(self, request_id):
        while self.inflight:
            self.commit(self.inflight.popleft())
        self.scheduler.abort(request_id)

    # 持续驱动调度循环直至全部完成或达到步数上限。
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
