"""真实系统通过 RPC 发到多个进程。此处顺序记录 PP 各 stage 的符号图。
TP/DP/PCP 只记录 rank0 视角及通信节点；没有启动多进程/多设备。
"""
from concurrent.futures import ThreadPoolExecutor
from vllm_ascend.worker.worker import NPUWorker


class MultiprocExecutor:
    # 创建各 PP 段的 worker 和串行提交任务的线程池。
    def __init__(self, config, backend):
        # self.c：配置
        # self.b：符号后端
        self.c, self.b = config, backend
        # self.workers：分段工作器
        self.workers = [NPUWorker(config, backend, stage * config.parallel.pcp * config.parallel.tp)
                        for stage in range(config.parallel.pp)]
        # self.queue：执行线程池
        self.queue = ThreadPoolExecutor(max_workers=1)
        # self.embeddings：请求嵌入
        self.embeddings = {}

    # 异步提交包含各 PP 段执行和末段采样的任务。
    def execute_model(self, schedule, grammar=None):
        # 顺序展开 PP 各段，采样或池化后广播并提交接受状态。
        def run():
            intermediate = None
            for stage, worker in enumerate(self.workers):
                intermediate = worker.execute_model(schedule, intermediate, self.embeddings)
                if stage < len(self.workers) - 1:
                    self.b.emit("PP.send_recv_intermediate", stage=stage,
                                payload="materialized HC streams, full token axis, separate token metadata")
            runner = self.workers[-1].runner
            result = runner.pool() if self.c.task == "pool" else runner.sample_tokens(grammar)
            if len(self.workers) > 1:
                self.b.emit("PP.broadcast_sampled_and_accepted_counts", result="all stages advance identical states")
                for worker in self.workers[:-1]:
                    for row in result:
                        worker.runner.state.commit(row.work, row.accepted_drafts)
            return result
        return self.queue.submit(run)

    # 取走末段 runner 产生的下一轮草稿并清空暂存。
    def take_drafts(self):
        runner = self.workers[-1].runner
        result, runner.next_drafts = runner.next_drafts, {}
        return result

    # 等待执行队列结束并释放所有 worker 请求状态。
    def shutdown(self):
        self.queue.shutdown(wait=True)
        for worker in self.workers:
            worker.runner.req_states.retire_all()
