"""真实系统通过 RPC 发到多个进程。此处顺序记录 PP 各 stage 的符号图。
TP/DP/PCP 只记录 rank0 视角及通信节点；没有启动多进程/多设备。
"""
from concurrent.futures import ThreadPoolExecutor
from vllm_ascend.worker.worker import NPUWorker


class MultiprocExecutor:
    def __init__(self, config, backend):
        self.c, self.b = config, backend
        self.workers = [NPUWorker(config, backend, stage * config.parallel.pcp * config.parallel.tp)
                        for stage in range(config.parallel.pp)]
        self.queue = ThreadPoolExecutor(max_workers=1)
        self.embeddings = {}

    def execute_model(self, schedule, grammar=None):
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

    def take_drafts(self):
        runner = self.workers[-1].runner
        result, runner.next_drafts = runner.next_drafts, {}
        return result

    def shutdown(self):
        self.queue.shutdown(wait=True)
        for worker in self.workers:
            worker.runner.req_states.retire_all()
