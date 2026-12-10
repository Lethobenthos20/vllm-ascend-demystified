"""保留异步 output placeholders 的计数骨干；demo 限制单请求一批在途。
真正同请求跨步流水还要 worker 用设备 sampled IDs 填后续输入，见 README。
"""
from vllm.v1.core.sched.scheduler import Scheduler


class AsyncScheduler(Scheduler):
    # 在基础调度器上增加异步输出占位计数。
    def __init__(self, config, cache):
        super().__init__(config, cache)
        # self.placeholders：输出占位数
        self.placeholders = {}
        # self.dispatched_outputs：在途输出计数
        self.dispatched_outputs = {}

    # 执行基础调度并登记本轮预计输出的占位数。
    def schedule(self):
        output = super().schedule()
        for work in output.work:
            if work.is_prefill and not work.final_prompt_chunk:
                continue
            count = 1 + len(work.draft)
            self.placeholders[work.request_id] = self.placeholders.get(work.request_id, 0) + count
            self.dispatched_outputs[(work.request_id, work.epoch, work.start)] = count
        return output

    # 对账已完成批次的占位数，再提交请求结果。
    def update_from_output(self, results):
        for result in results:
            w = result.work
            reserved = self.dispatched_outputs.pop((w.request_id, w.epoch, w.start), 0)
            # 本示意将被拒绝 placeholders 与接受输出在一个 completion 中一起对账。
            self.placeholders[w.request_id] = max(0, self.placeholders.get(w.request_id, 0) - reserved)
        super().update_from_output(results)
