from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.lifecycle import WorkerLifecycle


class NPUWorker:
    # 初始化 NPU 生命周期并创建模型 runner。
    def __init__(self, config, backend, rank=0):
        # self.lifecycle：设备生命周期
        self.lifecycle = WorkerLifecycle(config, backend)
        self.lifecycle.initialize()
        # self.runner：模型执行器
        self.runner = NPUModelRunner(config, backend, self.lifecycle, rank)

    # 将调度输出和可选 PP 中间状态交给 NPU runner。
    def execute_model(self, schedule, intermediate=None, embeddings=None):
        return self.runner.execute_model(schedule, intermediate, embeddings)
