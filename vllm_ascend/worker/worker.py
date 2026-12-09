from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.lifecycle import WorkerLifecycle


class NPUWorker:
    def __init__(self, config, backend, rank=0):
        self.lifecycle = WorkerLifecycle(config, backend)
        self.lifecycle.initialize()
        self.runner = NPUModelRunner(config, backend, self.lifecycle, rank)

    def execute_model(self, schedule, intermediate=None, embeddings=None):
        return self.runner.execute_model(schedule, intermediate, embeddings)
