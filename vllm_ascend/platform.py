"""平台插件入口来自 setup.py 的 vllm.platform_plugins；配置先于 worker 构造。"""
class NPUPlatform:
    @staticmethod
    def check_and_update_config(config):
        config.validate()
        return "vllm_ascend.worker.worker.NPUWorker"

    @staticmethod
    def register(backend):
        backend.emit("platform.register_oot_ops_and_model",
                     architecture="Qwen4ExpForConditionalGeneration",
                     replace="RMSNorm, linear/quant, QSA/GDN, HC, MoE, graph, KV/EC connectors")
