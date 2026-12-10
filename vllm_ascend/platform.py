"""平台插件入口来自 setup.py 的 vllm.platform_plugins；配置先于 worker 构造。"""
class NPUPlatform:
    # 校验 Ascend 教学配置并返回对应 worker 入口。
    @staticmethod
    def check_and_update_config(config):
        config.validate()
        return "vllm_ascend.worker.worker.NPUWorker"

    # 记录平台算子、模型、图执行和 connector 的替换注册。
    @staticmethod
    def register(backend):
        backend.emit("platform.register_oot_ops_and_model",
                     architecture="Qwen4ExpForConditionalGeneration",
                     replace="RMSNorm, linear/quant, QSA/GDN, HC, MoE, graph, KV/EC connectors")
