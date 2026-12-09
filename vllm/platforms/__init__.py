def resolve_current_platform(config, backend):
    # 真实代码通过 Python entry_points 发现插件；示意固定选 Ascend。
    from vllm_ascend.platform import NPUPlatform
    NPUPlatform.register(backend)
    NPUPlatform.check_and_update_config(config)
    return NPUPlatform
