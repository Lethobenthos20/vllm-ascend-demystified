# RFork 暖启动权重加载

Status: current

[rfork_loader.py](rfork_loader.py) 接在 `NPUWorker → WorkerLifecycle.initialize → loader`。RFork 通过外部 planner 选兼容 seed，用 YuanRong TransferEngine 拉取权重；它不是复制请求调度状态、KV cache 或进程。

核心顺序：本地构造参数结构→准备 tensor layout→注册目的内存→按配置指纹、tensor inventory 和 shard topology 建 seed key→获取 lease→传输→完成→归还 lease→可选发布本实例 seed/heartbeat。

没有 seed 或可重试阶段失败时，先释放注册内存和 seed service，再走默认 loader。若清理失败，不能再分配另一份模型，必须停止启动。已加载模型的 seed 广告失败不应使推理权重失效。MTP draft 若全部使用 target 已持有的权重，走 `shared_target`，跳过注册/传输/再处理。

本仓 planner、lease、传输与 heartbeat 都记录成符号节点；`seed_available`/`cleanup_succeeds` 显式控制示意分支，没有后台服务。EPLB 等可变权重条件走 bypass；生产还包括 sleep 和在线权重传输等条件。

- [官方 RFork 指南](https://docs.vllm.ai/projects/ascend/zh-cn/latest/user_guide/feature_guide/rfork.html)
- [固定提交的完整协议与限制](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/docs/source/user_guide/feature_guide/rfork.md)
- [loader 源码](https://github.com/vllm-project/vllm-ascend/blob/cccd7e7fc6b33d043213679be8b239e3f7a0d047/vllm_ascend/model_loader/rfork/rfork_loader.py)
