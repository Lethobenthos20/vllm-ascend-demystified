"""EPLB 改变物理放置/副本，router 的逻辑专家和模型函数保持一致。

此处用贪心放置说明机制；上游 Stair 有窗口统计、风险和迁移成本策略。
"""
class EPLBState:
    # 初始化逻辑专家的物理放置映射及其版本。
    def __init__(self, config, backend):
        # self.c：配置
        # self.b：符号后端
        self.c, self.b = config, backend
        # self.physical_to_logical：专家放置表
        self.physical_to_logical = list(range(config.experts))
        # self.version：映射版本
        self.version = 0

    # 把逻辑专家选择映射到当前版本的物理专家副本。
    def route(self, logical_ids):
        return self.b.emit("EPLB.logical_to_physical", logical_ids,
                           placement=self.physical_to_logical, version=self.version,
                           replicas="choose one replica, never count twice")

    # 记录有效 token 的专家负载并排除 padding 或 dummy。
    def record(self, ids):
        if self.c.eplb:
            self.b.emit("EPLB.record_valid_token_load", ids, exclude="padding/dummy")

    # 按示例负载规划副本与放置，迁移完成后发布新映射。
    def rebalance(self, loads, ranks, redundant=0):
        # 先规划、副本复制与 scales 迁移完成，再在统一 step 边界发布映射。
        copies = list(range(self.c.experts))
        assert (self.c.experts + redundant) % ranks == 0
        for _ in range(redundant):
            copies.append(max(loads, key=lambda e: loads[e] / copies.count(e)))
        bins, totals = [[] for _ in range(ranks)], [0.0] * ranks
        for expert in sorted(copies, key=lambda e: loads[e] / copies.count(e), reverse=True):
            feasible = [i for i in range(ranks) if len(bins[i]) < len(copies) // ranks]
            dst = min(feasible, key=lambda i: totals[i])
            bins[dst].append(expert)
            totals[dst] += loads[expert] / copies.count(expert)
        new = [e for group in bins for e in group]
        migrated = self.b.emit("EPLB.migrate_weights_and_quant_scales", old=self.physical_to_logical, new=new)
        self.b.emit("EPLB.wait_and_publish_at_step_boundary", migrated)
        self.physical_to_logical, self.version = new, self.version + 1
