"""组关系与通信位置。一个进程只属于各维度上的一个组。

world = DP × PP × PCP × TP；DCP 在 TP 内部重用 rank。
EP 将同 PP 层的 DP×PCP×TP 展平，不额外乘 world_size。
下面 rank=0 只是阅读视角；真实 executor 在各 rank 启动相同程序。
"""
from itertools import product


class ParallelState:
    # 建立当前 rank 的并行坐标和通信依赖。
    def __init__(self, config, backend, rank=0):
        # self.c：并行配置
        # self.b：符号后端
        # self.rank：当前秩
        self.c, self.b, self.rank = config.parallel, backend, rank
        # self.coords：秩坐标表
        self.coords = list(product(range(self.c.dp), range(self.c.pp),
                                   range(self.c.pcp), range(self.c.tp)))
        # self.coord：当前坐标
        self.coord = self.coords[rank]

    # 列出当前 rank 所在指定并行组的成员。
    def ranks(self, axis):
        if axis == "ep":
            return [i for i, coord in enumerate(self.coords) if coord[1] == self.coord[1]]
        dim = {"dp": 0, "pp": 1, "pcp": 2, "tp": 3}[axis]
        return [i for i, coord in enumerate(self.coords)
                if all(coord[j] == self.coord[j] for j in range(4) if j != dim)]

    # 记录指定通信组上的集合通信节点。
    def collective(self, kind, x, group="tp", **attrs):
        return self.b.emit(f"HCCL.{kind}", x, group=group, **attrs)

    # 调用按输出通道分片的线性投影。
    def column_linear(self, x, name, quant):
        # W 按输出通道切；后续操作可直接消费本地 heads，无需立即 all_gather。
        # 数学 Wq[D,A/p]：X[T,D] -> Q_local[T,A/p]。
        # GQA 的 Wk/Wv 输出宽度按 KV heads 计算，不能一律写成 A/p。
        return quant.linear(x, name, shard="output", tp=self.c.tp)

    # 调用按输入通道分片的投影并按需规约部分和。
    def row_linear(self, x, name, quant, reduce=True):
        # O 投影：[T,A/p] @ [A/p,D] -> [T,D] 部分和；通信的是激活，非权重。
        # 维度与 PCP 对照见本目录 README.md、../../docs/tp-pcp-qkv.md（仓库专题）。
        local = quant.linear(x, name, shard="input", tp=self.c.tp)
        if not reduce:
            return local
        return self.collective("all_reduce", local) if self.c.tp > 1 else local

    # 在启用 SP 时将激活按 token 轴分片。
    def shard_sequence(self, x):
        return self.b.emit("SP.shard_token_axis", x, shards=self.c.tp) if self.c.sp else x

    # 在启用 SP 时收集各 rank 的 token 激活。
    def gather_sequence(self, x):
        return self.collective("all_gather", x, axis="tokens") if self.c.sp else x

    # 在启用 SP 时规约激活并散回本地 token 分片。
    def reduce_sequence(self, x):
        # 代替 row-parallel all_reduce，避免又规约一次。
        return self.collective("reduce_scatter", x, axis="tokens") if self.c.sp else x

    # 返回当前 PP 段负责计算的模型层范围。
    def layer_range(self, count):
        stage = self.coord[1]
        return range(count * stage // self.c.pp, count * (stage + 1) // self.c.pp)

    # 用稳定 softmax 统计合并各 DCP 分片的注意力结果。
    def merge_dcp_attention(self, partial, local_max, local_sum):
        # 分片 softmax 不能直接平均 O。稳定合并 m/l/O；DCP communicator 位于 TP 内。
        m = self.collective("max", local_max, "dcp")
        factor = self.b.emit("exp", local_max, m, formula="exp(local_max-global_max)")
        numerator = self.collective("sum", self.b.emit("mul", partial, factor), "dcp")
        denominator = self.collective("sum", self.b.emit("mul", local_sum, factor), "dcp")
        return self.b.emit("divide", numerator, denominator)
