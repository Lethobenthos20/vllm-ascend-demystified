"""组关系与通信位置。一个进程只属于各维度上的一个组。

world = DP × PP × PCP × TP；DCP 在 TP 内部重用 rank。
EP 将同 PP 层的 DP×PCP×TP 展平，不额外乘 world_size。
下面 rank=0 只是阅读视角；真实 executor 在各 rank 启动相同程序。
"""
from itertools import product


class ParallelState:
    def __init__(self, config, backend, rank=0):
        self.c, self.b, self.rank = config.parallel, backend, rank
        self.coords = list(product(range(self.c.dp), range(self.c.pp),
                                   range(self.c.pcp), range(self.c.tp)))
        self.coord = self.coords[rank]

    def ranks(self, axis):
        if axis == "ep":
            return [i for i, coord in enumerate(self.coords) if coord[1] == self.coord[1]]
        dim = {"dp": 0, "pp": 1, "pcp": 2, "tp": 3}[axis]
        return [i for i, coord in enumerate(self.coords)
                if all(coord[j] == self.coord[j] for j in range(4) if j != dim)]

    def collective(self, kind, x, group="tp", **attrs):
        return self.b.emit(f"HCCL.{kind}", x, group=group, **attrs)

    def column_linear(self, x, name, quant):
        # W 按输出通道切；后续操作可直接消费本地 heads，无需立即 all_gather。
        return quant.linear(x, name, shard="output", tp=self.c.tp)

    def row_linear(self, x, name, quant, reduce=True):
        local = quant.linear(x, name, shard="input", tp=self.c.tp)
        if not reduce:
            return local
        return self.collective("all_reduce", local) if self.c.tp > 1 else local

    def shard_sequence(self, x):
        return self.b.emit("SP.shard_token_axis", x, shards=self.c.tp) if self.c.sp else x

    def gather_sequence(self, x):
        return self.collective("all_gather", x, axis="tokens") if self.c.sp else x

    def reduce_sequence(self, x):
        # 代替 row-parallel all_reduce，避免又规约一次。
        return self.collective("reduce_scatter", x, axis="tokens") if self.c.sp else x

    def layer_range(self, count):
        stage = self.coord[1]
        return range(count * stage // self.c.pp, count * (stage + 1) // self.c.pp)

    def merge_dcp_attention(self, partial, local_max, local_sum):
        # 分片 softmax 不能直接平均 O。稳定合并 m/l/O；DCP communicator 位于 TP 内。
        m = self.collective("max", local_max, "dcp")
        factor = self.b.emit("exp", local_max, m, formula="exp(local_max-global_max)")
        numerator = self.collective("sum", self.b.emit("mul", partial, factor), "dcp")
        denominator = self.collective("sum", self.b.emit("mul", local_sum, factor), "dcp")
        return self.b.emit("divide", numerator, denominator)
