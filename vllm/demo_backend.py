"""唯一的数值边界。emit 记录语义节点，不计算张量，也不声称调用过 NPU。

读骨干时把 Value 看成 torch.Tensor；将 emit 换成真正算子才有数值语义。
节点按创建顺序编号；trace 给出依赖，便于查看两个特性是否真的发生调用。
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Value:
    id: int
    name: str


class SymbolicBackend:
    def __init__(self):
        self.nodes = []

    def emit(self, name, *inputs, **attrs):
        value = Value(len(self.nodes), name)
        self.nodes.append((value, inputs, attrs))
        return value

    def dump(self):
        for value, inputs, attrs in self.nodes:
            deps = [f"%{x.id}" if isinstance(x, Value) else str(x) for x in inputs]
            print(f"%{value.id} = {value.name}({', '.join(deps)}) {attrs}")
