"""唯一的数值边界。emit 记录语义节点，不计算张量，也不声称调用过 NPU。

读骨干时把 Value 看成 torch.Tensor；将 emit 换成真正算子才有数值语义。
节点按创建顺序编号；trace 给出依赖，便于查看两个特性是否真的发生调用。
"""
from dataclasses import dataclass
from threading import Lock


@dataclass(frozen=True)
class Value:
    # self.id：编号
    id: int
    # self.name：名称
    name: str


class SymbolicBackend:
    # 初始化符号节点记录、算子策略和线程锁。
    def __init__(self):
        # self.nodes：节点记录
        self.nodes = []
        # self.invariant_policy：不变性策略
        self.invariant_policy = None
        # self.lock：节点锁
        self.lock = Lock()  # 异步 CPU/worker 都可能记录节点，分配 ID 与 append 要一起完成

    # 记录一个带输入依赖的符号操作并返回节点引用。
    def emit(self, name, *inputs, **attrs):
        if self.invariant_policy is not None:
            name, attrs = self.invariant_policy.select(name, attrs)
        with self.lock:
            value = Value(len(self.nodes), name)
            self.nodes.append((value, inputs, attrs))
        return value

    # 按记录顺序打印符号操作及其依赖。
    def dump(self):
        for value, inputs, attrs in self.nodes:
            deps = [f"%{x.id}" if isinstance(x, Value) else str(x) for x in inputs]
            print(f"%{value.id} = {value.name}({', '.join(deps)}) {attrs}")
