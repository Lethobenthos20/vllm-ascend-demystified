"""调度输出 -> 连续 token 轴 + request 轴 + padding mask。
字段是真实 Python 数据，设备 buffer/复制以符号节点表示。
"""
from dataclasses import dataclass


@dataclass
class InputBatch:
    # self.req_ids：请求标识表
    req_ids: list[str]
    # self.input_ids：输入 token
    input_ids: list[int]
    # self.positions：token 位置
    positions: list[int]
    # self.query_start_loc：查询偏移
    query_start_loc: list[int]
    # self.seq_lens：有效上下文长
    seq_lens: list[int]
    # self.is_padding：填充掩码
    is_padding: list[bool]
    # self.num_tokens：真实 token 数
    num_tokens: int
    # self.num_tokens_after_padding：token 容量
    num_tokens_after_padding: int
    # self.num_reqs：真实请求数
    num_reqs: int
    # self.num_reqs_after_padding：请求容量
    num_reqs_after_padding: int

    # 将 Work 打包成连续 token 数据并补齐图容量与请求 padding。
    @classmethod
    def prepare(cls, schedule, descriptor):
        ids, positions, offsets, lengths = [], [], [0], []
        for work in schedule.work:
            ids.extend(work.token_ids)
            positions.extend(range(work.start, work.start + len(work.token_ids)))
            offsets.append(len(ids))
            lengths.append(work.start + len(work.token_ids))
        real, reqs = len(ids), len(lengths)
        capacity = descriptor.num_tokens
        request_capacity = descriptor.num_reqs or reqs
        assert capacity >= real and request_capacity >= reqs
        ids.extend([0] * (capacity - real))
        positions.extend([0] * (capacity - real))
        lengths.extend([0] * (request_capacity - reqs))
        # padded requests have zero effective length; offsets stay monotonic at real count.
        offsets.extend([real] * (request_capacity - reqs))
        return cls([w.request_id for w in schedule.work], ids, positions, offsets, lengths,
                   [False] * real + [True] * (capacity - real), real, capacity, reqs, request_capacity)


class RequestStates:
    # 初始化请求到持久状态槽的映射与空闲槽列表。
    def __init__(self, backend):
        # self.b：符号后端
        # self.slots：请求状态槽
        # self.free：空闲状态槽
        self.b, self.slots, self.free = backend, {}, []
        # self.next_slot：下一状态槽
        self.next_slot = 0

    # 回收完成请求的槽并为新请求分配持久状态槽。
    def update(self, schedule):
        for rid in schedule.finished:
            if rid in self.slots:
                self.free.append(self.slots.pop(rid))
        for work in schedule.work:
            if work.request_id not in self.slots:
                if self.free:
                    slot = self.free.pop()
                else:
                    slot, self.next_slot = self.next_slot, self.next_slot + 1
                self.slots[work.request_id] = slot
        self.b.emit("MRV2.stage_request_and_block_table_updates", slots=dict(self.slots),
                    state="CPU/GPU mirrors updated before forward; IDs differ from batch indices")

    # 在执行排空后释放全部请求状态映射。
    def retire_all(self):
        self.b.emit("MRV2.release_request_states_after_drain", slots=list(self.slots.values()))
        self.slots.clear()
