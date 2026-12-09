"""调度输出 -> 连续 token 轴 + request 轴 + padding mask。
字段是真实 Python 数据，设备 buffer/复制以符号节点表示。
"""
from dataclasses import dataclass


@dataclass
class InputBatch:
    req_ids: list[str]
    input_ids: list[int]
    positions: list[int]
    query_start_loc: list[int]
    seq_lens: list[int]
    is_padding: list[bool]
    num_tokens: int
    num_tokens_after_padding: int
    num_reqs: int
    num_reqs_after_padding: int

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
    def __init__(self, backend):
        self.b, self.slots, self.free = backend, {}, []
        self.next_slot = 0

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

    def retire_all(self):
        self.b.emit("MRV2.release_request_states_after_drain", slots=list(self.slots.values()))
        self.slots.clear()
