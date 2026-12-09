"""持久状态与批次临时 metadata 分离；Hybrid 状态回滚必须和拒绝采样一致。"""
class ModelState:
    def __init__(self, backend):
        self.b = backend
        self.accepted = {}

    def prepare(self, work, group_metadata=None):
        return self.b.emit("ModelState.bind_request_state", group_metadata, request=work.request_id,
                           begin=work.start, block_table=work.blocks,
                           slot_mapping="block_table[position//B]*B + position%B",
                           state_indices="GDN conv+SSM, PLE conv, indexer partial-group")

    def checkpoint(self, work):
        return self.b.emit("Hybrid.save_verified_state", request=work.request_id, position=work.start)

    def commit(self, work, accepted):
        position = work.start + (1 + accepted if work.draft else len(work.token_ids))
        self.accepted[work.request_id] = position
        self.b.emit("Hybrid.commit_or_restore", request=work.request_id,
                    accepted_position=position,
                    states="GDN conv+SSM / PLE conv / indexer partial group",
                    kv="mask rejected slots; retain accepted prefix only")
