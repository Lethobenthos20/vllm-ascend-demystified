"""同一个模型的 MTP 辅助层，不引入第二个模型家族。
草稿只能在 target 验证后成为输出；target 还要计算 bonus 位置。
"""
class MTPSpeculator:
    def __init__(self, config, backend):
        self.c, self.b = config, backend

    def propose(self, target_hidden, last_token):
        state = target_hidden
        for step in range(self.c.speculative_tokens):
            emb = self.b.emit("MTP.shared_token_embedding", last_token)
            h = self.b.emit("MTP.per_branch_norm_and_fc_hidden", state)
            e = self.b.emit("MTP.norm_and_fc_embedding", emb)
            fused = self.b.emit("MTP.broadcast_add_embedding_to_HC_branches", h, e)
            state = self.b.emit("MTP.auxiliary_decoder_layer", fused, step=step,
                                cache="draft cache and tentative recurrent states")
            last_token = self.b.emit("MTP.sample_proposal", state)
        return self.b.emit("MTP.draft_ids_and_probs", last_token, target_hidden)
