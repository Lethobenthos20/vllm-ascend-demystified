"""策略接到同一 verifier；DSpark/DFlash 是辅助草稿机制，不添加第二个模型家族。
这里只画匹配 checkpoint 的计算骨干，toy IDs/probs 显式固定，非训练权重预测。
"""
from dataclasses import dataclass
from vllm.v1.spec_decode.mtp import MTPSpeculator


@dataclass
class Proposal:
    # self.ids：候选 token
    ids: list[int]
    # self.confidence：接受置信度
    confidence: list[float]


class Speculator:
    # 建立投机策略入口、MTP 组件和历史响应语料。
    def __init__(self, config, backend):
        # self.c：配置
        # self.b：符号后端
        self.c, self.b = config, backend
        # self.mtp：MTP 组件
        self.mtp = MTPSpeculator(config, backend)
        # self.corpus：历史语料
        self.corpus = []

    # 按选定方法生成草稿骨干或查找历史延续，并返回候选与置信度。
    def propose(self, target_streams, taps, last_token, history):
        k, method = self.c.speculative_tokens, self.c.speculative_method
        if method == "mtp":
            self.mtp.propose(target_streams, last_token)
        elif method == "dflash":
            context = self.b.emit("DFlash.project_target_aux_features", taps,
                                  ownership="draft context KV independent from target KV")
            masked = self.b.emit("DFlash.anchor_plus_mask_slots", last_token, width=k + 1)
            block = self.b.emit("DFlash.parallel_block_drafter", masked, context,
                                attention="context + block mask defined by matching draft checkpoint")
            self.b.emit("DFlash.sample_all_draft_positions", block, count=k)
        elif method == "dspark":
            context = self.b.emit("DSpark.mean_pool_aux_layers_then_main_proj", taps)
            heads = self.b.emit("DSpark.parallel_backbone", context, last_token, width=k + 1)
            base = self.b.emit("DSpark.base_logits_for_all_positions", heads)
            previous = last_token
            for position in range(k):
                bias = self.b.emit("DSpark.Markov_head", heads, previous, position=position)
                previous = self.b.emit("DSpark.sample_corrected_logits", base, bias,
                                       remap="draft vocab -> target vocab before probabilistic rejection")
            self.b.emit("DSpark.confidence_head_or_online_estimator", heads)
        else:
            # ngram/suffix 不加载神经草稿模型；从历史中寻找可继续的相同后缀。
            sources = [history] + (self.corpus if method == "suffix" else [])
            for width in range(min(4, len(history)), 0, -1):
                suffix = history[-width:]
                for source in sources:
                    for start in range(len(source) - width - 1, -1, -1):
                        if source[start:start + width] == suffix:
                            ids = source[start + width:start + width + k]
                            self.b.emit("HistoryDraft.lookup", method=method, match_length=width, ids=ids)
                            return Proposal(ids, [0.8] * len(ids))
            return Proposal([], [])
        return Proposal([2] * k, [0.9 ** (i + 1) for i in range(k)])

    # 将已完成请求加入有界历史语料供 suffix 草稿复用。
    def finish_request(self, tokens):
        self.corpus.append(list(tokens))
        self.corpus = self.corpus[-8:]  # 教学版有界 corpus，真实实现有索引/容量管理
