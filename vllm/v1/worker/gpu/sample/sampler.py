"""采样数学骨干：repetition penalty -> temperature -> top-k -> top-p。
本仓输入为固定玩具 logits；真实 runner 在设备上对模型 logits 批量处理。
"""
import math


# 依次应用重复惩罚、温度、top-k 和 top-p 并归一化概率。
def sampling_distribution(logits, params, history=()):
    scores = list(logits)
    for token in set(history):
        if 0 <= token < len(scores):
            scores[token] = (scores[token] / params.repetition_penalty if scores[token] > 0
                             else scores[token] * params.repetition_penalty)
    if params.temperature > 0:
        scores = [x / params.temperature for x in scores]
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    keep = order if params.top_k == -1 else order[:params.top_k]
    peak = max(scores[i] for i in keep)
    weights = {i: math.exp(scores[i] - peak) for i in keep}
    total = sum(weights.values())
    cumulative, nucleus = 0.0, []
    for token in keep:
        nucleus.append(token)
        cumulative += weights[token] / total
        if cumulative >= params.top_p:
            break  # 保留使累计概率达到阈值的那个 token
    mass = sum(weights[i] for i in nucleus)
    return [weights.get(i, 0.0) / mass if i in nucleus else 0.0 for i in range(len(scores))]
