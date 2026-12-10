"""变长投机的骨干：候选长度 K 与本轮实际验证长度不是同一个数。
用 survival probability 在请求之间分配预算；cost 曲线由启动 profiling 提供。
此处枚举合法前缀长度，避免把“前一位置未验证、后一位置却验证”排进预算。
"""
from itertools import product


# 按生存概率和教学成本曲线分配各请求的验证前缀长度。
def allocate_verification(confidences, cost_by_tokens):
    requests = list(confidences)
    survival = {}
    for rid, probabilities in confidences.items():
        running, prefix = 1.0, [0.0]
        for probability in probabilities:
            running *= probability
            prefix.append(prefix[-1] + running)
        survival[rid] = prefix
    best, best_rate = {rid: 0 for rid in requests}, -1.0
    # 仅用于几请求的可读 demo。生产用并行选择/预算搜索，不能用指数枚举。
    for lengths in product(*(range(len(confidences[rid]) + 1) for rid in requests)):
        tokens = len(requests) + sum(lengths)  # 每请求至少 target anchor/bonus 位置
        if tokens not in cost_by_tokens:
            continue
        expected = len(requests) + sum(survival[rid][k] for rid, k in zip(requests, lengths))
        rate = expected / cost_by_tokens[tokens]
        if rate > best_rate:
            best, best_rate = dict(zip(requests, lengths)), rate
    return best
