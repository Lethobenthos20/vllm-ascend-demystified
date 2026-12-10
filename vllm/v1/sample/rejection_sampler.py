"""拒绝采样的数值原理，独立于 NPU 内核。此文件没有测试代码。
target_probs[i] 是给定前 i 个草稿的 target 分布，多一个 bonus 分布。
"""
import random


# 按给定离散概率分布随机抽取一个 token。
def draw(probs, rng):
    u, total = rng.random(), 0.0
    for token, probability in enumerate(probs):
        total += probability
        if u < total:
            return token
    return len(probs) - 1


# 逐位置验证草稿，拒绝时采 correction，全接受时采 bonus。
def rejection_sample(draft, draft_probs, target_probs, greedy=False, rng=None):
    rng = rng or random.Random()
    accepted = []
    for i, token in enumerate(draft):
        p, q = target_probs[i], draft_probs[i]
        if greedy:
            best = max(range(len(p)), key=p.__getitem__)
            if best != token:
                return accepted + [best], len(accepted)
        else:
            ratio = min(1.0, p[token] / q[token]) if q[token] else 1.0
            if rng.random() >= ratio:
                residual = [max(a - b, 0.0) for a, b in zip(p, q)]
                mass = sum(residual)
                recovery = [x / mass for x in residual] if mass else p
                return accepted + [draw(recovery, rng)], len(accepted)
        accepted.append(token)
    bonus = target_probs[len(draft)]
    token = max(range(len(bonus)), key=bonus.__getitem__) if greedy else draw(bonus, rng)
    return accepted + [token], len(accepted)
