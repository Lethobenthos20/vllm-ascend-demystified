"""独立算子讲解页：保留 launch/grid/tile/mask/reduction 的实际 Triton 写法。
依赖 Ascend Triton，阅读 demo 不导入此模块，也没有进行设备验证。
GemmaRMSNorm 使用 (1+weight)，普通 RMSNorm 使用 weight。
"""
import triton
import triton.language as tl


# 每个 program 归一化一个 token 的 hidden 向量并屏蔽 padding。
@triton.jit
def rms_kernel(X, W, Y, H: tl.constexpr, EPS: tl.constexpr,
               GEMMA: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)  # 一 program 处理一个 token 的 hidden 向量
    columns = tl.arange(0, TILE)
    mask = columns < H
    x = tl.load(X + row * H + columns, mask=mask, other=0).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / H  # 分母 H，不是 padding 后的 TILE
    w = tl.load(W + columns, mask=mask, other=0).to(tl.float32)
    if GEMMA:
        w += 1.0
    y = x * tl.rsqrt(variance + EPS) * w
    tl.store(Y + row * H + columns, y, mask=mask)


# 根据 hidden 维度选择 tile 并启动示意 Triton RMSNorm 内核。
def rms_norm(x, weight, out, eps=1e-6, gemma=True):
    tokens, hidden = x.shape
    # HBM -> 本地 tile -> Vector reduce/elementwise -> HBM；大 H 需重新设计 UB 分块。
    rms_kernel[(tokens,)](x, weight, out, hidden, eps, gemma, triton.next_power_of_2(hidden))
    return out
