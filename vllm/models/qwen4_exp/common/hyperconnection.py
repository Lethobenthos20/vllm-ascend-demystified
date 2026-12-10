"""HC 保留多路残差；mix 降到 block 输入，combine 将结果注入多路。
真实实现延迟 combine 并融合 norm/mix；此处显式写出数学边界便于阅读。
"""
class HyperConnection:
    # 绑定多路残差操作的符号后端。
    def __init__(self, backend):
        # self.b：符号后端
        self.b = backend

    # 从多路残差计算门控、单路 block 输入和待组合残差。
    def mix(self, streams):
        norms = self.b.emit("HC.per_branch_GemmaRMSNorm", streams)
        gates = self.b.emit("HC.lowrank_dynamic_gates", norms)
        block_input = self.b.emit("HC.mix_streams_to_single", streams, gates)
        residual = self.b.emit("HC.mix_residual_streams", streams, gates)
        return residual, block_input, gates

    # 将 block 输出按门控注入多路残差。
    def combine(self, residual, block_output, gates):
        return self.b.emit("HC.inject_block_output", residual, block_output, gates,
                           formula="new_stream_i = residual_i + injection_i * block_output")
