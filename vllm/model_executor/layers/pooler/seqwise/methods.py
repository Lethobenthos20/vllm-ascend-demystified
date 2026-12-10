"""Pooler 消费 hidden，不调用 LM head，也不产生下一轮 decode。
LAST 可在最终 chunk 取尾 token；MEAN 必须累计所有有效 token，或禁止分块。
"""
class Pooler:
    # 保存符号后端和序列池化方式。
    def __init__(self, backend, method):
        # self.b：符号后端
        # self.method：池化方式
        self.b, self.method = backend, method

    # 按 LAST、MEAN 或 CLS 汇聚有效 hidden 并记录输出后处理。
    def forward(self, hidden, work):
        if self.method == "LAST":
            value = self.b.emit("Pool.LAST_valid_token", hidden, index=len(work.token_ids) - 1)
        elif self.method == "MEAN":
            # 教学 runner 只在完整 prompt 调用；源码部分 mean 实现拒绝 partial prefill。
            if work.start != 0:
                raise ValueError("MEAN 教学路径要求完整 prompt 在一个 chunk")
            value = self.b.emit("Pool.MEAN_fp32_sum_div_length", hidden, length=len(work.token_ids))
        else:
            value = self.b.emit("Pool.CLS_first_token", hidden)
        return self.b.emit("Pool.optional_head_and_L2_normalize", value)
