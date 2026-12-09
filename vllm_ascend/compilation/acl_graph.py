"""编译 -> warmup -> capture -> replay；静态地址与动态内容是两件事。
图执行仍产生同一套符号算子以便阅读，不实际捕获 ACL Graph。
"""
class ACLGraphManager:
    def __init__(self, config, backend):
        self.c, self.b = config, backend
        self.entries = {}

    def dispatch(self, tokens, prefill):
        mode = self.c.graph
        if mode == "FULL_DECODE_ONLY":
            mode = "NONE" if prefill else "FULL"
        bucket = next((n for n in self.c.graph_buckets if n >= tokens), None)
        if bucket is None:
            mode, bucket = "NONE", tokens
        return mode, bucket

    def run(self, descriptor, forward):
        mode, bucket = descriptor
        if mode == "NONE":
            return forward()
        # 真实键还含 uniform query length、request 数等；示意用 mode/bucket。
        key = (mode, bucket)
        static = self.entries.get(key)
        if static is None:
            compiled = self.b.emit("torch.compile.partition", mode=mode,
                                   boundary="PIECEWISE splits unsupported ops; FULL needs capture-safe ops")
            warm = self.b.emit("ACL.warmup_allocate_static_buffers", compiled, capacity=bucket)
            static = self.b.emit("ACL.capture", warm, input_address="stable", output_address="stable")
            self.entries[key] = static
        copied = self.b.emit("ACL.copy_inputs_into_static_buffers", static,
                             padding="invalid slots=-1; mask dummy tokens; keep logical count")
        updated = self.b.emit("ACL.update_attention_parameters", copied,
                              values="seq_lens, block_tables, QSA indices, workspaces")
        self.b.emit("ACL.replay", updated)
        return forward()
