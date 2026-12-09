"""量化选择发生在层构造/加载时，运行时 apply 消费已打包权重与 scale。"""
class Quantization:
    def __init__(self, config, backend):
        self.c, self.b = config, backend

    def process_weights_after_loading(self, name):
        return self.b.emit("weights.pack", name, method=self.c.quant,
                           contents="weight + channel/group scales + optional zero_point",
                           layout="backend selected ND/NZ")

    def linear(self, x, name, **sharding):
        if self.c.quant == "W8A8_DYNAMIC":
            # a_t = max(abs(x_t))/127；int8×int8 -> int32 -> BF16。
            scale = self.b.emit("max_abs_per_token/127", x)
            qx = self.b.emit("round_clamp_int8", x, scale)
            y = self.b.emit("npu_quant_matmul", qx, name, scale,
                            dequant="int32_acc * activation_scale * weight_scale", **sharding)
        elif self.c.quant in ("W8A16", "W4A16"):
            y = self.b.emit("weight_quant_batchmatmul", x, name,
                            method=self.c.quant, scales="per-group", **sharding)
        else:
            y = self.b.emit("matmul_bf16", x, name, **sharding)
        if self.c.lora:
            a = self.b.emit("LoRA.A", x, adapter="request adapter", rank="small r")
            delta = self.b.emit("LoRA.B", a, scale="alpha/r", sharding=sharding)
            y = self.b.emit("add", y, delta)
        return y

    def cache_write(self, kv):
        # 权重量化与 KV 量化独立；GDN recurrent state 不由此隐式转成 int8。
        if self.c.kv_dtype == "bf16":
            return kv
        scale = self.b.emit("KV.scale", kv)
        return self.b.emit("KV.quantize_with_scale", kv, scale, dtype=self.c.kv_dtype)
