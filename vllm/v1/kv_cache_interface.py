"""CacheSpec 描述每层存什么；CacheGroup 描述谁共享分配策略和 block table。
下面 bytes 是缩小模型的演示布局，不是 checkpoint HBM 测量。
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class KVCacheSpec:
    kind: str
    block_size: int
    bytes_per_state: int
    dtype: str
    components: tuple[str, ...]
    tokens_per_state: int = 1  # 0 表示每个 checkpoint 一份状态，而非逐 token K/V
    alignment: int = 256
    dcp_sharded: bool = False

    @property
    def page_size_bytes(self):
        states = ((self.block_size + self.tokens_per_state - 1) // self.tokens_per_state
                  if self.tokens_per_state else 1)
        raw = states * self.bytes_per_state
        return (raw + self.alignment - 1) // self.alignment * self.alignment


@dataclass(frozen=True)
class ManagerConfig:
    policy: str  # append / recurrent_gdn / recurrent_ple
    prefix_cacheable: bool = True


@dataclass(frozen=True)
class KVCacheLayerConfig:
    spec: KVCacheSpec
    manager: ManagerConfig
    backend: str
    num_heads_q: int = 1


@dataclass
class KVCacheGroup:
    id: int
    manager: ManagerConfig
    specs: dict[str, KVCacheSpec]

    @property
    def page_size_bytes(self):
        return sum(spec.page_size_bytes for spec in self.specs.values())


@dataclass
class KVCacheConfig:
    layers: dict[str, KVCacheLayerConfig]
    groups: list[KVCacheGroup]
    layer_to_group: dict[str, int]


def build_cache_config(config):
    layers = {}
    b, h = config.block_size, config.hidden
    for i, kind in enumerate(config.layers):
        if kind == "linear_attention":
            spec = KVCacheSpec("recurrent", b, h * 4 * 2 + h * h * 4, "mixed",
                               ("conv_history", "ssm_matrix"), tokens_per_state=0)
            layers[f"layers.{i}.linear_attn"] = KVCacheLayerConfig(spec, ManagerConfig("recurrent_gdn"), "GDN")
        else:
            spec = KVCacheSpec("attention", b, 2 * h * 2, config.kv_dtype,
                               ("K", "V"), dcp_sharded=config.parallel.dcp > 1)
            layers[f"layers.{i}.self_attn"] = KVCacheLayerConfig(spec, ManagerConfig("append"), "QSA")
            index = KVCacheSpec("indexer", b, h * 2, "bf16", ("compressed_keys",), tokens_per_state=4,
                                dcp_sharded=config.parallel.dcp > 1)
            layers[f"layers.{i}.indexer"] = KVCacheLayerConfig(index, ManagerConfig("append"), "Indexer")
    ple = KVCacheSpec("recurrent", b, h * 4 * 2, "bf16", ("ple_conv_history",), tokens_per_state=0)
    layers["layers.1.ple"] = KVCacheLayerConfig(ple, ManagerConfig("recurrent_ple"), "PLE")
    by_key, mapping = {}, {}
    for name, layer in layers.items():
        key = (layer.manager, layer.spec.block_size, layer.spec.dcp_sharded)
        group = by_key.setdefault(key, KVCacheGroup(len(by_key), layer.manager, {}))
        group.specs[name] = layer.spec
        mapping[name] = group.id
    return KVCacheConfig(layers, list(by_key.values()), mapping)
