"""CacheSpec 描述每层存什么；CacheGroup 描述谁共享分配策略和 block table。
下面 bytes 是缩小模型的演示布局，不是 checkpoint HBM 测量。
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class KVCacheSpec:
    # self.kind：存储类型
    kind: str
    # self.block_size：块 token 数
    block_size: int
    # self.bytes_per_state：状态字节数
    bytes_per_state: int
    # self.dtype：数据类型
    dtype: str
    # self.components：存储分量
    components: tuple[str, ...]
    # self.tokens_per_state：状态覆盖数
    tokens_per_state: int = 1  # 0 表示每个 checkpoint 一份状态，而非逐 token K/V
    # self.alignment：字节对齐
    alignment: int = 256
    # self.dcp_sharded：DCP 分片
    dcp_sharded: bool = False

    # 按状态密度和字节对齐计算单层一页的演示大小。
    @property
    def page_size_bytes(self):
        states = ((self.block_size + self.tokens_per_state - 1) // self.tokens_per_state
                  if self.tokens_per_state else 1)
        raw = states * self.bytes_per_state
        return (raw + self.alignment - 1) // self.alignment * self.alignment


@dataclass(frozen=True)
class ManagerConfig:
    # self.policy：分配策略
    policy: str  # append / recurrent_gdn / recurrent_ple
    # self.prefix_cacheable：前缀可缓存
    prefix_cacheable: bool = True


@dataclass(frozen=True)
class KVCacheLayerConfig:
    # self.spec：缓存规格
    spec: KVCacheSpec
    # self.manager：分配策略
    manager: ManagerConfig
    # self.backend：注意力后端
    backend: str
    # self.num_heads_q：查询头数
    num_heads_q: int = 1


@dataclass
class KVCacheGroup:
    # self.id：编号
    id: int
    # self.manager：分配策略
    manager: ManagerConfig
    # self.specs：各层规格
    specs: dict[str, KVCacheSpec]

    # 汇总该缓存组各层一页占用的演示字节数。
    @property
    def page_size_bytes(self):
        return sum(spec.page_size_bytes for spec in self.specs.values())


@dataclass
class KVCacheConfig:
    # self.layers：各层缓存配置
    layers: dict[str, KVCacheLayerConfig]
    # self.groups：缓存组
    groups: list[KVCacheGroup]
    # self.layer_to_group：层组映射
    layer_to_group: dict[str, int]


# 根据模型层声明生成缓存规格、策略分组和层到组映射。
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
