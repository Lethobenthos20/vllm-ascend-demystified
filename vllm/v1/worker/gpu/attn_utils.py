"""同一 KV group 还可以拆成不同 AttentionGroup / metadata builders。
KV group 按分配策略分组；AttentionGroup 按 backend + spec + Q heads 分组。
"""
from dataclasses import dataclass


@dataclass
class AttentionGroup:
    kv_group_id: int
    backend: str
    layer_names: list[str]
    spec: object


def init_attn_backend(cache_config):
    groups = {}
    for name, layer in cache_config.layers.items():
        gid = cache_config.layer_to_group[name]
        key = (gid, layer.backend, layer.spec, layer.num_heads_q)
        group = groups.setdefault(key, AttentionGroup(gid, layer.backend, [], layer.spec))
        group.layer_names.append(name)
    return list(groups.values())


def prepare_attn(backend, work, cache_config, attn_groups, state_slot):
    by_layer = {}
    for group in attn_groups:
        spec = group.spec
        slots = []
        if spec.tokens_per_state:
            for position in range(work.start, work.start + len(work.token_ids)):
                if (position + 1) % spec.tokens_per_state == 0:
                    states_per_page = (spec.block_size + spec.tokens_per_state - 1) // spec.tokens_per_state
                    slots.append(work.blocks[position // spec.block_size] * states_per_page
                                 + (position % spec.block_size) // spec.tokens_per_state)
        meta = backend.emit("MRV2.build_group_metadata", kv_group=group.kv_group_id,
                            attn_backend=group.backend, layers=group.layer_names,
                            block_table=work.blocks, token_slot_mapping=slots,
                            recurrent_state_slot=state_slot if not spec.tokens_per_state else None,
                            indexer="write completed compressed groups only; partial group state carries forward",
                            padding="-1 slot / zero length; never write a dummy token")
        by_layer.update({name: meta for name in group.layer_names})
    return backend.emit("MRV2.metadata_by_layer", *by_layer.values(),
                        layer_to_group=cache_config.layer_to_group)
