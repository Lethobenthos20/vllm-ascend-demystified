"""混合 batch 的 QSA 路由；Union prefill 的并集只扩大候选，不取消因果 mask。"""
def build_request_plan(works):
    offset, plan = 0, []
    for work in works:
        end = offset + len(work.token_ids)
        plan.append((offset, end, work.is_prefill))
        offset = end
    return plan


def dispatch_qsa(backend, query, physical_rows, prefill):
    if prefill:
        union = backend.emit("QSA.Union_prefill_candidates", physical_rows,
                             rule="union within request only; no cross-request rows")
        return backend.emit("Ascend.Union_GBSA_prefill", query, union,
                            mask="per-query selected groups + causal visibility + valid rows")
    return backend.emit("Ascend.GBSA_sparse_attention", query, physical_rows,
                        mask="per-query groups + incomplete causal tail")
