"""python -m examples.mtp_tail：比较 PR #26599 前后同一批请求的共享图模式。"""
from vllm.config import VllmConfig
from vllm.demo_backend import SymbolicBackend
from vllm.v1.worker.gpu.cudagraph_utils import align_dp_descriptors
from vllm_ascend.compilation.acl_graph import ACLGraphManager
from vllm_ascend.core.recompute_scheduler import schedule_tail


def main():
    config = VllmConfig(graph="FULL_DECODE_ONLY", speculative_tokens=3,
                        graph_request_buckets=(32,), graph_buckets=(128,))
    manager = ACLGraphManager(config, SymbolicBackend())

    def dispatch(widths):
        return manager.dispatch(sum(widths), False, len(widths), widths)

    # 其余三个 DP 已经等宽。只改变一个 DP 的最后一条请求。
    peers = [dispatch([4] * n) for n in (32, 30, 32)]
    print("提示长度  对齐前→后  旧版总行/组模式  PR总行/组模式")
    for length, clipped in [(131069, 4), (131070, 3), (131071, 2), (131072, 1), (131124, 4)]:
        results = []
        for restore in (False, True):
            before, after, slots = schedule_tail(length, restore=restore)
            assert (before, after) == (4, clipped)
            widths = [4] * 31 + [1 + len(slots)]
            group = align_dp_descriptors(peers + [dispatch(widths)])
            expected = "FULL" if restore or clipped == 4 else "NONE"
            assert all(d.cg_mode == expected for d in group)
            results.append(f"{sum(widths)}/{group[0].cg_mode}")
        print(length, f"   {before} → {after}      ", *results, sep="  ")

    # 图中四条请求的最小复现。0 行的延后请求不送入 Worker。
    assert dispatch([4, 4, 4, 1]).cg_mode == "NONE"
    assert dispatch([4] * 4).cg_mode == "FULL"
    assert schedule_tail(131072, budget=3) == (0, 0, [])
    assert schedule_tail(131072, model_limit=131075) == (1, 1, [])
    assert schedule_tail(131072, dynamic=True) == (1, 1, [])
    assert schedule_tail(131072, prefill_scheduled=True) == (1, 1, [])
    for k in (1, 2, 3, 4, 8):
        for length in range(512 - k, 514):
            before, after, slots = schedule_tail(length, drafts=k)
            assert (after < before) == (512 - k < length <= 512)
            assert slots == [-1] * k

    # 不能越过显式阈值或提示末尾强制检查点。关闭对齐时本来就保留完整窗口。
    assert schedule_tail(131072, threshold=2) == (2, 1, [])
    assert schedule_tail(131072, shared_boundary=131072) == (4, 1, [])
    assert schedule_tail(131072, has_encoder_inputs=True)[2] == []
    for option in ({"has_mamba": False}, {"prefix_caching": False}):
        assert schedule_tail(131072, **option) == (4, 4, [-1] * 3)


if __name__ == "__main__":
    main()
