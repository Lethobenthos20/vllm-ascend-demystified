"""python -m examples.mamba_prefix。演示页命中、状态保存与下一次调度。"""
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.hybrid_prefix import block_hashes, common_prefix
from vllm.v1.core.sched.mamba_tail import split_prefill


def main():
    pool = BlockPool(6)
    keys = list(block_hashes(range(12), 4))
    pages = pool.allocate(5)
    for key, page in zip(keys, pages):
        pool.publish(page, (key, 0))
    # KV 连续到 12，只有 S4。拿到 S8 后，同一个请求就能多复用一页。
    pool.publish(pages[3], (keys[0], 1))
    incoming = list(block_hashes([*range(8), 90, 91, 92, 93], 4))
    assert common_prefix(pool, incoming) == ([0], 3)
    pool.publish(pages[4], (keys[1], 1))
    assert common_prefix(pool, incoming) == ([0, 1], 4)
    assert common_prefix(pool, block_hashes(range(12), 4, ("other",))) == ([], None)
    assert common_prefix(pool, keys, attention_group=2) == ([], None)
    print("命中 8 个 token，KV 页和 S8 页", common_prefix(pool, incoming))

    start = 1000
    for expected in (24, 76):
        width = split_prefill(start, 1100 - start, 512, 1100)
        assert width == expected
        print(f"S({start}) → S({start + width})，调度 {width} 行")
        start += width
    assert start == 1100
    assert split_prefill(1000, 100, 512, 1100, internal_checkpoint=True) == 100
    assert split_prefill(1000, 100, 512, 1100, shared_boundary=1016) == 16
    assert split_prefill(1024, 76, 512, 1100, tail_boundary=1088) == 64
    assert split_prefill(131071, 4, 512, 131071, num_tokens=131072) == 4


if __name__ == "__main__":
    main()
