"""python -m examples.kv_page_layout：非连续页表、两种轴序和 K/V 交织。"""
from vllm.v1.core.kv_page_layout import PageGeometry, locate_token
from vllm_ascend.hisparse.page_transfer import pack_host_page


def main():
    for token in (0, 3, 4, 7):
        print(f"token {token}: physical page / offset = {locate_token([7, 2], token, 4)}")
    for heads in (1, 2):
        geometry = PageGeometry(4, heads, 2)
        results = []
        for order in ("HND", "NHD"):
            keys, values = [None] * (4 * heads * 2), [None] * (4 * heads * 2)
            for token in range(4):
                for head in range(heads):
                    for channel in range(2):
                        offset = geometry.offset(token, head, 0, channel, order=order) // 2
                        keys[offset] = f"K{token}.h{head}.d{channel}"
                        values[offset] = f"V{token}.h{head}.d{channel}"
            rows = pack_host_page(keys, values, geometry, source_order=order)
            assert rows[1] == tuple(f"{kv}1.h{h}.d{d}" for h in range(heads)
                                    for kv in ("K", "V") for d in range(2))
            results.append((keys, rows))
            print(f"heads={heads}, source={order}: K page={keys}; Host T1={rows[1]}")
        assert results[0][1] == results[1][1]
        assert (results[0][0] == results[1][0]) == (heads == 1)
    print("PASS: page mapping, head/token order and K/V interleave")


if __name__ == "__main__":
    main()
