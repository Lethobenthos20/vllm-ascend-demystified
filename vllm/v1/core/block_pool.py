"""页池：引用计数保护正在使用的页，零引用缓存页仍可命中，也可被淘汰。"""
from dataclasses import dataclass


@dataclass
class Block:
    id: int
    refs: int = 0
    key: object = None


class BlockPool:
    def __init__(self, size):
        self.blocks = [Block(i) for i in range(size)]
        self.cache = {}

    def allocate(self, count):
        free = sorted((b for b in self.blocks if b.refs == 0), key=lambda b: b.key is not None)
        if len(free) < count:
            return None
        chosen = free[:count]
        for b in chosen:
            if b.key is not None:
                self.cache.pop(b.key, None)
            b.key, b.refs = None, 1
        return [b.id for b in chosen]

    def touch(self, ids):
        for i in ids:
            self.blocks[i].refs += 1

    def free(self, ids):
        for i in ids:
            self.blocks[i].refs -= 1
            assert self.blocks[i].refs >= 0

    def publish(self, block_id, key):
        b = self.blocks[block_id]
        # 同一内容并发计算时保留先发布者，另一个页照常随请求释放。
        if key not in self.cache:
            b.key = key
            self.cache[key] = block_id
