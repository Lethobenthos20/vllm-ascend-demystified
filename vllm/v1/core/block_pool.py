"""页池：引用计数保护正在使用的页，零引用缓存页仍可命中，也可被淘汰。"""
from dataclasses import dataclass


@dataclass
class Block:
    # self.id：编号
    id: int
    # self.refs：引用数
    refs: int = 0
    # self.key：缓存键
    key: object = None


class BlockPool:
    # 创建物理页集合与前缀缓存索引。
    def __init__(self, size):
        # self.blocks：物理页
        self.blocks = [Block(i) for i in range(size)]
        # self.cache：前缀页索引
        self.cache = {}

    # 从零引用页中分配指定数量的页并清理被淘汰缓存键。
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

    # 增加指定页的引用计数以阻止回收。
    def touch(self, ids):
        for i in ids:
            self.blocks[i].refs += 1

    # 减少指定页的引用计数并检查是否发生重复释放。
    def free(self, ids):
        for i in ids:
            self.blocks[i].refs -= 1
            assert self.blocks[i].refs >= 0

    # 将已计算页与前缀键关联以供后续请求复用。
    def publish(self, block_id, key):
        b = self.blocks[block_id]
        # 同一内容并发计算时保留先发布者，另一个页照常随请求释放。
        if key not in self.cache:
            b.key = key
            self.cache[key] = block_id
