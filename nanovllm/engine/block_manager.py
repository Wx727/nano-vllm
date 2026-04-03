"""
BlockManager —— KV Cache 物理块管理器

核心职责：
  管理 GPU 上 KV Cache 的物理块（Block）分配与回收。
  实现 PagedAttention 的核心思想：像操作系统管理内存页一样管理 KV Cache。

关键设计：
  1. 每个 Block 对应 KV Cache 张量中的一个固定槽位：
     kv_cache[:, :, block_id, :, :, :] （跨所有层共享同一个 block_id）
  2. Prefix Cache：通过 hash 链匹配相同前缀，复用已有的 KV Cache 块
  3. 引用计数：支持多个 Sequence 共享同一物理块（Prefix Cache 命中时）
  4. 块释放后保留 hash 映射：GPU 上的 KV 数据不会被擦除，只要 hash 匹配就能重新激活

术语说明：
  - block_id: 物理块编号，对应 kv_cache 张量第 3 维的索引
  - block_table: 每个 Sequence 持有的物理块 ID 列表，记录其 KV 数据分布在哪些物理块
  - block_size: 每个物理块能存储的 token 数（默认 256）
  - hash 链: 每个块的 hash = xxh64(前一块的 hash + 本块的 token_ids)，形成链式校验
"""
from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:
    """
    物理块（Physical Block）—— KV Cache 的最小管理单元

    每个 Block 对应 kv_cache 张量中一个固定的物理槽位。
    一个 block 可以存储 block_size 个 token 的 K/V 向量（跨所有层）。

    属性:
        block_id:   物理块编号，创建后不变，直接对应 kv_cache[:, :, block_id, :, :, :]
        ref_count:  引用计数，记录有多少个 Sequence 正在使用这个块
                    - 0: 空闲（可被分配或保留 hash 等待复用）
                    - 1: 被一个 Sequence 独占
                    - ≥2: 被多个 Sequence 共享（Prefix Cache 命中时）
        hash:       本块的 hash 值（用于 Prefix Cache 匹配）
                    - -1 表示未满块或新分配的块（不参与 Prefix Cache）
                    - 有效值表示本块已满且 hash 已计算
        token_ids:  本块存储的 token 列表（用于 Prefix Cache 时做内容校验，防止 hash 碰撞）
    """

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0      # 初始空闲
        self.hash = -1          # 未计算 hash
        self.token_ids = []     # 无内容

    def update(self, hash: int, token_ids: list[int]):
        """
        更新块的 hash 和 token_ids（当块被填满时调用）

        注意：即使块被释放（ref_count=0），hash 和 token_ids 也会被保留，
        因为 GPU 上的 KV 数据还在，下次 Prefix Cache 匹配时可以直接复用。
        """
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        """
        重置块状态（被新分配给 cache miss 的 Sequence 时调用）

        ref_count 设为 1（被当前 Sequence 独占），hash 和 token_ids 清空。
        注意：这会使旧的 hash 映射失效——但 hash_to_block_id 中的旧条目不会被主动删除，
        而是在下次查找时通过 token_ids 校验来发现不匹配。
        """
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:
    """
    块管理器 —— 管理所有物理块的分配、回收和 Prefix Cache

    核心数据结构：
        blocks:           所有物理块对象的数组，按 block_id 索引
        hash_to_block_id: Prefix Cache 的核心映射表 {hash值 → block_id}
        free_block_ids:   空闲块 ID 队列（FIFO，从左端取出、右端归还）
        used_block_ids:   正在使用的块 ID 集合

    调用关系：
        - scheduler.schedule() 在 prefill 阶段调用 allocate() 为新 Sequence 分配块
        - scheduler.schedule() 在 decode 阶段调用 may_append() 为生成的新 token 追加块
        - scheduler.postprocess() 在 Sequence 完成时调用 deallocate() 释放块
    """

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        # 预创建所有物理块对象（数量由 allocate_kv_cache() 根据剩余显存计算得出）
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        # Prefix Cache 查找表：hash 值 → block_id
        # 注意：块被释放后，其 hash 条目会被保留（因为 GPU 上 KV 数据还在）
        self.hash_to_block_id: dict[int, int] = dict()
        # 空闲块队列：初始时所有块都是空闲的
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        # 正在使用的块集合（ref_count > 0 的块）
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        """
        计算块的 hash 值（用于 Prefix Cache 匹配）

        hash 链设计：
          hash(block_i) = xxh64(hash(block_{i-1}) || token_ids)
          - 第一个块的 prefix 为 -1（无前驱），hash = xxh64(token_ids)
          - 后续块的 hash 依赖前一块的 hash，形成链式结构
          - 这样即使两个块的 token_ids 完全相同，如果它们的前缀不同，hash 也不同

        参数:
            token_ids: 本块包含的 token 列表（必须是满块，即 len == block_size）
            prefix:    前一个块的 hash 值（-1 表示第一个块）

        返回:
            64位无符号整数 hash 值
        """
        h = xxhash.xxh64()
        if prefix != -1:
            # 将前一块的 hash 值作为前缀参与计算（8字节小端序）
            h.update(prefix.to_bytes(8, "little"))
        # 将 token_ids 转为 numpy 字节数组后计算 hash
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self, block_id: int) -> Block:
        """
        内部方法：从空闲队列中取出一个块并标记为已使用

        前置条件：block_id 必须是空闲的（ref_count == 0）
        操作：reset() → 从 free 移到 used

        被三个地方调用：
          1. allocate() 中 cache miss 时，分配新块（路径 1）
          2. allocate() 中 cache hit 但块已空闲时，重新激活（路径 3）
          3. may_append() 中 decode 阶段需要新块时
        """
        block = self.blocks[block_id]
        assert block.ref_count == 0    # 必须是空闲块
        block.reset()                  # ref_count=1, hash=-1, token_ids=[]
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return self.blocks[block_id]

    def _deallocate_block(self, block_id: int) -> Block:
        """
        内部方法：将一个块归还到空闲队列

        前置条件：ref_count 已经减到 0
        注意：不会清除块的 hash 和 token_ids！
        这是 Prefix Cache 的关键设计——释放后的块仍保留 hash 信息，
        GPU 上的 KV 数据也未被擦除，下次匹配时可以直接复用。
        """
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)    # 从右端归还（FIFO）

    def can_allocate(self, seq: Sequence) -> bool:
        """
        检查是否有足够的空闲块来满足一个新 Sequence 的 prefill 需求

        注意：这是一个保守估计——没有考虑 Prefix Cache 命中可能减少所需块数。
        如果空闲块不够，scheduler 会尝试 preempt（抢占）已有 Sequence。

        仅在 prefill 阶段调用（seq.num_blocks 由 prompt 长度决定，是固定值）。
        """
        return len(self.free_block_ids) >= seq.num_blocks

    def allocate(self, seq: Sequence):
        """
        为一个新 Sequence 分配物理块（prefill 阶段调用）

        遍历 Sequence 的每一个逻辑块，尝试 Prefix Cache 匹配：

        对每个块，有三种分配路径：
          路径 1 - Cache Miss（cache_miss=True）:
            从空闲队列取一个新块，需要重新计算该块的 KV
          路径 2 - Cache Hit + 块正在被其他 Sequence 使用（block_id in used_block_ids）:
            直接增加 ref_count（共享），不需要重新计算 KV
          路径 3 - Cache Hit + 块已空闲但 hash/数据保留（block_id in free_block_ids）:
            重新激活该块（从 free 移到 used），不需要重新计算 KV

        cache_miss 是单向标志：
          一旦某个块 miss，后续所有块都必须 miss（因为 hash 链断了）。
          即使后续块碰巧 hash 匹配，前缀不同也意味着 KV 数据不正确。

        副作用：
          - 填充 seq.block_table（物理块 ID 列表）
          - 更新 seq.num_cached_tokens（Prefix Cache 命中的 token 数）
        """
        assert not seq.block_table    # 新 Sequence，block_table 应为空
        h = -1                        # hash 链的起始值（-1 表示第一个块）
        cache_miss = False            # 是否已发生 cache miss
        for i in range(seq.num_blocks):
            # 获取第 i 个块的 token_ids
            token_ids = seq.block(i)
            # 只有满块才计算 hash（最后一个块可能未满，hash 设为 -1）
            h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1
            # 查找 Prefix Cache
            block_id = self.hash_to_block_id.get(h, -1)
            # 校验：hash 匹配还不够，必须检查 token_ids 内容（防止 hash 碰撞）
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                cache_miss = True     # 一旦 miss，后续全部 miss（单向标志）
            if cache_miss:
                # 路径 1：Cache Miss → 从空闲队列头部取一个新块
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id)
            else:
                # Cache Hit → 跳过这些 token 的计算
                seq.num_cached_tokens += self.block_size
                if block_id in self.used_block_ids:
                    # 路径 2：块正在被其他 Sequence 使用 → 共享（引用计数 +1）
                    block = self.blocks[block_id]
                    block.ref_count += 1
                else:
                    # 路径 3：块已空闲但 KV 数据还在 → 重新激活
                    block = self._allocate_block(block_id)
            # 如果是满块（h != -1），更新块的 hash 和 token_ids，并注册到查找表
            if h != -1:
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id
            # 将物理块 ID 追加到 Sequence 的 block_table
            seq.block_table.append(block_id)

    def deallocate(self, seq: Sequence):
        """
        释放一个 Sequence 占用的所有物理块（Sequence 完成时调用）

        设计要点：
          1. reversed() 倒序释放：优先释放尾部块，保护前缀块
             - 尾部块（通常是未满块）不参与 Prefix Cache（hash=-1），释放无损失
             - 前缀块更可能被其他 Sequence 复用，保留它们对 Prefix Cache 更有利
          2. 引用计数机制：ref_count 减 1，只有减到 0 才真正归还到空闲队列
             - 如果有其他 Sequence 共享同一块（ref_count > 1），不会释放
          3. 释放后不清除 hash 和 token_ids：
             - 块进入空闲队列后，GPU 上的 KV 数据仍然有效
             - hash_to_block_id 中的映射也保留
             - 下次有新 Sequence 匹配到相同前缀时，可以直接复用（路径 3）
        """
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        """
        检查 decode 阶段是否有足够的空闲块来追加一个新 token

        布尔技巧：len(seq) % block_size == 1
          - True（需要 1 个新块）：当前所有块都已满，新 token 需要新块
            例如 block_size=4, len(seq)=5 → 5%4=1 → 需要新块
          - False（需要 0 个块）：最后一个块还有空间
            例如 block_size=4, len(seq)=6 → 6%4=2 → 不需要新块

        结果 True/False 被隐式转为 1/0，与 len(free_block_ids) 比较。
        """
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        """
        Decode 阶段：为 Sequence 追加一个新生成的 token 所需的块管理

        每次 decode 只生成一个 token，有三种情况：

        情况 1 - 需要新块（len(seq) % block_size == 1）：
          最后一个块已满（hash 已计算），需要分配一个新的空块。
          例如 block_size=4, 当前 seq 有 [token0~3][token4~7]，
          新生成 token8 → 8%4=0+1=1 → 需要新块 → block_table 追加新 block_id

        情况 2 - 最后一个块刚好填满（len(seq) % block_size == 0）：
          上次追加 token 后，最后一个块正好满了，需要计算其 hash 并注册到 Prefix Cache。
          例如 block_size=4, 当前 seq 有 [...][token4, token5, token6, token7]
          → 8%4=0 → 计算 hash 并注册

        情况 3 - 最后一个块还有空间（其他情况）：
          无需任何操作，token 将直接通过 slot_mapping 写入当前块的空位。
          例如 block_size=4, 当前 seq 有 [...][token4, token5]
          → 6%4=2 → 什么都不做

        注意：这里只管理块的元数据，实际的 KV 数据写入由 Triton kernel 通过
        slot_mapping 在 Attention 层完成。
        """
        block_table = seq.block_table
        last_block = self.blocks[block_table[-1]]
        if len(seq) % self.block_size == 1:
            # 情况 1：需要新块
            assert last_block.hash != -1    # 上一个块应该已经满了且 hash 已计算
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            block_table.append(block_id)
        elif len(seq) % self.block_size == 0:
            # 情况 2：最后一个块刚好填满 → 计算 hash 并注册到 Prefix Cache
            assert last_block.hash == -1    # 这个块之前还没满，hash 应该还没计算
            token_ids = seq.block(seq.num_blocks-1)
            # 取前一个块的 hash 作为前缀（如果存在的话）
            prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
            h = self.compute_hash(token_ids, prefix)
            last_block.update(h, token_ids)
            self.hash_to_block_id[h] = last_block.block_id
        else:
            # 情况 3：最后一个块还有空间，不需要做任何事
            assert last_block.hash == -1    # 未满块的 hash 应该是 -1
