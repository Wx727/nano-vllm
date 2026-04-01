"""
调度器：管理序列的生命周期，决定每一步哪些序列参与计算。

核心策略：
1. Prefill 优先：优先处理 waiting 队列中的新请求
2. Decode 其次：waiting 为空时，处理 running 队列中的序列
3. 抢占机制：内存不足时释放新序列的 KV Cache，保护老序列
"""

from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs                  # batch 序列数上限
        self.max_num_batched_tokens = config.max_num_batched_tokens  # batch token 数上限
        self.eos = config.eos                                     # EOS token id
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()  # 等待队列：还没 prefill 的序列
        self.running: deque[Sequence] = deque()  # 运行队列：已 prefill，正在 decode 的序列

    def is_finished(self):
        """检查是否所有序列都已完成"""
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        """将新请求加入 waiting 队列"""
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        """
        调度算法：决定本轮计算哪些序列
        
        返回 (序列列表, is_prefill)
        策略：Prefill 优先于 Decode，两者不混合
        """
        scheduled_seqs = []
        num_seqs = 0
        num_batched_tokens = 0

        # ── 阶段一：Prefill（优先级高）──
        while self.waiting and num_seqs < self.max_num_seqs:
            seq = self.waiting[0]  # 看队头（FIFO）
            # 两个约束：1. token 总数 2. KV Cache 块数
            if num_batched_tokens + len(seq) > self.max_num_batched_tokens \
               or not self.block_manager.can_allocate(seq):
                break  # 资源不足，停止添加
            num_seqs += 1
            self.block_manager.allocate(seq)  # 分配 KV Cache 块（含 Prefix Cache 命中检测）
            num_batched_tokens += len(seq) - seq.num_cached_tokens  # 减去缓存命中的部分
            seq.status = SequenceStatus.RUNNING  # WAITING → RUNNING
            self.waiting.popleft()
            self.running.append(seq)
            scheduled_seqs.append(seq)
        if scheduled_seqs:
            return scheduled_seqs, True  # is_prefill = True

        # ── 阶段二：Decode（waiting 为空时执行）──
        while self.running and num_seqs < self.max_num_seqs:
            seq = self.running.popleft()  # 按 FIFO 取出
            # 内层循环：检查能否追加 1 个 token 的 KV Cache，不能则踢掉其他序列腾空间
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())  # 踢掉最晚进来的（LRU 策略）
                else:
                    self.preempt(seq)  # running 空了，连自己也踢掉
                    break
            else:
                # while 正常结束（没被 break）→ 内存够了，可以 decode
                num_seqs += 1
                self.block_manager.may_append(seq)  # 必要时分配新 KV Cache 块
                scheduled_seqs.append(seq)
        assert scheduled_seqs  # 至少要有一条能 decode，否则系统死锁
        self.running.extendleft(reversed(scheduled_seqs))  # 放回 running 队头，保持原顺序
        return scheduled_seqs, False  # is_prefill = False

    def preempt(self, seq: Sequence):
        """
        抢占：释放序列的 KV Cache，回到 waiting 队头
        
        被抢占的序列下次需要重新 prefill（KV Cache 被完全释放）
        放到 waiting 队头（不是队尾）以优先恢复
        """
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
        """
        后处理：追加新 token，检查终止条件
        
        终止条件（满足任一）：
        1. 生成了 EOS token（且 ignore_eos=False）
        2. 生成的 token 数达到 max_tokens 上限
        """
        for seq, token_id in zip(seqs, token_ids):
            seq.append_token(token_id)  # 追加新 token
            if (not seq.ignore_eos and token_id == self.eos) \
               or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)  # 释放 KV Cache
                self.running.remove(seq)            # 从 running 移除
