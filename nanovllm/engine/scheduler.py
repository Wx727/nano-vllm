"""
调度器：管理序列的生命周期，决定每一步哪些序列参与计算。

核心策略（Chunked Prefill 模式）：
1. 先安排 decode 请求（每个只占 1 个 token，保证低延迟）
2. 剩余 token 预算分给 prefill（可以只 prefill 一个 chunk，不必一次做完）
3. prefill 和 decode 可以在同一个 batch 中混合执行

非 Chunked Prefill 模式（原始逻辑）：
1. Prefill 优先：优先处理 waiting 队列中的新请求
2. Decode 其次：waiting 为空时，处理 running 队列中的序列
3. prefill 和 decode 互斥，不混合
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
        self.enable_chunked_prefill = config.enable_chunked_prefill  # 是否启用 Chunked Prefill
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()  # 等待队列：还没 prefill（或部分 prefill）的序列
        self.running: deque[Sequence] = deque()  # 运行队列：已完成 prefill，正在 decode 的序列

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

        Chunked Prefill 模式：
          1. 先安排所有 running 中的 decode 请求（每个 1 token）
          2. 剩余 token 预算分给 waiting 中的 prefill 请求
          3. prefill 可以只做一部分（chunk），下次继续
          4. 返回混合 batch，is_prefill=True（统一走 prefill 路径）

        非 Chunked Prefill 模式（原始逻辑）：
          Prefill 优先于 Decode，两者不混合
        """
        if self.enable_chunked_prefill:
            return self._schedule_chunked()
        else:
            return self._schedule_default()

    def _schedule_default(self):
        """原始调度逻辑：prefill 和 decode 互斥"""
        scheduled_seqs = []
        num_seqs = 0
        num_batched_tokens = 0

        # ── 阶段一：Prefill（优先级高）──
        while self.waiting and num_seqs < self.max_num_seqs:
            seq = self.waiting[0]
            if num_batched_tokens + len(seq) > self.max_num_batched_tokens \
               or not self.block_manager.can_allocate(seq):
                break
            num_seqs += 1
            self.block_manager.allocate(seq)
            num_batched_tokens += len(seq) - seq.num_cached_tokens
            seq.status = SequenceStatus.RUNNING
            seq.num_computed_tokens = seq.num_prompt_tokens  # 一次性 prefill 完成
            self.waiting.popleft()
            self.running.append(seq)
            scheduled_seqs.append(seq)
        if scheduled_seqs:
            return scheduled_seqs, True

        # ── 阶段二：Decode ──
        while self.running and num_seqs < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                num_seqs += 1
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def _schedule_chunked(self):
        """
        Chunked Prefill 调度逻辑：prefill 和 decode 混合调度

        核心思路：
          token_budget = max_num_batched_tokens（比如 16384）

          步骤 1：先安排所有 running 中的 decode 请求
            每个 decode 请求只占 1 个 token，但必须优先保证（保证在线请求低延迟）
            token_budget -= decode 请求数

          步骤 2：剩余 token_budget 分给 waiting 中的 prefill 请求
            对每个 waiting 请求，计算本次能处理多少 token（chunk_size）
            chunk_size = min(剩余预算, 该序列剩余未计算的 prompt token 数)
            如果 chunk_size 能把整个 prompt 做完 → 序列进入 running 准备 decode
            否则 → 序列留在 waiting，下次继续

          步骤 3：返回混合 batch
            统一走 prefill 路径（Flash Attention varlen 模式，每个 seq 的 seqlen_q 不同）
        """
        prefill_seqs = []      # 本轮要 prefill（或 chunk prefill）的序列
        decode_seqs = []       # 本轮要 decode 的序列
        num_seqs = 0
        num_batched_tokens = 0

        # ── 步骤 1：安排 decode 请求（每个 1 token）──
        remaining_running = deque()
        while self.running and num_seqs < self.max_num_seqs:
            seq = self.running.popleft()
            # 检查是否有空间追加新 token（可能需要新 block）
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    # 连自己都放不下，只能抢占自己
                    self.preempt(seq)
                    break
            else:
                num_seqs += 1
                num_batched_tokens += 1    # decode 每个 seq 只占 1 token
                self.block_manager.may_append(seq)
                decode_seqs.append(seq)
                continue
        # 把 decode 序列放回 running（保持原顺序）
        self.running.extendleft(reversed(decode_seqs))

        # ── 步骤 2：用剩余 token 预算安排 prefill 请求 ──
        while self.waiting and num_seqs < self.max_num_seqs:
            seq = self.waiting[0]

            # 首次 prefill 这个序列：需要分配 block
            if not seq.block_table:
                if not self.block_manager.can_allocate(seq):
                    break   # block 不够，等下次
                self.block_manager.allocate(seq)

            # 计算本次 chunk 大小
            budget_left = self.max_num_batched_tokens - num_batched_tokens
            if budget_left <= 0:
                break

            # 还需要计算的 prompt token 数
            # num_computed_tokens：之前 chunk 已算的 + 首次 allocate 时 Prefix Cache 命中的
            # 首次 prefill 时，num_computed_tokens=0，但 num_cached_tokens 可能 > 0（Prefix Cache）
            # 这里把 cached 也算作已计算（不需要再算了）
            remaining_prompt = seq.num_prompt_tokens - max(seq.num_computed_tokens, seq.num_cached_tokens)
            if remaining_prompt <= 0:
                # 极端情况：整个 prompt 都被 Prefix Cache 命中了
                seq.num_computed_tokens = seq.num_prompt_tokens
                seq.chunked_prefill_end = seq.num_prompt_tokens
                seq.status = SequenceStatus.RUNNING
                num_seqs += 1
                self.waiting.popleft()
                self.running.append(seq)
                prefill_seqs.append(seq)
                continue

            chunk_size = min(budget_left, remaining_prompt)

            # 记录本次 chunk 要处理到哪里（从实际开始位置算）
            start = max(seq.num_computed_tokens, seq.num_cached_tokens)
            seq.chunked_prefill_end = start + chunk_size

            num_seqs += 1
            num_batched_tokens += chunk_size

            if seq.chunked_prefill_end >= seq.num_prompt_tokens:
                # 本次 chunk 能做完整个 prompt → 序列正式进入 running
                seq.chunked_prefill_end = seq.num_prompt_tokens
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
                prefill_seqs.append(seq)
            else:
                # 做不完 → 留在 waiting，下次继续
                # 状态不变（仍是 WAITING），不 popleft
                prefill_seqs.append(seq)
                break   # 只给一个 prefill 序列做 chunk（避免交叉 slot_mapping 复杂度）

        # ── 步骤 3：组装混合 batch ──
        if not prefill_seqs and not decode_seqs:
            assert False, "Scheduler deadlock: no sequences can be scheduled"

        # prefill_seqs 在前，decode_seqs 在后（prepare 时需要区分）
        scheduled_seqs = prefill_seqs + decode_seqs
        return scheduled_seqs, True    # 统一走 prefill 路径

    def preempt(self, seq: Sequence):
        """
        抢占：释放序列的 KV Cache，回到 waiting 队头

        被抢占的序列下次需要重新 prefill（KV Cache 被完全释放）
        放到 waiting 队头（不是队尾）以优先恢复
        """
        seq.status = SequenceStatus.WAITING
        seq.num_computed_tokens = 0        # 重置已计算的 token 数
        seq.chunked_prefill_end = 0        # 重置 chunk 结束位置
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
        """
        后处理：更新序列状态

        Chunked Prefill 模式下有三种情况：
          1. 序列的 prefill 还没做完（is_prefill=True 且 chunked_prefill_end < num_prompt_tokens）
             → 只更新 num_computed_tokens，不消耗 token_id（模型输出对未完成的 chunk 没意义）
          2. 序列的 prefill 刚好完成（chunked_prefill_end >= num_prompt_tokens）
             → 更新 num_computed_tokens，并 append 生成的第一个 token
          3. 正常 decode → append token 并检查终止条件
        """
        token_idx = 0
        for seq in seqs:
            if seq.is_prefill:
                # 更新已计算的 token 数
                seq.num_computed_tokens = seq.chunked_prefill_end
                if seq.num_computed_tokens >= seq.num_prompt_tokens:
                    # 整个 prompt 的 prefill 完成 → append 生成的第一个 token
                    seq.num_computed_tokens = seq.num_prompt_tokens  # 规范化
                    seq.append_token(token_ids[token_idx])
                    if (not seq.ignore_eos and token_ids[token_idx] == self.eos) \
                       or seq.num_completion_tokens == seq.max_tokens:
                        seq.status = SequenceStatus.FINISHED
                        self.block_manager.deallocate(seq)
                        self.running.remove(seq)
                    token_idx += 1
                else:
                    # prefill 还没完成 → 模型确实输出了一个 token（最后 chunk 的 last token 对应的 logits）
                    # 但这个 token 不是我们要的（prefill 没做完），跳过
                    token_idx += 1
            else:
                # Decode：正常追加 token
                seq.append_token(token_ids[token_idx])
                if (not seq.ignore_eos and token_ids[token_idx] == self.eos) \
                   or seq.num_completion_tokens == seq.max_tokens:
                    seq.status = SequenceStatus.FINISHED
                    self.block_manager.deallocate(seq)
                    self.running.remove(seq)
                token_idx += 1
