"""
Sequence：代表一条生成请求的数据结构

包含：
1. Token 序列（prompt + completion）
2. 生成状态（WAITING / RUNNING / FINISHED）
3. KV Cache 块映射（PagedAttention）
4. 采样参数（temperature、max_tokens 等）
"""

from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    """
    序列的生命周期状态
    
    WAITING  → 已提交但还没开始 prefill
    RUNNING  → 已完成 prefill，正在逐步 decode
    FINISHED → 生成完成（遇到 EOS 或达到 max_tokens）
    """
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    """
    代表一条生成请求

    核心属性：
    - token_ids: 完整的 token 序列（prompt + completion）
    - block_table: KV Cache 块映射表（逻辑块 → 物理块 id）
    - num_cached_tokens: Prefix Cache 命中的 token 数（减少重复计算）
    """
    block_size = 256      # KV Cache 块大小（单位：token 数）
    counter = count()     # 全局序列计数器（生成唯一 seq_id）

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)    # 全局唯一 ID
        self.status = SequenceStatus.WAITING    # 初始状态：等待 prefill
        self.token_ids = copy(token_ids)        # 复制 token_ids（避免修改原始列表）
        self.last_token = token_ids[-1]         # 最后一个 token（decode 时只需要这个）
        self.num_tokens = len(self.token_ids)   # 当前序列的总 token 数
        self.num_prompt_tokens = len(token_ids) # prompt 部分的 token 数（固定不变）
        self.num_cached_tokens = 0              # Prefix Cache 命中的 token 数（allocate 时设置）
        self.num_computed_tokens = 0            # Chunked Prefill：已完成计算的 prompt token 数
        self.chunked_prefill_end = 0            # Chunked Prefill：本轮 prefill 要计算到哪个 token
        self.block_table = []                   # KV Cache 块映射表（由 BlockManager 填充）
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_prefill(self):
        """Chunked Prefill：是否还在 prefill 阶段（prompt 尚未全部计算完）"""
        return self.num_computed_tokens < self.num_prompt_tokens

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        """已生成的 token 数（不包括 prompt）"""
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        """生成的 token 部分"""
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_cached_blocks(self):
        """Prefix Cache 命中的块数"""
        return self.num_cached_tokens // self.block_size

    @property
    def num_blocks(self):
        """当前序列需要的总块数（向上取整）"""
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        """最后一个块中的 token 数（可能不满 block_size）"""
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        """获取第 i 个逻辑块的 token 内容（最后一个块可能不满）"""
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        """追加一个新生成的 token（在 postprocess 中调用）"""
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self):
        """
        序列化（用于跨进程传输）
        
        优化：decode 阶段只传 last_token（前面的 token 已在 KV Cache 中），
        减少跨进程通信的数据量
        """
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_computed_tokens,
                self.chunked_prefill_end,
                self.block_table,
                self.token_ids if self.num_completion_tokens == 0 else self.last_token)

    def __setstate__(self, state):
        """反序列化（从跨进程传输恢复）"""
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_computed_tokens, \
            self.chunked_prefill_end, self.block_table = state[:-1]
        if self.num_completion_tokens == 0:
            self.token_ids = state[-1]   # prefill 阶段：恢复完整 token_ids
        else:
            self.last_token = state[-1]  # decode 阶段：只恢复 last_token
