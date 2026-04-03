"""LLM 引擎的全局配置类"""

import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass
class Config:
    """
    推理引擎配置

    必需参数：
    - model: 模型路径（本地目录，包含 config.json 和权重文件）

    推理参数：
    - max_num_batched_tokens: 一个 batch 最多处理的 token 总数（默认16384）
    - max_num_seqs: 一个 batch 最多包含的序列数（默认512）
    - max_model_len: 模型支持的最大序列长度（默认4096）

    内存管理参数：
    - gpu_memory_utilization: GPU 显存利用率（默认0.9，即 90%）
    - kvcache_block_size: KV Cache 块大小，单位为 token 数（默认256）
    - num_kvcache_blocks: KV Cache 块总数（-1 表示自动计算）

    并行参数：
    - tensor_parallel_size: 张量并行度，即用几个 GPU 来并行处理一个模型（默认1，单卡）

    推理模式：
    - enforce_eager: 是否禁用 CUDA Graph（默认 False，启用 CUDA Graph 加速）
    """
    model: str                           # 模型路径（本地目录）
    max_num_batched_tokens: int = 16384  # 一个 batch 最多处理的 token 总数
    max_num_seqs: int = 512              # 一个 batch 最多包含的序列数
    max_model_len: int = 4096            # 模型支持的最大序列长度
    gpu_memory_utilization: float = 0.9  # GPU 显存利用率（0-1）
    tensor_parallel_size: int = 1        # 张量并行度（1-8）
    enforce_eager: bool = False          # 是否禁用 CUDA Graph
    enable_chunked_prefill: bool = True  # 是否启用 Chunked Prefill（长 prompt 分块 + 混合调度）
    hf_config: AutoConfig | None = None  # HuggingFace 模型配置（自动加载）
    eos: int = -1                        # EOS token id（由 tokenizer 设置）
    kvcache_block_size: int = 256        # KV Cache 块大小（token 数）
    num_kvcache_blocks: int = -1         # KV Cache 块总数（-1 表示自动计算）

    def __post_init__(self):
        """配置验证和初始化"""
        assert os.path.isdir(self.model)                      # 模型目录必须存在
        assert self.kvcache_block_size % 256 == 0              # 块大小必须是 256 的倍数
        assert 1 <= self.tensor_parallel_size <= 8             # 并行度 1-8
        self.hf_config = AutoConfig.from_pretrained(self.model)  # 加载 HuggingFace 配置
        # 取模型配置和用户设置的较小值
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        # batch token 数必须 >= 模型最大长度（否则无法处理最长的单条序列）
        assert self.max_num_batched_tokens >= self.max_model_len
