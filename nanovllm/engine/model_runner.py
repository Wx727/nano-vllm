"""
ModelRunner —— 模型执行器

核心职责：
  1. 加载模型权重并初始化推理环境
  2. 管理 KV Cache 的显存分配
  3. 将 Scheduler 输出的 Sequence 列表转换为 GPU 张量（prepare_prefill / prepare_decode）
  4. 执行模型前向传播 + 采样，返回生成的 token_ids

初始化流程（__init__）：
  ① 初始化分布式通信（NCCL）
  ② 加载模型权重到 GPU
  ③ warmup_model()  —— 用最大输入跑一次假推理，测量推理时的显存峰值
  ④ allocate_kv_cache() —— 根据剩余显存计算能分配多少个 block，一次性分配整个 KV Cache
  ⑤ capture_cudagraph() —— 预录制 decode 阶段的 CUDA Graph（可选）
  ⑥ 多进程通信设置（共享内存，仅 TP > 1 时）

数据准备流程：
  Scheduler 输出 Sequence 列表 → prepare_prefill/decode → GPU 张量 → 模型前向 → 采样

  prepare_prefill() 生成的关键张量：
    - input_ids:     需要计算的 token（跳过 cached tokens）
    - positions:     RoPE 位置编码（从 num_cached_tokens 开始，保证绝对位置正确）
    - slot_mapping:  每个 token 在 KV Cache 中的全局偏移 = block_id × block_size + 块内偏移
    - cu_seqlens_q:  Q 的累积序列长度（Q = 需要计算的 token 数）
    - cu_seqlens_k:  K 的累积序列长度（K = 需要 attend 的 token 数，包含 cached）
    - block_tables:  仅在 Prefix Cache 命中时生成（Flash Attention 需要从 KV Cache 读取已缓存的 K/V）

  prepare_decode() 生成的关键张量：
    - input_ids:     每个 Sequence 只有最后一个生成的 token
    - positions:     len(seq) - 1（最后一个位置）
    - slot_mapping:  最后一个 token 的 KV Cache 全局偏移
    - context_lens:  每个 Sequence 的总长度（告诉 Flash Attention 要 attend 多少历史 token）
    - block_tables:  所有 Sequence 的物理块表（decode 阶段一定需要从 KV Cache 读取历史 K/V）
"""
import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:
    """
    模型执行器 —— 连接 Scheduler 和模型推理的桥梁

    被 LLMEngine 持有，在每个 step() 中被调用：
      scheduler.schedule() → model_runner.run() → scheduler.postprocess()
    """

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        """
        初始化模型执行器

        参数:
            config: 全局配置（包含模型路径、KV Cache 参数等）
            rank:   当前 GPU 编号（单卡时为 0）
            event:  多进程同步事件（TP > 1 时用于进程间通信）
        """
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager       # 是否强制使用 eager 模式（不用 CUDA Graph）
        self.world_size = config.tensor_parallel_size   # TP 并行数（GPU 数量）
        self.rank = rank
        self.event = event

        # === 步骤 ①：初始化分布式通信 ===
        # 即使单卡也需要初始化（world_size=1），NCCL 后端用于 GPU 间通信
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)     # 绑定当前进程到对应 GPU

        # === 步骤 ②：加载模型 ===
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.torch_dtype)  # 设置模型权重的数据类型（如 bfloat16）
        torch.set_default_device("cuda")                # 所有新建张量默认在 GPU 上
        self.model = Qwen3ForCausalLM(hf_config)        # 创建模型结构（此时权重是随机的）
        load_model(self.model, config.model)             # 从磁盘加载预训练权重
        self.sampler = Sampler()                         # 采样器（temperature 采样 / greedy）

        # === 步骤 ③④⑤：warmup → 分配 KV Cache → 录制 CUDA Graph ===
        self.warmup_model()           # 测量推理时的显存峰值（不使用 KV Cache）
        self.allocate_kv_cache()      # 根据剩余显存分配 KV Cache
        if not self.enforce_eager:
            self.capture_cudagraph()  # 预录制 decode 阶段的计算图（可选优化）

        # 恢复默认设备和数据类型
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        # === 步骤 ⑥：多进程通信设置（仅 TP > 1） ===
        if self.world_size > 1:
            if rank == 0:
                # 主进程创建共享内存（1MB），用于向 worker 进程传递指令
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()    # 等待所有进程就绪
            else:
                # Worker 进程等待主进程创建好共享内存后再连接
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()       # Worker 进程进入事件循环，等待主进程指令

    def exit(self):
        """
        清理资源：关闭共享内存、释放 CUDA Graph、销毁分布式通信
        """
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()    # 主进程负责删除共享内存
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    # ==================== 多进程通信（TP > 1 时使用，单卡可跳过） ====================

    def loop(self):
        """
        Worker 进程的事件循环：不断从共享内存读取指令并执行
        直到收到 "exit" 指令才退出
        """
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        """
        Worker 进程从共享内存读取主进程发来的指令
        格式：[4字节长度][pickle序列化的(方法名, 参数...)]
        """
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()          # 阻塞等待主进程通知
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()         # 清除事件，准备下次等待
        return method_name, args

    def write_shm(self, method_name, *args):
        """
        主进程通过共享内存向所有 Worker 进程广播指令
        """
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()    # 通知所有 Worker 进程

    def call(self, method_name, *args):
        """
        统一调用入口：主进程先广播给 Worker，然后自己也执行
        """
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)    # 广播给 Worker
        method = getattr(self, method_name, None)
        return method(*args)                       # 自己也执行

    # ==================== 显存管理 ====================

    def warmup_model(self):
        """
        Warmup：用最大规模的假输入跑一次推理，测量推理时的显存峰值

        目的：
          KV Cache 是"用剩余显存来分配"的，所以需要先知道"推理本身"最多占多少显存。
          warmup 用最大 batch × 最大 seq_len 的输入来触发 PyTorch 的峰值显存分配。

        流程：
          1. 清空 CUDA 缓存，重置峰值统计
          2. 构造最大规模的假 Sequence（全 0 token）
          3. 跑一次 run()（不用 KV Cache，Attention 层会跳过 KV 写入/读取）
          4. 清空临时显存

        之后 allocate_kv_cache() 会读取 peak 值来计算剩余空间。

        注意：
          warmup 发生在 allocate_kv_cache() 之前，此时 Attention 层的 k_cache/v_cache
          是空张量（torch.tensor([])），所以 Attention 层会跳过 KV 的存取操作，
          直接用当前层临时算出的 Q/K/V 做 attention。结果是错的，但不影响显存测量。
        """
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        # 计算 warmup 用的 Sequence 数量：在 token 预算内尽可能多的最长序列
        # 例如 max_batched_tokens=16384, max_model_len=4096 → 4 个序列
        num_seqs = min(max_num_batched_tokens // max_model_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * max_model_len) for _ in range(num_seqs)]
        self.run(seqs, True)    # 跑一次 prefill（假数据，不关心结果）
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        """
        分配 KV Cache —— 一次性在 GPU 上分配整个 KV Cache 张量

        显存计算公式：
          可用显存 = 总显存 × gpu_memory_utilization - 已占用 - (推理峰值 - 当前占用)
          num_blocks = 可用显存 // 每个 block 的字节数

          其中：
            peak - current = 推理时的临时开销（中间激活值等，warmup 结束后已释放）
            这部分虽然当前已释放，但推理时会再次占用，必须预留

          block_bytes = 2(K+V) × num_layers × block_size × num_kv_heads × head_dim × dtype_size
            2: K 和 V 各一份
            num_layers: 每个 block_id 跨所有层共享
            block_size: 每块存储的 token 数
            num_kv_heads: GQA 的 KV 头数（可能比 Q 头少）
            head_dim: 每个头的维度
            dtype_size: 数据类型字节数（bfloat16 = 2）

        KV Cache 张量形状：
          [2, num_layers, num_blocks, block_size, num_kv_heads, head_dim]
           ↑       ↑          ↑          ↑            ↑           ↑
          K/V   模型层数   物理块数   块内token数   KV头数      头维度

        分配后通过 view 切片分发给每个 Attention 层：
          attention_layer.k_cache = kv_cache[0, layer_id]  →  [num_blocks, block_size, num_kv_heads, head_dim]
          attention_layer.v_cache = kv_cache[1, layer_id]  →  同上
        """
        config = self.config
        hf_config = config.hf_config

        # 获取显存使用情况
        free, total = torch.cuda.mem_get_info()
        used = total - free                                                    # 当前已占用（模型权重等）
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]           # warmup 测出的峰值
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]     # 当前分配量

        # 计算每个 block 的字节数（跨所有层）
        num_kv_heads = hf_config.num_key_value_heads // self.world_size   # TP 时每个 GPU 只分担一部分 KV 头
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.torch_dtype.itemsize

        # 计算能分配多少个 block
        # 公式：可用 = total * 利用率 - used - (peak - current)
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0

        # 一次性分配整个 KV Cache（连续内存，高效访问）
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)

        # 将 KV Cache 的每一层切片分发给对应的 Attention 模块
        # 这里用 view（不复制数据），所有层共享同一块物理内存
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]    # shape: [num_blocks, block_size, num_kv_heads, head_dim]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    # ==================== 数据准备（Sequence → GPU 张量） ====================

    def prepare_block_tables(self, seqs: list[Sequence]):
        """
        将多个 Sequence 的 block_table 组装成二维张量

        每个 Sequence 的 block_table 长度可能不同，短的用 -1 补齐。

        返回形状: [num_seqs, max_block_table_len]

        示例（block_size=4）：
          seq_A.block_table = [0, 1, 2]
          seq_B.block_table = [0, 3]
          → [[0, 1,  2],
             [0, 3, -1]]    # -1 表示无效块

        Flash Attention 用这个张量来查找每个 Sequence 的 KV 数据分布在哪些物理块。
        """
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        # pin_memory + non_blocking: CPU→GPU 异步传输优化
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        """
        Prefill 阶段数据准备：将 Sequence 列表转换为模型需要的 GPU 张量

        核心逻辑：
          对每个 Sequence，跳过已缓存的 token（Prefix Cache 命中的部分），
          只处理需要新计算的 token。

        生成的张量（与 input_ids 一一对应）：
          input_ids:    需要计算的 token ID 列表（跳过 cached tokens）
          positions:    每个 token 的绝对位置（用于 RoPE 位置编码）
                        从 num_cached_tokens 开始，而不是从 0 开始
          slot_mapping:  每个 token 在 KV Cache 中的全局偏移位置
                        = block_id × block_size + 块内偏移
                        Triton kernel 用它来写入 KV Cache

        序列边界信息（用于 Flash Attention 区分不同 Sequence）：
          cu_seqlens_q:  Q 的累积序列长度（Q = 需要计算的 token 数）
          cu_seqlens_k:  K 的累积序列长度（K = 需要 attend 的总 token 数，包含 cached）
                        当 cu_seqlens_k > cu_seqlens_q 时，说明有 Prefix Cache 命中

        条件生成：
          block_tables:  仅在 Prefix Cache 命中时生成
                        因为此时 Flash Attention 需要从 KV Cache 中读取已缓存的 K/V
                        如果没有 Prefix Cache，所有 K/V 都是当前层临时算出的，不需要 block_tables

        Warmup 特殊处理：
          warmup 时 Sequence 没有 block_table（KV Cache 还不存在），
          通过 `if not seq.block_table: continue` 跳过 slot_mapping 计算。
        """
        input_ids = []
        positions = []
        cu_seqlens_q = [0]     # 累积 Q 长度（从 0 开始）
        cu_seqlens_k = [0]     # 累积 K 长度（从 0 开始）
        max_seqlen_q = 0       # 最长 Q 序列长度（Flash Attention 优化参数）
        max_seqlen_k = 0       # 最长 K 序列长度
        slot_mapping = []
        block_tables = None    # 默认不需要（无 Prefix Cache 时）

        for seq in seqs:
            seqlen = len(seq)    # 总 token 数

            # === 收集需要计算的 token ===
            # 跳过前 num_cached_tokens 个 token（Prefix Cache 命中的部分）
            input_ids.extend(seq[seq.num_cached_tokens:])

            # === 收集位置信息 ===
            # RoPE 需要真实的绝对位置，不能从 0 开始
            # 例如 cached 了前 512 个 token，则 positions = [512, 513, 514, ...]
            positions.extend(list(range(seq.num_cached_tokens, seqlen)))

            # === 累积序列长度 ===
            seqlen_q = seqlen - seq.num_cached_tokens    # Q 长度 = 需要计算的 token 数
            seqlen_k = seqlen                            # K 长度 = 总 token 数（包含 cached）
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)

            # === 计算 slot_mapping ===
            if not seq.block_table:    # warmup 时跳过（KV Cache 不存在）
                continue
            # 只为 非缓存块 中的 token 计算 slot_mapping
            # 因为 cached 块的 KV 已经在 KV Cache 中了，不需要重新写入
            for i in range(seq.num_cached_blocks, seq.num_blocks):
                # 每个 block 在 KV Cache 中的起始全局偏移
                start = seq.block_table[i] * self.block_size
                if i != seq.num_blocks - 1:
                    # 非最后一个块：整块都要写入
                    end = start + self.block_size
                else:
                    # 最后一个块：可能没有填满，只写实际 token 数
                    end = start + seq.last_block_num_tokens
                slot_mapping.extend(list(range(start, end)))

        # === Prefix Cache 检测 ===
        # 如果 K 的总长度 > Q 的总长度，说明有些 token 的 KV 来自缓存
        # 此时 Flash Attention 需要 block_tables 来从 KV Cache 中读取已缓存的 K/V
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)

        # === 转为 GPU 张量 ===
        # pin_memory + non_blocking: 使用页锁定内存异步传输到 GPU，减少 CPU-GPU 同步等待
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

        # 设置全局上下文，供 Attention 层在 forward() 中读取
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_chunked_prefill(self, seqs: list[Sequence]):
        """
        Chunked Prefill 混合 batch 数据准备：统一处理 prefill chunk + decode 序列

        与 prepare_prefill 的核心区别：
          1. prefill 序列只处理 [num_computed_tokens, chunked_prefill_end) 范围的 token（一个 chunk）
          2. decode 序列的 seqlen_q=1，和 prefill 序列统一放在 cu_seqlens_q 中
          3. 所有序列都提供 block_tables（decode 必须从 KV Cache 读历史 K/V，
             partial prefill 也需要读已计算的 chunk 的 K/V）

        关键设计：
          统一用 flash_attn_varlen_func 处理整个混合 batch。
          每个序列在 cu_seqlens_q 中贡献不同的 Q 长度：
            - prefill chunk: seqlen_q = chunk_size（可能 > 1）
            - decode:        seqlen_q = 1
          每个序列在 cu_seqlens_k 中贡献不同的 K 长度：
            - prefill chunk: seqlen_k = chunked_prefill_end（已算 + 本次 chunk 的所有 token）
            - decode:        seqlen_k = len(seq)（所有历史 token）

        slot_mapping 的差异：
          - prefill chunk: 本次 chunk 中每个 token 的 KV Cache 写入位置
          - decode:        只有 1 个 token 的写入位置

        示例（两个 prefill chunk + 两个 decode）：
          prefill_A: chunk 处理 token[100:200], seqlen_q=100, seqlen_k=200
          prefill_B: chunk 处理 token[0:50],    seqlen_q=50,  seqlen_k=50
          decode_C:  seqlen_q=1, seqlen_k=500
          decode_D:  seqlen_q=1, seqlen_k=300

          cu_seqlens_q = [0, 100, 150, 151, 152]
          cu_seqlens_k = [0, 200, 250, 750, 1050]
        """
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []

        for seq in seqs:
            if seq.is_prefill:
                # ── Prefill chunk ──
                # 起始位置 = max(已计算, 已缓存)（首次 prefill 时，cached > computed 是可能的）
                start = max(seq.num_computed_tokens, seq.num_cached_tokens)
                end = seq.chunked_prefill_end   # scheduler 设置的本次 chunk 结束位置

                # 需要计算的 token
                input_ids.extend(seq[start:end])

                # RoPE 绝对位置（从 start 开始，不是从 0）
                positions.extend(list(range(start, end)))

                # Q 长度 = 本次 chunk 大小，K 长度 = 从开头到 chunk 结束（历史 + 本次）
                seqlen_q = end - start
                seqlen_k = end    # 需要 attend 从 token[0] 到 token[end-1] 的所有 KV
                cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
                cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
                max_seqlen_q = max(seqlen_q, max_seqlen_q)
                max_seqlen_k = max(seqlen_k, max_seqlen_k)

                # slot_mapping：本次 chunk 中每个 token 的 KV Cache 写入位置
                for pos in range(start, end):
                    block_idx = pos // self.block_size
                    block_offset = pos % self.block_size
                    slot = seq.block_table[block_idx] * self.block_size + block_offset
                    slot_mapping.append(slot)
            else:
                # ── Decode ──
                input_ids.append(seq.last_token)           # 只有最新 1 个 token
                positions.append(len(seq) - 1)             # 最后一个位置

                seqlen_q = 1
                seqlen_k = len(seq)                        # attend 所有历史 token
                cu_seqlens_q.append(cu_seqlens_q[-1] + 1)
                cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
                max_seqlen_q = max(1, max_seqlen_q)
                max_seqlen_k = max(seqlen_k, max_seqlen_k)

                # slot_mapping：最新 token 的 KV Cache 写入位置
                slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)

        # Chunked Prefill 模式下，一定需要 block_tables
        # 因为无论是 decode 还是 partial prefill，都需要从 KV Cache 读取历史 K/V
        block_tables = self.prepare_block_tables(seqs)

        # 转为 GPU 张量
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

        # 统一走 prefill 路径（is_prefill=True），Flash Attention 用 varlen 模式处理整个 batch
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        """
        Decode 阶段数据准备：每个 Sequence 只处理最新生成的 1 个 token

        与 prefill 的区别：
          - 每个 Sequence 只有 1 个 token（上一步生成的）
          - 一定需要 block_tables（必须从 KV Cache 读取所有历史 K/V）
          - 需要 context_lens（告诉 Flash Attention 每个 seq 要 attend 多少历史 token）
          - 不需要 cu_seqlens_q/k（因为每个 seq 固定只有 1 个 Q token）

        slot_mapping 计算：
          最后一个 token 的位置 = block_table[-1] × block_size + last_block_num_tokens - 1
          例如 block_table=[--, --, 5], block_size=256, last_block_num_tokens=3
          → slot = 5 × 256 + 3 - 1 = 1282
        """
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []     # 每个 Sequence 的总 token 数（包含历史）
        for seq in seqs:
            input_ids.append(seq.last_token)           # 只取最新生成的 token
            positions.append(len(seq) - 1)             # 最后一个位置（RoPE 用）
            context_lens.append(len(seq))              # 总长度（Flash Attention 用）
            # 最新 token 在 KV Cache 中的全局偏移
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)

        # 转为 GPU 张量
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)    # decode 阶段一定需要 block_tables

        # 设置全局上下文（decode 模式）
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        """
        准备采样参数：收集每个 Sequence 的 temperature

        temperature:
          - 0: greedy（取概率最大的 token）
          - > 0: 加入随机性（值越大越随机）
        仅在 rank 0 执行采样（多 GPU 时只需要一个进程做采样）
        """
        temperatures = []
        for seq in seqs:
            temperatures.append(seq.temperature)
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    # ==================== 模型推理 ====================

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        """
        执行模型前向传播

        三种执行路径：
          1. Prefill 阶段（is_prefill=True）：直接 eager 执行（token 数不固定，无法用 CUDA Graph）
          2. Decode + enforce_eager：直接 eager 执行（用户强制不用 CUDA Graph）
          3. Decode + CUDA Graph：从预录制的 graph 中选择匹配的 batch size，replay 执行
             - 如果 bs > 512，退回 eager（CUDA Graph 只预录制了 ≤512 的 batch size）

        CUDA Graph 执行流程：
          ① 找到 ≥ 当前 bs 的最小预录制 graph（如 bs=5 → 用 bs=8 的 graph）
          ② 将当前数据拷入 graph 的输入变量（多余位置填 0 或 -1）
          ③ graph.replay()（重放预录制的计算图，避免 CPU 调度开销）
          ④ 从 graph 的输出变量中取出前 bs 个结果
        """
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            # Eager 模式：直接执行模型前向
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            # CUDA Graph 模式：重放预录制的计算图
            bs = input_ids.size(0)
            context = get_context()
            # 找到 ≥ bs 的最小预录制 batch size（如 bs=5 → 用 graph_bs=8）
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars

            # 将当前数据拷入 graph 的固定输入缓冲区
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)                    # 多余位置填 -1（无效标记）
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()                      # 多余位置填 0
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables

            graph.replay()    # 重放预录制的计算图（跳过 CPU 调度，直接在 GPU 执行）
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        """
        完整的推理流程：数据准备 → 模型前向 → 采样

        流程：
          1. prepare_xxx(): 将 Sequence 列表转为 GPU 张量，设置全局 context
          2. run_model(): 执行模型前向，得到 logits
          3. sampler(): 根据 temperature 采样，得到 token_ids
          4. reset_context(): 清除全局 context

        三种数据准备路径：
          - Chunked Prefill 模式（enable_chunked_prefill=True 且非 warmup）：
            使用 prepare_chunked_prefill()，统一处理 prefill chunk + decode 混合 batch
          - 普通 Prefill：使用 prepare_prefill()
          - Decode：使用 prepare_decode()

        参数:
            seqs:       Sequence 列表（由 Scheduler 提供）
            is_prefill: True=prefill 阶段（包括混合 batch），False=纯 decode 阶段

        返回:
            token_ids:  每个 Sequence 生成的下一个 token ID 列表
                       仅 rank 0 返回有效值（多 GPU 时只有主进程做采样）
        """
        # 判断是否使用 chunked prefill 数据准备
        # 条件：启用了 chunked prefill 且不是 warmup（warmup 时 seqs 没有 block_table）
        use_chunked = self.config.enable_chunked_prefill and is_prefill and seqs[0].block_table
        if use_chunked:
            input_ids, positions = self.prepare_chunked_prefill(seqs)
        elif is_prefill:
            input_ids, positions = self.prepare_prefill(seqs)
        else:
            input_ids, positions = self.prepare_decode(seqs)

        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()    # 清除全局上下文，避免残留影响下次推理
        return token_ids

    # ==================== CUDA Graph 预录制（可跳过） ====================

    @torch.inference_mode()
    def capture_cudagraph(self):
        """
        预录制 decode 阶段的 CUDA Graph

        CUDA Graph 原理：
          将一次完整的 GPU 计算流程（kernel 调用序列）录制下来，
          后续直接 replay 整个 graph，跳过 CPU 端的调度开销。
          对于 decode 阶段（每次只处理 1 个 token/seq，计算量小），
          CPU 调度开销占比很高，CUDA Graph 能显著提速。

        预录制策略：
          为不同的 batch size 各录制一个 graph：[1, 2, 4, 8, 16, 32, ..., max_bs]
          运行时选择 ≥ 实际 bs 的最小 graph，多余位置用 0/-1 填充。

        录制流程（对每个 bs）：
          1. 创建固定大小的输入/输出缓冲区
          2. 先跑一次 warmup（让 PyTorch 初始化内部状态）
          3. 用 torch.cuda.graph() 录制一次前向传播
          4. 保存 graph 对象和共享的缓冲区变量

        注意：
          - 所有 graph 共享同一个 graph_pool（显存池），避免重复分配
          - reversed(graph_bs): 从大到小录制，因为大 bs 先录制可以设置好 pool
          - graph_vars 是所有 graph 共享的输入/输出缓冲区
        """
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)    # CUDA Graph 最大 batch size
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size

        # 创建固定大小的输入/输出缓冲区（所有 graph 共享）
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)

        # 预定义的 batch size 列表：[1, 2, 4, 8, 16, 32, ..., max_bs]
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        # 从大到小逐个录制
        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup（初始化内部状态）
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # 正式录制
            if self.graph_pool is None:
                self.graph_pool = graph.pool()    # 第一个 graph 创建 pool，后续共享
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        # 保存共享的缓冲区变量引用（run_model 中通过这些变量向 graph 写入数据）
        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
