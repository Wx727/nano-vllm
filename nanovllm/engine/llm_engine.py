"""
LLM 推理引擎主控类

负责：
1. 初始化模型、tokenizer、调度器、推理器
2. 管理多进程张量并行
3. 提供对外的 generate() 接口
4. 协调 调度 → 推理 → 后处理 三个环节
"""

import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:
    """推理引擎：协调调度、推理、后处理三个环节"""

    def __init__(self, model, **kwargs):
        """
        初始化流程：
        1. 解析配置参数
        2. 启动张量并行的子进程（rank > 0）
        3. 创建主进程的 ModelRunner（rank = 0）
        4. 加载 tokenizer 和调度器
        """
        # 从 kwargs 中提取 Config 中定义的字段
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        
        # 多进程张量并行初始化
        self.ps = []        # 存放所有子进程的 Process 对象
        self.events = []    # 存放所有子进程的同步 Event（主进程通知子进程的信号量）
        ctx = mp.get_context("spawn")  # 使用 spawn 方式启动子进程（CUDA 兼容）
        
        # 为每个额外的 GPU 创建一个子进程（rank = 1, 2, ..., tensor_parallel_size-1）
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        
        # 主进程创建 rank=0 的 ModelRunner（传入所有 events 用于广播指令）
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)  # 程序结束时自动清理资源

    def exit(self):
        """清理资源：通知 ModelRunner 退出，等待所有子进程结束"""
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        """
        添加一个新的生成请求
        
        1. 如果 prompt 是文本，用 tokenizer 编码成 token id 列表
        2. 创建 Sequence 对象（封装 token 和采样参数）
        3. 加入 scheduler 的 waiting 队列
        """
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        """
        执行一步推理循环：调度 → 推理 → 后处理
        
        返回：
        - outputs: 已完成序列的 (seq_id, completion_token_ids) 列表
        - num_tokens: 本步处理的 token 数
          * prefill 为正（所有序列的 token 总数）
          * decode 为负（-序列数，每条生成 1 个 token）
        """
        # 1. 调度：决定本轮计算哪些序列（prefill 或 decode）
        seqs, is_prefill = self.scheduler.schedule()
        # 2. 推理：执行 Transformer 前向传播 + 采样
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        # 3. 后处理：追加 token、判断是否完成
        self.scheduler.postprocess(seqs, token_ids)
        # 4. 收集已完成的序列（status == FINISHED）
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        num_tokens = sum(len(seq) for seq in seqs) if is_prefill else -len(seqs)
        return outputs, num_tokens

    def is_finished(self):
        """检查是否所有序列都已完成（waiting 和 running 都为空）"""
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        """
        对外接口：批量生成文本
        
        参数：
        - prompts: 输入 prompt 列表（文本或 token id）
        - sampling_params: 采样参数（单个或列表）
        - use_tqdm: 是否显示进度条
        
        返回：
        - 生成结果列表，每个元素是 {"text": 生成文本, "token_ids": token id 列表}
        """
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        # 标准化采样参数（单个 → 列表）
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        # 将所有 prompt 加入 waiting 队列
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        # 主循环：反复调用 step() 直到所有序列完成
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            # 更新吞吐量统计
            if use_tqdm:
                if num_tokens > 0:
                    prefill_throughput = num_tokens / (perf_counter() - t)
                else:
                    decode_throughput = -num_tokens / (perf_counter() - t)
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })
            # 收集已完成的序列
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)
        if use_tqdm:
            pbar.close()
        # 按 seq_id 排序，保证输出顺序与输入一致
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        # 解码 token id → 文本
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
