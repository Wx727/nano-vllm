"""
nano-vllm 使用示例

演示如何使用 LLM 引擎进行文本生成：
1. 初始化模型和 tokenizer
2. 设置采样参数
3. 调用 generate() 进行批量推理
"""

import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    # 模型路径（需要提前下载 Qwen3-0.6B 模型）
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    
    # 加载 tokenizer（用于 prompt 编码和输出解码）
    tokenizer = AutoTokenizer.from_pretrained(path)
    
    # 初始化 LLM 引擎
    # - enforce_eager=True：禁用 CUDA Graph，用于调试
    # - tensor_parallel_size=1：单卡推理
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    # 设置采样参数
    # - temperature=0.6：控制生成的多样性（越高越随机）
    # - max_tokens=256：最多生成 256 个 token
    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    
    # 原始 prompt 列表
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    
    # 使用 chat template 格式化 prompt（符合 Qwen3 的输入格式）
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,              # 先不 tokenize，只格式化文本
            add_generation_prompt=True,   # 添加生成提示符
        )
        for prompt in prompts
    ]
    
    # 批量生成，返回列表，每个元素是 {"text": 生成文本, "token_ids": token id 列表}
    outputs = llm.generate(prompts, sampling_params)

    # 打印结果
    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()
