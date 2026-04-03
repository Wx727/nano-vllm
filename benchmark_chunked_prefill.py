"""
Chunked Prefill 对比测试

测试内容：
  1. 正确性：开/关 Chunked Prefill，greedy 输出是否一致
  2. 延迟稳定性：模拟"正在 decode + 突然来一个长 prompt"的场景，
     对比每一步的耗时分布

使用方法：
  python benchmark_chunked_prefill.py
"""

import os
import time
import statistics
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


MODEL_PATH = os.path.expanduser("~/huggingface/Qwen3-0.6B/")


def test_correctness():
    """
    正确性测试：开/关 Chunked Prefill，greedy 输出必须完全一致
    """
    print("=" * 60)
    print("正确性测试")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    sp = SamplingParams(temperature=0, max_tokens=50)  # greedy

    # 构造不同长度的 prompt
    raw_prompts = [
        "你好",                           # 短 prompt
        "请列出 1 到 20 的所有质数",         # 中等 prompt
        "请详细介绍一下机器学习的基本概念，" * 30,  # 长 prompt（触发 chunking）
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in raw_prompts
    ]

    # 关闭 Chunked Prefill
    print("\n[1/2] 运行：Chunked Prefill OFF ...")
    llm_off = LLM(MODEL_PATH, enforce_eager=True, enable_chunked_prefill=False)
    results_off = llm_off.generate(prompts, sp, use_tqdm=False)
    llm_off.exit()
    del llm_off

    # 开启 Chunked Prefill
    print("[2/2] 运行：Chunked Prefill ON ...")
    llm_on = LLM(MODEL_PATH, enforce_eager=True, enable_chunked_prefill=True)
    results_on = llm_on.generate(prompts, sp, use_tqdm=False)
    llm_on.exit()
    del llm_on

    # 对比
    print("\n结果对比：")
    all_pass = True
    for i, (off, on) in enumerate(zip(results_off, results_on)):
        match = off["token_ids"] == on["token_ids"]
        status = "✅ 一致" if match else "❌ 不一致"
        print(f"  Prompt {i} ({len(raw_prompts[i])}字): {status}")
        if not match:
            all_pass = False
            print(f"    OFF: {off['text'][:80]}...")
            print(f"    ON:  {on['text'][:80]}...")

    print(f"\n正确性测试：{'✅ 全部通过' if all_pass else '❌ 有失败'}")
    return all_pass


def test_latency():
    """
    延迟稳定性测试

    场景模拟：
      1. 先提交 3 个短 prompt（它们很快完成 prefill，进入 decode）
      2. 再提交 1 个长 prompt（触发长 prefill）
      3. 记录每一步 step() 的耗时

    对比：
      - OFF：长 prompt prefill 那一步会特别慢（阻塞所有 decode）
      - ON：每一步耗时都比较均匀（长 prompt 被分块处理）
    """
    print("\n" + "=" * 60)
    print("延迟稳定性测试")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    sp = SamplingParams(temperature=0, max_tokens=30)

    # 构造 prompt
    short_prompts = ["你好", "世界你好", "测试一下"]
    long_prompt = "请非常详细地介绍一下人工智能的发展历史，" * 50  # 长 prompt

    all_raw = short_prompts + [long_prompt]
    all_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in all_raw
    ]

    # 看看长 prompt 有多少 token
    long_token_count = len(tokenizer.encode(all_prompts[-1]))
    print(f"\n短 prompt: {len(short_prompts)} 个")
    print(f"长 prompt: {long_token_count} tokens")

    for mode_name, enable_chunked in [("OFF", False), ("ON", True)]:
        print(f"\n--- Chunked Prefill {mode_name} ---")

        llm = LLM(MODEL_PATH, enforce_eager=True, enable_chunked_prefill=enable_chunked)

        # 提交所有请求
        for prompt in all_prompts:
            llm.add_request(prompt, sp)

        # 逐步执行，记录每步耗时
        step_times = []
        step_info = []
        while not llm.is_finished():
            t = time.perf_counter()
            outputs, num_tokens = llm.step()
            elapsed = time.perf_counter() - t
            step_times.append(elapsed)

            # 记录这一步的类型
            if num_tokens > 0:
                step_info.append(f"prefill ({num_tokens} tok)")
            else:
                step_info.append(f"decode ({-num_tokens} seq)")

        llm.exit()
        del llm

        # 统计
        times_ms = [t * 1000 for t in step_times]
        print(f"  总步数:        {len(times_ms)}")
        print(f"  最大单步耗时:   {max(times_ms):.1f} ms")
        print(f"  最小单步耗时:   {min(times_ms):.1f} ms")
        print(f"  平均单步耗时:   {statistics.mean(times_ms):.1f} ms")
        print(f"  标准差:         {statistics.stdev(times_ms):.1f} ms" if len(times_ms) > 1 else "")
        print(f"  P50:            {sorted(times_ms)[len(times_ms)//2]:.1f} ms")
        p99_idx = min(int(len(times_ms) * 0.99), len(times_ms) - 1)
        print(f"  P99:            {sorted(times_ms)[p99_idx]:.1f} ms")

        # 显示前几步的详细耗时（最能看出差异）
        print(f"\n  前 {min(8, len(times_ms))} 步详情：")
        for i in range(min(8, len(times_ms))):
            bar = "█" * int(times_ms[i] / max(times_ms) * 30)
            print(f"    step {i:2d}: {times_ms[i]:6.1f} ms  {bar}  ({step_info[i]})")


def main():
    print(f"模型路径: {MODEL_PATH}")
    print(f"模型存在: {os.path.isdir(MODEL_PATH)}")

    if not os.path.isdir(MODEL_PATH):
        print("错误：模型路径不存在，请修改 MODEL_PATH")
        return

    # 1. 正确性测试
    passed = test_correctness()

    # 2. 延迟测试（正确性通过后才有意义）
    if passed:
        test_latency()
    else:
        print("\n跳过延迟测试（正确性测试未通过）")


if __name__ == "__main__":
    main()
