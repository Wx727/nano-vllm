"""文本生成的采样参数配置"""

from dataclasses import dataclass


@dataclass
class SamplingParams:
    """
    采样参数配置

    - temperature: 采样温度，控制生成的多样性
      * 接近 0：接近贪心采样（总是选概率最高的 token）
      * 1.0：标准采样（按原始概率分布采样）
      * > 1.0：更随机（降低高概率 token 的相对优势）
    - max_tokens: 最多生成多少个 token（不包括 prompt）
    - ignore_eos: 是否忽略 EOS token
      * False：遇到 EOS 立即停止生成
      * True：继续生成直到达到 max_tokens
    """
    temperature: float = 1.0   # 采样温度（必须 > 0，不支持贪心采样）
    max_tokens: int = 64       # 最大生成 token 数
    ignore_eos: bool = False   # 是否忽略 EOS token

    def __post_init__(self):
        # 不支持贪心采样：temperature=0 会导致 softmax 退化
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
