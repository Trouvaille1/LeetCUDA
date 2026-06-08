"""Adapted from: https://github.com/vllm-project/vllm/blob/main/vllm/attention/ops/triton_merge_attn_states.py"""

from typing import Optional

import torch
import triton
import triton.language as tl


# Implements section 2.2 of https://www.arxiv.org/pdf/2501.01005
# can be used to combine partial attention results (in the split-KV case)
def merge_attn_states_triton(
    output: torch.Tensor,
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    output_lse: Optional[torch.Tensor] = None,
) -> None:
    num_tokens = output.shape[0]
    num_query_heads = output.shape[1]
    head_size = output.shape[2]
    padded_head_size = triton.next_power_of_2(head_size)

    merge_attn_states_kernel[(num_tokens, num_query_heads)](
        output,
        output_lse,
        prefix_output,
        prefix_lse,
        suffix_output,
        suffix_lse,
        head_size,
        padded_head_size,
        output_lse is not None,
    )


@triton.jit  # Triton JIT编译装饰器，将Python函数编译为GPU kernel
def merge_attn_states_kernel(
    output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE]
    # 输出张量，形状为[token数量, 注意力头数, 头维度]
    output_lse,  # [NUM_HEADS, NUM_TOKENS]
    # 输出的Log-Sum-Exp值
    prefix_output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE]
    # 前缀attention的输出结果
    prefix_lse,  # [NUM_HEADS, NUM_TOKENS]
    # 前缀的Log-Sum-Exp值
    suffix_output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE]
    # 后缀attention的输出结果
    suffix_lse,  # [NUM_HEADS, NUM_TOKENS]
    # 后缀的Log-Sum-Exp值
    HEAD_SIZE: tl.constexpr,  # 头维度大小，编译时常量
    PADDED_HEAD_SIZE: tl.constexpr,  # 填充后的头维度（2的幂次），编译时常量
    OUTPUT_LSE: tl.constexpr,  # 是否输出LSE，编译时常量
):
    token_idx = tl.program_id(0)  # 获取当前program在第0维的索引（对应token）
    num_tokens = tl.num_programs(0)  # 获取第0维的program总数（token总数）
    head_idx = tl.program_id(1)  # 获取当前program在第1维的索引（对应head）
    num_heads = tl.num_programs(1)  # 获取第1维的program总数（head总数）

    # 加载当前token和head对应的LSE值
    p_lse = tl.load(prefix_lse + head_idx * num_tokens + token_idx)
    s_lse = tl.load(suffix_lse + head_idx * num_tokens + token_idx)
    # FA2 and FA3 have different behavior for when the sum-exp is 0, this namely
    # arises with 0 len seqlens. FA3 returns -inf here while FA2 returns inf.
    # If we see an inf assume FA2 and convert inf to -inf for consistency
    # and correctness. Inf generally doesn't make sense in this context outside
    # of undefined-behavior/FA2-case, so I think this a safe assumption.
    # FA2和FA3在sum-exp为0时行为不同，这通常发生在序列长度为0时。
    # FA3返回-inf，而FA2返回inf。如果看到inf，假设是FA2的情况，
    # 将inf转换为-inf以保持一致性和正确性。在此上下文中，inf通常
    # 没有意义（除了未定义行为/FA2的情况），所以这是一个安全的假设。
    p_lse = float("-inf") if p_lse == float("inf") else p_lse
    s_lse = float("-inf") if s_lse == float("inf") else s_lse

    max_lse = tl.maximum(p_lse, s_lse)  # 取两个LSE的最大值，用于数值稳定化
    p_lse = p_lse - max_lse  # 减去最大值，防止exp溢出
    s_lse = s_lse - max_lse  # 减去最大值，防止exp溢出
    out_se = tl.exp(p_lse) + tl.exp(s_lse)  # 计算归一化分母

    if OUTPUT_LSE:  # 如果需要输出LSE
        out_lse = tl.log(out_se) + max_lse  # 计算合并后的LSE = log(sum_exp) + max_lse
        tl.store(output_lse + head_idx * num_tokens + token_idx, out_lse)

    head_arange = tl.arange(0, PADDED_HEAD_SIZE)  # 生成[0, 1, ..., PADDED_HEAD_SIZE-1]的索引
    head_mask = head_arange < HEAD_SIZE  # 创建掩码，只处理有效的HEAD_SIZE个元素
    # 加载前缀attention输出，使用mask处理边界
    p_out = tl.load(
        prefix_output
        + token_idx * num_heads * HEAD_SIZE
        + head_idx * HEAD_SIZE
        + head_arange,
        mask=head_mask,
    )
    # 加载后缀attention输出，使用mask处理边界
    s_out = tl.load(
        suffix_output
        + token_idx * num_heads * HEAD_SIZE
        + head_idx * HEAD_SIZE
        + head_arange,
        mask=head_mask,
    )

    # NOTE(woosuk): Be careful with the numerical stability.
    # We should compute the scale first, and then multiply it with the output.
    # Do not multiply the output with tl.exp(p_lse) or tl.exp(s_lse) directly.
    # 注意数值稳定性。应该先计算scale，再与output相乘。
    # 不要直接将output与tl.exp(p_lse)或tl.exp(s_lse)相乘。
    # 先除后乘，避免溢出
    p_scale = tl.exp(p_lse) / out_se  # 计算前缀的归一化权重
    s_scale = tl.exp(s_lse) / out_se  # 计算后缀的归一化权重
    out = p_out * p_scale + s_out * s_scale  # 加权合并
    # 将结果存储到输出张量
    tl.store(
        output
        + token_idx * num_heads * HEAD_SIZE
        + head_idx * HEAD_SIZE
        + head_arange,
        out,
        mask=head_mask,
    )


@triton.autotune(
    configs=[
        # 字典里的值会传给 kernel 中声明为 tl.constexpr 的参数
        triton.Config({"num_warps": 2}, num_warps=2),
        triton.Config({"num_warps": 4}, num_warps=4),
        triton.Config({"num_warps": 8}, num_warps=8),
        triton.Config({"num_warps": 16}, num_warps=16),
        triton.Config({"num_warps": 32}, num_warps=32),
    ],
    key=["PADDED_HEAD_SIZE", "OUTPUT_LSE"],  # key 指定哪些参数变化时需要重新调优
    use_cuda_graph=False,
)
@triton.jit
def merge_attn_states_kernel_opt(
    output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE]
    output_lse,  # [NUM_HEADS, NUM_TOKENS]
    prefix_output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE]
    prefix_lse,  # [NUM_HEADS, NUM_TOKENS]
    suffix_output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE]
    suffix_lse,  # [NUM_HEADS, NUM_TOKENS]
    HEAD_SIZE: tl.constexpr,
    PADDED_HEAD_SIZE: tl.constexpr,
    OUTPUT_LSE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    num_tokens = tl.num_programs(0)
    head_idx = tl.program_id(1)
    num_heads = tl.num_programs(1)

    # .cg = cache global，提示数据只读一次不缓存到 L1，减少缓存污染
    p_lse = tl.load(
        prefix_lse + head_idx * num_tokens + token_idx, cache_modifier=".cg"
    )
    s_lse = tl.load(
        suffix_lse + head_idx * num_tokens + token_idx, cache_modifier=".cg"
    )
    p_lse = float("-inf") if p_lse == float("inf") else p_lse
    s_lse = float("-inf") if s_lse == float("inf") else s_lse

    max_lse = tl.maximum(p_lse, s_lse)
    p_lse = p_lse - max_lse
    s_lse = s_lse - max_lse
    p_se = tl.exp(p_lse)
    s_se = tl.exp(s_lse)
    out_se = p_se + s_se

    if OUTPUT_LSE:
        out_lse = tl.log(out_se) + max_lse
        tl.store(output_lse + head_idx * num_tokens + token_idx, out_lse)

    head_arange = tl.arange(0, PADDED_HEAD_SIZE)
    head_mask = head_arange < HEAD_SIZE
    p_out = tl.load(
        prefix_output
        + token_idx * num_heads * HEAD_SIZE
        + head_idx * HEAD_SIZE
        + head_arange,
        mask=head_mask,
        cache_modifier=".cg",
    )
    s_out = tl.load(
        suffix_output
        + token_idx * num_heads * HEAD_SIZE
        + head_idx * HEAD_SIZE
        + head_arange,
        mask=head_mask,
        cache_modifier=".cg",
    )
    # NOTE(woosuk): Be careful with the numerical stability.
    # We should compute the scale first, and then multiply it with the output.
    # Do not multiply the output with tl.exp(p_lse) or tl.exp(s_lse) directly.
    p_scale = p_se / out_se
    s_scale = s_se / out_se
    out = p_out * p_scale + s_out * s_scale
    tl.store(
        output
        + token_idx * num_heads * HEAD_SIZE
        + head_idx * HEAD_SIZE
        + head_arange,
        out,
        mask=head_mask,
    )
