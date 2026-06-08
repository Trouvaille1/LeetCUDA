import time  # 导入 time，用于基准测试计时
from functools import (
    partial,
)  # 从 functools 导入 partial，用于固定部分参数（例如指定 out）
from typing import (
    Optional,
)  # 从 typing 导入 Optional，用于类型标注“可选/可为 None”的参数

import torch  # 导入 PyTorch
from torch.utils.cpp_extension import (
    load,
)  # 导入 PyTorch C++/CUDA 扩展加载器 load（用于编译/加载自定义算子）

torch.set_grad_enabled(False)  # 关闭 autograd，避免梯度相关开销影响性能测试

# Load the CUDA kernel as a python module
# 将 CUDA 内核通过 PyTorch 扩展机制编译/加载为 Python 模块
lib = load(  # 编译并加载 CUDA 扩展，返回包含自定义算子的模块对象
    name="elementwise_lib",  # 扩展模块名称（影响 build cache 与导入名）
    sources=["elementwise.cu"],  # 需要编译的源文件列表（相对当前脚本路径）
    extra_cuda_cflags=[  # 传给 nvcc 的额外编译参数
        "-O3",  # 开启最高级别优化
        "-U__CUDA_NO_HALF_OPERATORS__",  # 取消“禁用 half 运算符”的宏定义，启用 half 支持
        "-U__CUDA_NO_HALF_CONVERSIONS__",  # 取消“禁用 half 转换”的宏定义
        "-U__CUDA_NO_HALF2_OPERATORS__",  # 取消“禁用 half2 运算符”的宏定义，启用 half2 支持
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",  # 取消“禁用 bfloat16 转换”的宏定义
        "--expt-relaxed-constexpr",  # 放宽 constexpr 规则，兼容更多模板/constexpr 写法
        "--expt-extended-lambda",  # 启用扩展 lambda（支持 device lambda 等）
        "--use_fast_math",  # 启用 fast math（更快但可能略降低精度）
    ],  # nvcc 选项列表结束
    extra_cflags=["-std=c++17"],  # 传给 C++ 编译器的额外参数（这里指定使用 C++17）
)  # load(...) 结束：lib 中将暴露 elementwise_add_* 等接口


def run_benchmark(  # 基准测试封装：对给定算子进行 warmup + 多次迭代计时
    perf_func: callable,  # 待测试的函数（自定义 CUDA 扩展或 PyTorch 算子）
    a: torch.Tensor,  # 输入张量 a
    b: torch.Tensor,  # 输入张量 b
    tag: str,  # 打印用标签，用于区分不同实现
    out: Optional[torch.Tensor] = None,  # 可选输出张量：若提供则写入 out，减少重复分配
    warmup: int = 10,  # 预热迭代次数（让 GPU 进入稳态，降低首次调用影响）
    iters: int = 1000,  # 计时迭代次数（次数越大，平均值越稳定）
    show_all: bool = False,  # 是否打印完整输出张量（默认只打印前两个元素）
):  # 函数参数列表结束
    # torch.dot vs custom dot_prod kernel
    # torch.dot 与自定义 dot_prod 内核对比（注：这里实际用于 elementwise_add 系列基准测试）
    if out is not None:  # 若提供了 out，则复用该 buffer 做 in-place 输出
        out.fill_(0)  # 先清零输出张量，避免遗留数据影响对照/打印
    # warmup
    # 预热阶段：不计时，主要消除首次调用/缓存未就绪等带来的波动
    if out is not None:  # 有 out：走写入 out 的路径
        for i in range(warmup):  # 重复 warmup 次
            perf_func(a, b, out)  # 调用待测函数，将结果写入 out
    else:  # 无 out：走返回新张量的路径
        for i in range(warmup):  # 重复 warmup 次
            _ = perf_func(a, b)  # 调用待测函数，丢弃返回值（仅触发计算）
    torch.cuda.synchronize()  # 同步 GPU，确保预热阶段全部完成再开始计时
    start = time.time()  # 记录计时起点（CPU 时间戳）
    # iters
    # 计时阶段：执行 iters 次并统计平均耗时
    if out is not None:  # 有 out：测 in-place 写入路径
        for i in range(iters):  # 重复 iters 次
            perf_func(a, b, out)  # 调用待测函数（结果写入 out）
    else:  # 无 out：测返回新张量路径
        for i in range(iters):  # 重复 iters 次
            out = perf_func(a, b)  # 每次返回新的 out（最后一次 out 用于取样打印）
    torch.cuda.synchronize()  # 同步 GPU，确保计时阶段所有 kernel 都已完成
    end = time.time()  # 记录计时终点
    total_time = (end - start) * 1000  # ms
    # 上面单位为 ms（毫秒）
    mean_time = total_time / iters  # 计算平均每次迭代耗时（毫秒）
    out_info = f"out_{tag}"  # 组装输出标签
    out_val = (
        out.flatten().detach().cpu().numpy().tolist()[:2]
    )  # 展平并拷到 CPU，仅取前 2 个元素用于快速核对
    out_val = [round(v, 8) for v in out_val]  # 将打印值四舍五入到 8 位小数，便于对比
    print(
        f"{out_info:>18}: {out_val}, time:{mean_time:.8f}ms"
    )  # 打印标签、输出前两项以及平均耗时
    if show_all:  # 若需要查看全部元素
        print(out)  # 打印完整输出张量
    return out, mean_time  # 返回输出张量与平均耗时（ms）


Ss = [1024, 2048, 4096]  # S 维度候选列表（这里对应矩阵的第一维）
Ks = [1024, 2048, 4096]  # K 维度候选列表（这里对应矩阵的第二维）
SKs = [(S, K) for S in Ss for K in Ks]  # 生成所有 (S, K) 组合，便于循环测试

for S, K in SKs:  # 遍历所有 (S, K) 形状组合进行性能对比
    print("-" * 85)  # 打印分隔线（更易阅读）
    print(" " * 40 + f"S={S}, K={K}")  # 打印当前测试形状
    a = (
        torch.randn((S, K)).cuda().float().contiguous()
    )  # 生成随机输入 a：搬到 GPU，转为 float32，并保证连续内存
    b = (
        torch.randn((S, K)).cuda().float().contiguous()
    )  # 生成随机输入 b：搬到 GPU，转为 float32，并保证连续内存
    c = (
        torch.zeros_like(a).cuda().float().contiguous()
    )  # 生成输出 buffer c：与 a 同形状，全零，GPU 上，float32，连续
    run_benchmark(
        lib.elementwise_add_f32, a, b, "f32", c
    )  # 测自定义 f32 标量版本 elementwise add
    run_benchmark(
        lib.elementwise_add_f32x4, a, b, "f32x4", c
    )  # 测自定义 f32 向量化 x4 版本
    run_benchmark(
        partial(torch.add, out=c), a, b, "f32_th"
    )  # 测 PyTorch torch.add（指定 out，复用 buffer）

    print("-" * 85)  # 打印分隔线（开始 f16 部分）
    a_f16 = a.half().contiguous()  # 将 a 转为 float16，并确保内存连续
    b_f16 = b.half().contiguous()  # 将 b 转为 float16，并确保内存连续
    c_f16 = c.half().contiguous()  # 将 c 转为 float16，并确保内存连续
    run_benchmark(
        lib.elementwise_add_f16, a_f16, b_f16, "f16", c_f16
    )  # 测自定义 f16 标量版本
    run_benchmark(
        lib.elementwise_add_f16x2, a_f16, b_f16, "f16x2", c_f16
    )  # 测自定义 f16 向量化 x2 版本
    run_benchmark(
        lib.elementwise_add_f16x8, a_f16, b_f16, "f16x8", c_f16
    )  # 测自定义 f16 向量化 x8 版本
    run_benchmark(  # 多行调用：测试打包/对齐优化的 f16x8 pack 版本
        lib.elementwise_add_f16x8_pack,
        a_f16,
        b_f16,
        "f16x8pack",
        c_f16,  # 测打包/对齐优化的 f16x8 pack 版本
    )  # run_benchmark(...) 调用结束
    run_benchmark(
        partial(torch.add, out=c_f16), a_f16, b_f16, "f16_th"
    )  # 测 PyTorch torch.add（float16，指定 out）
    print("-" * 85)  # 打印分隔线（结束当前形状）
