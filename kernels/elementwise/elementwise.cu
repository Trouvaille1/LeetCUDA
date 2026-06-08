#include <algorithm>          // C++ 标准库算法（如 min/max/sort 等）
#include <cuda_bf16.h>        // CUDA bfloat16 类型/指令支持
#include <cuda_fp16.h>        // CUDA half/half2 类型与 FP16 运算支持
#include <cuda_fp8.h>         // CUDA FP8 类型支持（本文件当前未直接使用）
#include <cuda_runtime.h>     // CUDA Runtime API（kernel 启动/线程索引等）
#include <float.h>            // 浮点相关常量/宏（如 FLT_MAX 等）
#include <stdio.h>            // C 标准 IO
#include <stdlib.h>           // C 标准库（内存/随机数等）
// NOTE: Pytorch有c++的头文件，用于打通python和c++，从而实现绑定。
// NOTE: 也就是说，使用c++写的wrapper函数的输入输出是torch::Tensor.
#include <torch/extension.h>  // PyTorch 扩展（pybind11 绑定入口等）
#include <torch/types.h>      // PyTorch 类型定义
#include <vector>             // C++ 标准库 vector

#define WARP_SIZE 32
#define WARP_SIZE 32                                                     // 一个 warp 的线程数（NVIDIA 通常为 32）
#define INT4(value) (reinterpret_cast<int4*>(&(value))[0])               // 将地址按 int4（128-bit）重解释并一次性读/写
#define FLOAT4(value) (reinterpret_cast<float4*>(&(value))[0])           // 将地址按 float4（4 个 float）重解释并矢量化访存
#define HALF2(value) (reinterpret_cast<half2*>(&(value))[0])             // 将地址按 half2（2 个 half）重解释并矢量化访存
#define BFLOAT2(value) (reinterpret_cast<__nv_bfloat162*>(&(value))[0])  // 将地址按 bfloat16x2 重解释
#define LDST128BITS(value) (reinterpret_cast<float4*>(&(value))[0])      // 用 float4 作为载体实现 128-bit load/store

// FP32
// FP32（float32，单精度）
// ElementWise Add grid(N/256),
// 逐元素相加：网格配置 grid(N/256),
// block(256) a: Nx1, b: Nx1, c: Nx1, c = elementwise_add(a, b)
// block(256)，a/b/c 视为长度 N 的一维数组，c = a + b（逐元素）
// NOTE: 每个线程处理1个float
__global__ void elementwise_add_f32_kernel(float* a, float* b, float* c,
                                           int N) {   // FP32 标量版本：每个线程处理 1 个元素，N 为总元素数
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // 计算当前线程对应的全局元素下标
    if (idx < N)                                      // 越界保护：只处理有效范围
        c[idx] = a[idx] + b[idx];                     // 逐元素相加并写回输出
}  // elementwise_add_f32_kernel 结束

// ElementWise Add + Vec4
// 逐元素相加 + Vec4（每线程处理 4 个 float）
// grid(N/256), block(256/4)
// 网格配置 grid(N/256)，线程块大小 block(256/4)：用更少线程覆盖同样元素数
// a: Nx1, b: Nx1, c: Nx1, c = elementwise_add(a, b)
// a/b/c 视为长度 N 的一维数组，c = a + b（逐元素）
// NOTE: 每个线程处理4个float
__global__ void elementwise_add_f32x4_kernel(float* a, float* b, float* c,
                                             int N) {       // FP32 Vec4 版本：每线程处理 4 个连续 float
    int idx = 4 * (blockIdx.x * blockDim.x + threadIdx.x);  // 线程负责的起始元素下标（按 4 对齐）
    if ((idx + 3) < N) {                                    // 快速路径：剩余元素足够 4 个，安全使用 float4
        float4 reg_a = FLOAT4(a[idx]);                      // 以 float4 方式一次性加载 4 个 a 元素到寄存器
        float4 reg_b = FLOAT4(b[idx]);                      // 以 float4 方式一次性加载 4 个 b 元素到寄存器
        float4 reg_c;                                       // 准备寄存器中的输出向量
        reg_c.x = reg_a.x + reg_b.x;                        // 第 0 个元素相加
        reg_c.y = reg_a.y + reg_b.y;                        // 第 1 个元素相加
        reg_c.z = reg_a.z + reg_b.z;                        // 第 2 个元素相加
        reg_c.w = reg_a.w + reg_b.w;                        // 第 3 个元素相加
        FLOAT4(c[idx]) = reg_c;                             // 以 float4 方式一次性写回 4 个输出元素
    } else if (idx < N) {                                    // 尾部处理：不足 4 个时逐元素计算，避免越界
        for (int i = 0; (idx + i) < N; i++) {
            c[idx + i] = a[idx + i] + b[idx + i];
        }
    }  // 边界分支结束
}  // elementwise_add_f32x4_kernel 结束

// FP16
// FP16（float16/half，半精度）
// ElementWise Add grid(N/256),
// 逐元素相加：网格配置 grid(N/256),
// block(256) a: Nx1, b: Nx1, c: Nx1, c = elementwise_add(a, b)
// block(256)，a/b/c 视为长度 N 的一维数组，c = a + b（逐元素）
__global__ void elementwise_add_f16_kernel(half* a, half* b, half* c, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // 计算当前线程对应的全局元素下标
    if (idx < N)                                      // 越界保护
        c[idx] = __hadd(a[idx], b[idx]);              // 使用 half 加法指令逐元素相加
}  // elementwise_add_f16_kernel 结束

// a: Nx1, b: Nx1, c: Nx1, c = elementwise_add(a, b)
// a/b/c 视为长度 N 的一维数组，c = a + b（逐元素）
__global__ void elementwise_add_f16x2_kernel(half* a, half* b, half* c, int N) {
    int idx = 2 * (blockIdx.x * blockDim.x + threadIdx.x);  // 每线程处理 2 个 half，因此全局下标按 2 步进
    if ((idx + 1) < N) {                                    // 快速路径：剩余元素足够 2 个，安全使用 half2
        half2 reg_a = HALF2(a[idx]);                        // 以 half2 方式加载 2 个 a 元素
        half2 reg_b = HALF2(b[idx]);                        // 以 half2 方式加载 2 个 b 元素
        half2 reg_c;                                        // 输出 half2
        reg_c.x = __hadd(reg_a.x, reg_b.x);                 // 第 0 个 half 相加
        reg_c.y = __hadd(reg_a.y, reg_b.y);                 // 第 1 个 half 相加
        HALF2(c[idx]) = reg_c;                              // 以 half2 方式写回 2 个输出元素
    } else if (idx < N) {                                    // 尾部处理：只剩 1 个 half 时用标量加法
        c[idx] = __hadd(a[idx], b[idx]);
    }  // 边界分支结束
}  // elementwise_add_f16x2_kernel 结束

__global__ void elementwise_add_f16x8_kernel(half* a, half* b, half* c, int N) {
    int idx = 8 * (blockIdx.x * blockDim.x + threadIdx.x);  // 每线程处理 8 个 half（4 个 half2），起始下标按 8 步进
    if ((idx + 7) < N) {                                    // 快速路径：剩余元素足够 8 个，安全使用 4 个 half2
        half2 reg_a_0 = HALF2(a[idx + 0]);                  // 加载 a[idx+0, idx+1]（half2）
        half2 reg_a_1 = HALF2(a[idx + 2]);                  // 加载 a[idx+2, idx+3]（half2）
        half2 reg_a_2 = HALF2(a[idx + 4]);                  // 加载 a[idx+4, idx+5]（half2）
        half2 reg_a_3 = HALF2(a[idx + 6]);                  // 加载 a[idx+6, idx+7]（half2）
        half2 reg_b_0 = HALF2(b[idx + 0]);                  // 加载 b[idx+0, idx+1]（half2）
        half2 reg_b_1 = HALF2(b[idx + 2]);                  // 加载 b[idx+2, idx+3]（half2）
        half2 reg_b_2 = HALF2(b[idx + 4]);                  // 加载 b[idx+4, idx+5]（half2）
        half2 reg_b_3 = HALF2(b[idx + 6]);                  // 加载 b[idx+6, idx+7]（half2）
        half2 reg_c_0, reg_c_1, reg_c_2, reg_c_3;           // 4 个 half2 输出寄存器（共 8 个 half）
        reg_c_0.x = __hadd(reg_a_0.x, reg_b_0.x);           // idx+0 相加
        reg_c_0.y = __hadd(reg_a_0.y, reg_b_0.y);           // idx+1 相加
        reg_c_1.x = __hadd(reg_a_1.x, reg_b_1.x);           // idx+2 相加
        reg_c_1.y = __hadd(reg_a_1.y, reg_b_1.y);           // idx+3 相加
        reg_c_2.x = __hadd(reg_a_2.x, reg_b_2.x);           // idx+4 相加
        reg_c_2.y = __hadd(reg_a_2.y, reg_b_2.y);           // idx+5 相加
        reg_c_3.x = __hadd(reg_a_3.x, reg_b_3.x);           // idx+6 相加
        reg_c_3.y = __hadd(reg_a_3.y, reg_b_3.y);           // idx+7 相加
        HALF2(c[idx + 0]) = reg_c_0;                        // 写回 c[idx+0, idx+1]
        HALF2(c[idx + 2]) = reg_c_1;  // 写回 c[idx+2, idx+3]
        HALF2(c[idx + 4]) = reg_c_2;  // 写回 c[idx+4, idx+5]
        HALF2(c[idx + 6]) = reg_c_3;  // 写回 c[idx+6, idx+7]
    } else if (idx < N) {                                    // 尾部处理：不足 8 个时逐元素计算，避免越界
        for (int i = 0; (idx + i) < N; i++) {
            c[idx + i] = __hadd(a[idx + i], b[idx + i]);
        }
    }  // 边界分支结束
}  // elementwise_add_f16x8_kernel 结束

// NOTE: 是在很多情况下的最优实现
__global__ void elementwise_add_f16x8_pack_kernel(half* a, half* b, half* c,
                                                  int N) {  // FP16 x8 pack：用 128-bit 向量化 load/store 进行优化
    int idx = 8 * (blockIdx.x * blockDim.x + threadIdx.x);  // 每线程处理 8 个 half（128 bit），起始下标按 8 步进
    if ((idx + 7) < N) {                                        // 快速路径：剩余元素足够 8 个，安全使用 128-bit load/store
        // temporary register(memory), .local space in ptx, addressable
        // 临时寄存器（可寻址的局部数组），通常会落在 PTX 的 .local 空间
        half pack_a[8], pack_b[8], pack_c[8];  // 8x16 bits=128 bits.
        // 8 个 half（每个 16 bit）合计 128 bit
        // reinterpret as float4 and load 128 bits in 1 memory issue.
        // 将 half 数组按 float4 重解释，从而一次 memory 指令加载 128 bit
        LDST128BITS(pack_a[0]) = LDST128BITS(a[idx]);  // load 128 bits
        // 加载 128 bit（对应 8 个 half）到 pack_a
        LDST128BITS(pack_b[0]) = LDST128BITS(b[idx]);  // load 128 bits
                                                       // 加载 128 bit（对应 8 个 half）到 pack_b

#pragma unroll
        // 提示编译器展开循环，减少分支/循环开销
        for (int i = 0; i < 8; i += 2) {
            // 每次处理 1 个 half2（2 个 half），共处理 4 个 half2 覆盖 8 个 half
            // __hadd2 for half2 x 4
            // 对 4 个 half2 使用 __hadd2 做矢量化加法
            HALF2(pack_c[i]) = __hadd2(HALF2(pack_a[i]), HALF2(pack_b[i]));
            // 取出 pack_a/pack_b 的 half2，做 half2 加法，写入 pack_c
        }
        // reinterpret as float4 and store 128 bits in 1 memory issue.
        // 将 pack_c 按 float4 重解释，从而一次 memory 指令存回 128 bit
        LDST128BITS(c[idx]) = LDST128BITS(pack_c[0]);
        // 以 128-bit 向量化方式写回 8 个 half 到输出 c
    } else if (idx < N) {
        // 尾部处理：不足 8 个 half 时，逐元素做标量 half 加法并写回
        for (int i = 0; idx + i < N; i++) {
            // 遍历剩余有效元素（避免越界）
            c[idx + i] = __hadd(a[idx + i], b[idx + i]);
            // 标量 half 加法：c[idx+i] = a[idx+i] + b[idx+i]
        }
    }
}  // elementwise_add_f16x8_pack_kernel 结束

#define STRINGFY(str) #str
// 将宏参数转为字符串（配合 STRINGFY(func) 得到函数名字符串）
#define TORCH_BINDING_COMMON_EXTENSION(func) \
    /* 在 pybind11 模块中注册一个同名函数 */ \
    m.def(STRINGFY(func), &func, STRINGFY(func));  // m.def(name, fn, doc)：绑定 C++ 函数到 Python

#define CHECK_TORCH_TENSOR_DTYPE(T, th_type)                                                          \
    /* 检查 Tensor 的 dtype 是否与期望 th_type 一致 */                                                \
    if (((T).options().dtype() != (th_type))) {                    /* 若不一致则报错 */               \
        std::cout << "Tensor Info:" << (T).options() << std::endl; /* 打印 Tensor options 便于定位 */ \
        throw std::runtime_error("values must be " #th_type);      /* 抛出类型不匹配异常 */           \
    }  // CHECK_TORCH_TENSOR_DTYPE 结束

// 在这里生成wrapper函数，供python调用
#define TORCH_BINDING_ELEM_ADD(packed_type, th_type, element_type, n_elements)                                                                                                 \
    void elementwise_add_##packed_type(torch::Tensor a, torch::Tensor b, /* 生成一个名为 elementwise_add_<packed_type> 的包装函数（供 Python 调用） */                         \
                                       torch::Tensor c) {                                                                                                                      \
        CHECK_TORCH_TENSOR_DTYPE(a, (th_type)) /* 校验 a 的 dtype */                                                                                                           \
        CHECK_TORCH_TENSOR_DTYPE(b, (th_type)) /* 校验 b 的 dtype */                                                                                                           \
        CHECK_TORCH_TENSOR_DTYPE(c, (th_type)) /* 校验 c 的 dtype */                                                                                                           \
        const int ndim = a.dim();              /* 获取张量维度数 */                                                                                                            \
        if (ndim != 2) {                       /* 非二维：按扁平化总元素数处理 */                                                                                              \
            int N = 1;                         /* 计算总元素数 N */                                                                                                            \
            for (int i = 0; i < ndim; ++i) {   /* 遍历每一维 */                                                                                                                \
                N *= a.size(i);                /* 累乘得到总元素数 */                                                                                                          \
            } /* 总元素数计算结束 */                                                                                                                                           \
            dim3 block(256 / (n_elements));                                                                                /* 每块线程数：每线程处理 n_elements 个元素 */      \
            dim3 grid((N + 256 - 1) / 256);                                                                                /* 网格大小：覆盖 N 个元素（按 256 元素/块估算） */ \
            elementwise_add_##packed_type##_kernel<<<grid, block>>>(                                                       /* 启动对应 packed_type 的 kernel */                \
                                                                    reinterpret_cast<element_type*>(a.data_ptr()),         /* a 的数据指针转为 element_type* */                \
                                                                    reinterpret_cast<element_type*>(b.data_ptr()),         /* b 的数据指针转为 element_type* */                \
                                                                    reinterpret_cast<element_type*>(c.data_ptr()), N);     /* c 的数据指针转为 element_type*，并传入 N */      \
        } else {                                                                                                           /* 二维：尝试用 2D 形状做更合适的 grid/block */     \
            const int S = a.size(0);                                                                                       /* 第一维（行数） */                                \
            const int K = a.size(1);                                                                                       /* 第二维（列数） */                                \
            const int N = S * K;                                                                                           /* 总元素数（二维） */                              \
            if ((K / (n_elements)) <= 1024) {  /*一个block中最多只能有1024个线程*/                                             /* 若每行需要的线程数不超过 1024（CUDA 上限） */    \
                dim3 block(K / (n_elements));                                                                              /* 每行一个 block：线程数 = K / n_elements */       \
                dim3 grid(S); /*NOTE: 这里对S行的矩阵设置了S个Block，每个block处理一行即可。cuda kernel代码相当于是一个kernel做的事，当做是一维向量处理即可 */  /* grid.x = 行数 S：每个 block 处理一行 */          \
                elementwise_add_##packed_type##_kernel<<<grid, block>>>(                                                   /* 启动 kernel（按行并行） */                       \
                                                                        reinterpret_cast<element_type*>(a.data_ptr()),     /* a 指针 */                                        \
                                                                        reinterpret_cast<element_type*>(b.data_ptr()),     /* b 指针 */                                        \
                                                                        reinterpret_cast<element_type*>(c.data_ptr()), N); /* c 指针与总元素数 N */                            \
            } else {                                                                                                       /* 否则退化为 1D 网格（避免 block 过大） */         \
                int N = 1;                                                                                                 /* 重新计算总元素数（防止形状变化） */              \
                for (int i = 0; i < ndim; ++i) {                                                                           /* 遍历维度 */                                      \
                    N *= a.size(i);                                                                                        /* 累乘得到 N */                                    \
                } /* N 计算结束 */                                                                                                                                             \
                dim3 block(256 / (n_elements));                                                                            /* 1D 情况下固定每块处理 256 个标量元素 */          \
                dim3 grid((N + 256 - 1) / 256);                                                                            /* 计算网格大小覆盖所有元素 */                      \
                elementwise_add_##packed_type##_kernel<<<grid, block>>>(                                                   /* 启动 kernel（1D 覆盖） */                        \
                                                                        reinterpret_cast<element_type*>(a.data_ptr()),     /* a 指针 */                                        \
                                                                        reinterpret_cast<element_type*>(b.data_ptr()),     /* b 指针 */                                        \
                                                                        reinterpret_cast<element_type*>(c.data_ptr()), N); /* c 指针与 N */                                    \
            } /* 1D/2D 选择结束 */                                                                                                                                             \
        } /* ndim 分支结束 */                                                                                                                                                  \
    }

// 使用上面的宏生成多个不同 packed_type 的 C++ 包装函数（并在后续暴露给 Python）
TORCH_BINDING_ELEM_ADD(f32, torch::kFloat32, float, 1)
TORCH_BINDING_ELEM_ADD(f32x4, torch::kFloat32, float, 4)
TORCH_BINDING_ELEM_ADD(f16, torch::kHalf, half, 1)
TORCH_BINDING_ELEM_ADD(f16x2, torch::kHalf, half, 2)
TORCH_BINDING_ELEM_ADD(f16x8, torch::kHalf, half, 8)
TORCH_BINDING_ELEM_ADD(f16x8_pack, torch::kHalf, half, 8)


// PYBIND11_MODULE是Pybind11提供的宏，被Import时，自动执行PYBIND11_MODULE
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // pybind11 模块入口：TORCH_EXTENSION_NAME 由 PyTorch 扩展构建系统自动注入
    TORCH_BINDING_COMMON_EXTENSION(elementwise_add_f32)         // 绑定 FP32 标量版本到 Python
    TORCH_BINDING_COMMON_EXTENSION(elementwise_add_f32x4)       // 绑定 FP32 Vec4 版本到 Python
    TORCH_BINDING_COMMON_EXTENSION(elementwise_add_f16)         // 绑定 FP16 标量版本到 Python
    TORCH_BINDING_COMMON_EXTENSION(elementwise_add_f16x2)       // 绑定 FP16 x2 版本到 Python
    TORCH_BINDING_COMMON_EXTENSION(elementwise_add_f16x8)       // 绑定 FP16 x8 版本到 Python
    TORCH_BINDING_COMMON_EXTENSION(elementwise_add_f16x8_pack)  // 绑定 FP16 x8 pack 版本到 Python
}  // PYBIND11_MODULE 结束
