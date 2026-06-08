#include <algorithm>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <torch/extension.h>
#include <torch/types.h>
#include <vector>

// 这里的warp_size指的是一个block一共有256个线程
#define WARP_SIZE 256
// 这里的warp_size_s指的是一行有16个元素
#define WARP_SIZE_S 16
#define PAD 1
#define INT4(value) (reinterpret_cast<int4 *>(&(value))[0])
#define FLOAT4(value) (reinterpret_cast<float4 *>(&(value))[0])
#define HALF2(value) (reinterpret_cast<half2 *>(&(value))[0])
#define LDST128BITS(value) (reinterpret_cast<float4 *>(&(value))[0])

// FP32
// col2row means read x[row][col] and write y[col][row]
__global__ void mat_transpose_f32_col2row_kernel(float *x, float *y,
                                                 const int row, const int col) {
  const int global_idx = blockIdx.x * blockDim.x + threadIdx.x;//global_idx= block外+block内
  //有了旧矩阵上的坐标，来算新矩阵上的坐标
  const int global_row = global_idx / col;
  const int global_col = global_idx % col;
  if (global_idx < row * col) {
    y[global_col * row + global_row] = x[global_idx];
  }
}

// row2col means read x[col][row] and write y[row][col]
// 一般row2col性能好一些，合并内存访问
__global__ void mat_transpose_f32_row2col_kernel(float *x, float *y,
                                                 const int row, const int col) {
  const int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  //有了新矩阵上的坐标，来算旧矩阵上的坐标
  const int global_col = global_idx / row;
  const int global_row = global_idx % row;
  if (global_idx < row * col) {
    y[global_idx] = x[global_row * col + global_col];
  }
}

__global__ void mat_transpose_f32x4_col2row_kernel(float *x, float *y,
                                                   const int row,
                                                   const int col) {
  int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int global_col = (global_idx * 4) % col;
  int global_row = (global_idx * 4) / col;

  if (global_row < row && global_col + 3 < col) {
    float4 x_val = reinterpret_cast<float4 *>(x)[global_idx];

    y[global_col * row + global_row] = x_val.x;
    y[(global_col + 1) * row + global_row] = x_val.y;
    y[(global_col + 2) * row + global_row] = x_val.z;
    y[(global_col + 3) * row + global_row] = x_val.w;
  }
}
__global__ void mat_transpose_f32x4_row2col_kernel(float *x, float *y,
                                                   const int row,
                                                   const int col) {
  const int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int global_col = (global_idx * 4) / row;
  const int global_row = (global_idx * 4) % row;

  if (global_row < row && global_col < col) {
    float4 x_val;
    x_val.x = x[global_row * col + global_col];
    x_val.y = x[(global_row + 1) * col + global_col];
    x_val.z = x[(global_row + 2) * col + global_col];
    x_val.w = x[(global_row + 3) * col + global_col];
    reinterpret_cast<float4 *>(y)[global_idx] = FLOAT4(x_val);
  }
}

// work for row == col
// 方阵转置
//float *x: [row][col]
//float *y: [col][row]
// block: dim3(16, 16)
// grid: dim3(M/16, N/16)
__global__ void mat_transpose_f32_diagonal2d_kernel(float *x, float *y, int row,
                                                    int col) {
  // 对角线重排
  // 用旧坐标去算新坐标
  const int block_y = blockIdx.x;//新的blockidx.y
  // 下面两种写法等价
  // const int block_x = (blockIdx.x + blockIdx.y) % gridDim.x;//新的blockidx.x
  const int block_x = blockIdx.y;
  const int global_col = threadIdx.x + blockDim.x * block_x;
  const int global_row = threadIdx.y + blockDim.y * block_y;
  if (global_col < col && global_row < row) {
    // 以下这两种写法等价
    y[global_row * col + global_col] = x[global_col * row + global_row];
    // y[global_col * row + global_row] = x[global_row * col + global_col];
  }

  // hanggu 以y坐标为基准，计算x坐标
  // const int block_x_in_input=blockIdx.y;
  // const int block_y_in_input=blockIdx.x;

  // int global_col = block_y_in_input * blockDim.y + threadIdx.y;
  // int global_row = block_x_in_input * blockDim.x + threadIdx.x;
  // if (global_col < col && global_row < row) {
  //   y[global_row * col + global_col] = x[global_col * row + global_row];
  // }
}

__global__ void mat_transpose_f32_col2row2d_kernel(float *x, float *y,
                                                   const int row,
                                                   const int col) {
  const int global_x = blockIdx.x * blockDim.x + threadIdx.x;
  const int global_y = blockIdx.y * blockDim.y + threadIdx.y;
  if (global_x < col && global_y < row) {
    y[global_x * row + global_y] = x[global_y * col + global_x];
  }
}

__global__ void mat_transpose_f32_row2col2d_kernel(float *x, float *y,
                                                   const int row,
                                                   const int col) {
  const int global_x = blockIdx.x * blockDim.x + threadIdx.x;
  const int global_y = blockIdx.y * blockDim.y + threadIdx.y;
  if (global_y < col && global_x < row) {
    y[global_y * row + global_x] = x[global_x * col + global_y];
  }
}

__global__ void mat_transpose_f32x4_col2row2d_kernel(float *x, float *y,
                                                     const int row,
                                                     const int col) {
  const int global_x = blockIdx.x * blockDim.x + threadIdx.x;
  const int global_y = blockIdx.y * blockDim.y + threadIdx.y;
  if (global_x * 4 + 3 < col && global_y < row) {
    float4 x_val = reinterpret_cast<float4 *>(x)[global_y * col / 4 + global_x];
    y[(global_x * 4) * row + global_y] = x_val.x;
    y[(global_x * 4 + 1) * row + global_y] = x_val.y;
    y[(global_x * 4 + 2) * row + global_y] = x_val.z;
    y[(global_x * 4 + 3) * row + global_y] = x_val.w;
  }
}

// row2col means read x[col][row] and write y[row][col]
__global__ void mat_transpose_f32x4_row2col2d_kernel(float *x, float *y,
                                                     const int row,
                                                     const int col) {
  // NOTE: transpose是一个element-wise操作，所以直接定位到线程即可，不需要先定位到block，不然写起来很麻烦
  const int global_x = blockIdx.x * blockDim.x + threadIdx.x;
  const int global_y = blockIdx.y * blockDim.y + threadIdx.y;
  if (global_y * 4 + 3 < row && global_x < col) {
    float4 x_val;
    x_val.x = x[(global_y * 4) * col + global_x];
    x_val.y = x[(global_y * 4 + 1) * col + global_x];
    x_val.z = x[(global_y * 4 + 2) * col + global_x];
    x_val.w = x[(global_y * 4 + 3) * col + global_x];
    reinterpret_cast<float4 *>(y)[global_x * row / 4 + global_y] =
        FLOAT4(x_val);
  }

  // hanggu
  // 定位当前block在输入输出两个矩阵中的基地址
  // float* x_basePTR_ThisBlock= x+blockIdx.y*blockDim.y*col+blockIdx.x*blockDim.x;
  // float* y_basePTR_ThisBlock= y+blockIdx.x*blockDim.x*row+blockIdx.y*blockDim.y;

  // float4 x_val;
  // x_val.x = x_basePTR_ThisBlock[blockDim.y*threadIdx.x+threadIdx.y*4];
  // x_val.y = x_basePTR_ThisBlock[blockDim.y*threadIdx.x+threadIdx.y*4+1];
  // x_val.z = x_basePTR_ThisBlock[blockDim.y*threadIdx.x+threadIdx.y*4+2];
  // x_val.w = x_basePTR_ThisBlock[blockDim.y*threadIdx.x+threadIdx.y*4+3];
  // reinterpret_cast<float4 *>(y_basePTR_ThisBlock)[blockDim.x*threadIdx.y+threadIdx.x*4] = FLOAT4(x_val);

  // 用“基址 + 偏移”的方式改写（保持与上面注释里的正确实现一致）
  // 注意：global_y 是 (row/4) 的行组索引，所以真实起始行是 global_y * 4；
  //      行主序矩阵的步长是 col（不是 blockDim.y）。
  // const int global_x = blockIdx.x * blockDim.x + threadIdx.x;
  // const int global_y = blockIdx.y * blockDim.y + threadIdx.y;
  // if (global_y * 4 + 3 < row && global_x < col) {
  //     float* x_basePTR_ThisThread = x + (global_y * 4) * col + global_x;
  //     float4 x_val;
  //     x_val.x = x_basePTR_ThisThread[0 * col];
  //     x_val.y = x_basePTR_ThisThread[1 * col];
  //     x_val.z = x_basePTR_ThisThread[2 * col];
  //     x_val.w = x_basePTR_ThisThread[3 * col];
  //     reinterpret_cast<float4*>(y)[global_x * row / 4 + global_y] = FLOAT4(x_val);
  // }

}

// 共享内存版本
__global__ void mat_transpose_f32x4_shared_col2row2d_kernel(float *x, float *y,
                                                            const int row,
                                                            const int col) {
  const int global_x = blockIdx.x * blockDim.x + threadIdx.x;
  const int global_y = blockIdx.y * blockDim.y + threadIdx.y;
  const int local_x = threadIdx.x;
  const int local_y = threadIdx.y;
  __shared__ float tile[WARP_SIZE_S][WARP_SIZE_S * 4];
  if (global_x * 4 + 3 < col + 3 && global_y < row) {
    // load value from x to shared memory
    float4 x_val = reinterpret_cast<float4 *>(x)[global_y * col / 4 + global_x];
    FLOAT4(tile[local_y][local_x * 4]) = FLOAT4(x_val);
    __syncthreads();
    float4 smem_val;
    // load value from shared memory to y.
    // add STRIDE to satisfied different block size.
    constexpr int STRIDE = WARP_SIZE_S / 4;
    smem_val.x = tile[(local_y % STRIDE) * 4][local_x * 4 + local_y / STRIDE];
    smem_val.y =
        tile[(local_y % STRIDE) * 4 + 1][local_x * 4 + local_y / STRIDE];
    smem_val.z =
        tile[(local_y % STRIDE) * 4 + 2][local_x * 4 + local_y / STRIDE];
    smem_val.w =
        tile[(local_y % STRIDE) * 4 + 3][local_x * 4 + local_y / STRIDE];
    // map index n*n to (n/4)*(n*4)
    const int bid_y = blockIdx.y * blockDim.y;
    const int out_y = global_x * 4 + local_y / STRIDE;
    const int out_x = (local_y % STRIDE) * 4 + bid_y;
    reinterpret_cast<float4 *>(y)[(out_y * row + out_x) / 4] = FLOAT4(smem_val);
  }
}

// 共享内存版本, row2col
// 直接定位到线程需要处理的数据，不需要先定位到block
// block(16,16)
__global__ void mat_transpose_f32x4_shared_row2col2d_kernel(float *x, float *y,  // 共享内存优化的转置 kernel：每线程处理 4 个 float（row2col）
                                                            const int row,  // 输入矩阵 x 的行数（同时也是输出矩阵 y 的列数）
                                                            const int col) {  // 输入矩阵 x 的列数（同时也是输出矩阵 y 的行数）
  const int global_x = blockIdx.x * blockDim.x + threadIdx.x;  // 当前线程处理的全局列索引（对应 x 的列、y 的行）
  const int global_y = blockIdx.y * blockDim.y + threadIdx.y;  // 当前线程处理的“行组(row/4)索引”（每个线程读取 4 行）
  const int local_x = threadIdx.x;  // block 内局部 x 坐标（列方向）
  const int local_y = threadIdx.y;  // block 内局部 y 坐标（行组方向）
  __shared__ float tile[WARP_SIZE_S * 4][WARP_SIZE_S];  // shared memory tile：存放 4*WARP_SIZE_S 行 × WARP_SIZE_S 列的数据块
  if (global_y * 4 < row && global_x < col) {  // 边界判断：确保至少第 0 行有效且列不越界（后续会访问到 global_y*4+3）
    // load value from x to shared memory
    // NOTE: 将 x 中的数据加载到 shared memory.一个线程处理x中竖着的4个元素
    float4 x_val;  // 暂存从 x 读取的 4 个标量（同一列、连续 4 行）
    x_val.x = x[(global_y * 4) * col + global_x];  // 读取 x 的第 (global_y*4+0) 行、第 global_x 列
    x_val.y = x[(global_y * 4 + 1) * col + global_x];  // 读取 x 的第 (global_y*4+1) 行、第 global_x 列
    x_val.z = x[(global_y * 4 + 2) * col + global_x];  // 读取 x 的第 (global_y*4+2) 行、第 global_x 列
    x_val.w = x[(global_y * 4 + 3) * col + global_x];  // 读取 x 的第 (global_y*4+3) 行、第 global_x 列
    tile[local_y * 4][local_x] = x_val.x;  // 写入 tile 的第 (local_y*4+0) 行、第 local_x 列
    tile[local_y * 4 + 1][local_x] = x_val.y;  // 写入 tile 的第 (local_y*4+1) 行、第 local_x 列
    tile[local_y * 4 + 2][local_x] = x_val.z;  // 写入 tile 的第 (local_y*4+2) 行、第 local_x 列
    tile[local_y * 4 + 3][local_x] = x_val.w;  // 写入 tile 的第 (local_y*4+3) 行、第 local_x 列
    __syncthreads();  // 等待整个 block 都完成对 tile 的写入，避免读到未写完的数据
    // NOTE: 上面是填充SMEM,下面是使用这个SMEM填充y中的block，一个线程处理smem中横着的4个元素（与上半部分不同）
    // NOTE: 前半部分的以输入为主，local_x在输入中是横着的，在tile中也是横着的；后半部分以输出为主，local_x在输出中是横着的，在tile中是竖着的。
    float4 smem_val;  // 从 shared memory 取出的 4 个转置后元素（对应输出 y 的 4 个连续位置）
    // load value from shared memory to y.
    // 从 shared memory 读取数据并写回到 y（完成转置后的重排/合并写）
    // add STRIDE to satisfied different block size.
    // 通过 STRIDE 进行索引重排，适配不同 block 形状并改善访存/合并写
    // map index n*n to (n/4)*(n*4) 这里说的是原来一个block的形状是16*16，现在一个block的逻辑形状是64*4，warp的形状也改变了。通过重新计算索引构建新旧block之间的映射关系
    // 将 n×n 的访问映射到 (n/4)×(n*4) 的布局（配合每线程处理 4 个元素）
    constexpr int STRIDE = WARP_SIZE_S / 4;  // STRIDE指的是现在smem中一行（16个元素）有多少个线程
    // 将tile中的数据转置后放在smem_val中
    // NOTE: 之前读取到smem中的时候，一个warp中的16个线程是一个竖条，而现在一个warp处理4*16个数据。local_y / STRIDE是在warp内的行号，local_y % STRIDE是行内偏移。
    // NOTE: 原来一个block的形状是16*16，现在一个block的逻辑形状是64*4，warp的形状也改变了。通过重新计算索引构建新旧block之间的映射关系
    smem_val.x = tile[local_x * 4 + local_y / STRIDE][(local_y % STRIDE) * 4];  // 从 tile 取第 0 个输出值
    smem_val.y =  // 从 tile 取第 1 个输出值
        tile[local_x * 4 + local_y / STRIDE][(local_y % STRIDE) * 4 + 1];  // 对应输出的 out_y+1
    smem_val.z =  // 从 tile 取第 2 个输出值
        tile[local_x * 4 + local_y / STRIDE][(local_y % STRIDE) * 4 + 2];  // 对应输出的 out_y+2
    smem_val.w =  // 从 tile 取第 3 个输出值
        tile[local_x * 4 + local_y / STRIDE][(local_y % STRIDE) * 4 + 3];  // 对应输出的 out_y+3
    const int bid_x = blockIdx.x * blockDim.x;  // 当前 block 在输出 y 的列方向起始索引（以标量元素计）
    const int bid_y = blockIdx.y * blockDim.y;  // 当前 block 在输入/输出的行组方向起始索引（以行组计）

    const int out_y = bid_x + (local_y % STRIDE) * 4;  // 输出 y 的行索引的起始位置（对应输入 x 的列方向）
    // 注意这个out_x，先算block起始位置，再算block内warp起始位置，最后算warp内偏移
    const int out_x = bid_y * 4 + local_x * 4 + (local_y / STRIDE);  // 输出 y 的列索引（对应输入 x 的行方向）
    y[out_y * row + out_x] = smem_val.x;  // 写回 y[out_y+0, out_x]（转置后的第 0 个值）
    y[(out_y + 1) * row + out_x] = smem_val.y;  // 写回 y[out_y+1, out_x]（转置后的第 1 个值）
    y[(out_y + 2) * row + out_x] = smem_val.z;  // 写回 y[out_y+2, out_x]（转置后的第 2 个值）
    y[(out_y + 3) * row + out_x] = smem_val.w;  // 写回 y[out_y+3, out_x]（转置后的第 3 个值）
  }  // if (global_y * 4 < row && global_x < col) 结束：边界内才进行读写
}  // mat_transpose_f32x4_shared_row2col2d_kernel 结束

__global__ void mat_transpose_f32x4_shared_bcf_col2row2d_kernel(float *x,
                                                                float *y,
                                                                const int row,
                                                                const int col) {
  const int global_x = blockIdx.x * blockDim.x + threadIdx.x;
  const int global_y = blockIdx.y * blockDim.y + threadIdx.y;
  const int local_x = threadIdx.x;
  const int local_y = threadIdx.y;
  __shared__ float tile[WARP_SIZE_S][WARP_SIZE_S * 4 + PAD];
  if (global_x * 4 + 3 < col + 3 && global_y < row) {
    // load value from x to shared memory
    float4 x_val = reinterpret_cast<float4 *>(x)[global_y * col / 4 + global_x];
    tile[local_y][local_x * 4] = x_val.x;
    tile[local_y][local_x * 4 + 1] = x_val.y;
    tile[local_y][local_x * 4 + 2] = x_val.z;
    tile[local_y][local_x * 4 + 3] = x_val.w;
    __syncthreads();
    float4 smem_val;
    // load value from shared memory to y.
    // add STRIDE to satisfied different block size.
    constexpr int STRIDE = WARP_SIZE_S / 4;
    smem_val.x = tile[(local_y % STRIDE) * 4][local_x * 4 + local_y / STRIDE];
    smem_val.y =
        tile[(local_y % STRIDE) * 4 + 1][local_x * 4 + local_y / STRIDE];
    smem_val.z =
        tile[(local_y % STRIDE) * 4 + 2][local_x * 4 + local_y / STRIDE];
    smem_val.w =
        tile[(local_y % STRIDE) * 4 + 3][local_x * 4 + local_y / STRIDE];
    // map index n*n to (n/4)*(n*4)
    const int bid_y = blockIdx.y * blockDim.y;
    const int out_y = global_x * 4 + local_y / STRIDE;
    const int out_x = (local_y % STRIDE) * 4 + bid_y;
    reinterpret_cast<float4 *>(y)[(out_y * row + out_x) / 4] = FLOAT4(smem_val);
  }
}

__global__ void mat_transpose_f32x4_shared_bcf_row2col2d_kernel(float *x,
                                                                float *y,
                                                                const int row,
                                                                const int col) {
  const int global_x = blockIdx.x * blockDim.x + threadIdx.x;
  const int global_y = blockIdx.y * blockDim.y + threadIdx.y;
  const int local_x = threadIdx.x;
  const int local_y = threadIdx.y;
  __shared__ float tile[WARP_SIZE_S * 4][WARP_SIZE_S + PAD];//PAD避免bank conflict
  if (global_y * 4 < row && global_x < col) {
    // load value from x to shared memory
    float4 x_val;
    x_val.x = x[(global_y * 4) * col + global_x];
    x_val.y = x[(global_y * 4 + 1) * col + global_x];
    x_val.z = x[(global_y * 4 + 2) * col + global_x];
    x_val.w = x[(global_y * 4 + 3) * col + global_x];
    tile[local_y * 4][local_x] = x_val.x;
    tile[local_y * 4 + 1][local_x] = x_val.y;
    tile[local_y * 4 + 2][local_x] = x_val.z;
    tile[local_y * 4 + 3][local_x] = x_val.w;
    __syncthreads();
    float4 smem_val;
    // load value from shared memory to y.
    // add STRIDE to satisfied different block size.
    // map index n*n to (n/4)*(n*4)
    constexpr int STRIDE = WARP_SIZE_S / 4;
    smem_val.x = tile[local_x * 4 + local_y / STRIDE][(local_y % STRIDE) * 4];
    smem_val.y =
        tile[local_x * 4 + local_y / STRIDE][(local_y % STRIDE) * 4 + 1];
    smem_val.z =
        tile[local_x * 4 + local_y / STRIDE][(local_y % STRIDE) * 4 + 2];
    smem_val.w =
        tile[local_x * 4 + local_y / STRIDE][(local_y % STRIDE) * 4 + 3];
    const int bid_x = blockIdx.x * blockDim.x;
    const int bid_y = blockIdx.y * blockDim.y;

    const int out_y = bid_x + (local_y % STRIDE) * 4;
    const int out_x = bid_y * 4 + local_x * 4 + (local_y / STRIDE);
    y[out_y * row + out_x] = smem_val.x;
    y[(out_y + 1) * row + out_x] = smem_val.y;
    y[(out_y + 2) * row + out_x] = smem_val.z;
    y[(out_y + 3) * row + out_x] = smem_val.w;
  }
}

__global__ void mat_transpose_f32x4_shared_bcf_merge_write_row2col2d_kernel(
    float *x, float *y, const int row, const int col) {
  const int global_x = blockIdx.x * blockDim.x + threadIdx.x;
  const int global_y = blockIdx.y * blockDim.y + threadIdx.y;
  const int local_x = threadIdx.x;
  const int local_y = threadIdx.y;
  __shared__ float tile[WARP_SIZE_S * 4][WARP_SIZE_S + PAD];
  if (global_y * 4 < row && global_x < col) {
    // load value from x to shared memory
    float4 x_val;
    x_val.x = x[(global_y * 4) * col + global_x];
    x_val.y = x[(global_y * 4 + 1) * col + global_x];
    x_val.z = x[(global_y * 4 + 2) * col + global_x];
    x_val.w = x[(global_y * 4 + 3) * col + global_x];
    tile[local_y * 4][local_x] = x_val.x;
    tile[local_y * 4 + 1][local_x] = x_val.y;
    tile[local_y * 4 + 2][local_x] = x_val.z;
    tile[local_y * 4 + 3][local_x] = x_val.w;
    __syncthreads();
    float4 smem_val;
    // load value from shared memory to y.
    smem_val.x = tile[local_x * 4][local_y];
    smem_val.y = tile[local_x * 4 + 1][local_y];
    smem_val.z = tile[local_x * 4 + 2][local_y];
    smem_val.w = tile[local_x * 4 + 3][local_y];

    const int gid_x = blockIdx.x * blockDim.x;
    const int gid_y = blockIdx.y * blockDim.y * 4;
    const int out_y = gid_y + local_x * 4;
    const int out_x = gid_x + local_y;
    reinterpret_cast<float4 *>(y)[(out_x * row + out_y) / 4] = FLOAT4(smem_val);
  }
}

#define STRINGFY(str) #str
#define TORCH_BINDING_COMMON_EXTENSION(func)                                   \
  m.def(STRINGFY(func), &func, STRINGFY(func));

#define CHECK_TORCH_TENSOR_DTYPE(T, th_type)                                   \
  if (((T).options().dtype() != (th_type))) {                                  \
    std::cout << "Tensor Info:" << (T).options() << std::endl;                 \
    throw std::runtime_error("values must be " #th_type);                      \
  }

#define TORCH_BINDING_MAT_TRANSPOSE(tag, th_type, element_type, n_pack)        \
  void mat_transpose_##tag(torch::Tensor x, torch::Tensor y) {                 \
    CHECK_TORCH_TENSOR_DTYPE(x, (th_type))                                     \
    CHECK_TORCH_TENSOR_DTYPE(y, (th_type))                                     \
    const int M = x.size(0);                                                   \
    const int N = x.size(1);                                                   \
    dim3 block(WARP_SIZE);                                                     \
    dim3 grid(((N * M + WARP_SIZE - 1) / n_pack / WARP_SIZE));                 \
    mat_transpose_##tag##_kernel<<<grid, block>>>(                             \
        reinterpret_cast<element_type *>(x.data_ptr()),                        \
        reinterpret_cast<element_type *>(y.data_ptr()), M, N);                 \
  }

#define TORCH_BINDING_MAT_TRANSPOSE2D(tag, th_type, element_type,              \
                                      n_element_row, n_element_col)            \
  void mat_transpose_##tag##2d(torch::Tensor x, torch::Tensor y) {             \
    CHECK_TORCH_TENSOR_DTYPE(x, (th_type))                                     \
    CHECK_TORCH_TENSOR_DTYPE(y, (th_type))                                     \
    const int M = x.size(0);                                                   \
    const int N = x.size(1);                                                   \
    dim3 block(WARP_SIZE_S, WARP_SIZE_S);                                      \
    dim3 grid((N + WARP_SIZE_S - 1) / (WARP_SIZE_S * n_element_col),           \
              (M + WARP_SIZE_S - 1) / (WARP_SIZE_S * n_element_row));          \
    mat_transpose_##tag##2d_kernel<<<grid, block>>>(                           \
                   reinterpret_cast<element_type *>(x.data_ptr()),             \
                   reinterpret_cast<element_type *>(y.data_ptr()), M, N);      \
  }

// 1d index
TORCH_BINDING_MAT_TRANSPOSE(f32_col2row, torch::kFloat32, float, 1)
TORCH_BINDING_MAT_TRANSPOSE(f32_row2col, torch::kFloat32, float, 1)
TORCH_BINDING_MAT_TRANSPOSE(f32x4_col2row, torch::kFloat32, float, 4)
TORCH_BINDING_MAT_TRANSPOSE(f32x4_row2col, torch::kFloat32, float, 4)
// 2d index. easier for diagonal
TORCH_BINDING_MAT_TRANSPOSE2D(f32_col2row, torch::kFloat32, float, 1, 1)
TORCH_BINDING_MAT_TRANSPOSE2D(f32_row2col, torch::kFloat32, float, 1, 1)
TORCH_BINDING_MAT_TRANSPOSE2D(f32x4_col2row, torch::kFloat32, float, 1, 4)
TORCH_BINDING_MAT_TRANSPOSE2D(f32x4_row2col, torch::kFloat32, float, 4, 1)
// diagonal index method.
TORCH_BINDING_MAT_TRANSPOSE2D(f32_diagonal, torch::kFloat32, float, 1, 1)
// shared memory
TORCH_BINDING_MAT_TRANSPOSE2D(f32x4_shared_col2row, torch::kFloat32, float, 1,
                              4)
TORCH_BINDING_MAT_TRANSPOSE2D(f32x4_shared_row2col, torch::kFloat32, float, 4,
                              1)
// shared memory with bcf
TORCH_BINDING_MAT_TRANSPOSE2D(f32x4_shared_bcf_col2row, torch::kFloat32, float,
                              1, 4)
TORCH_BINDING_MAT_TRANSPOSE2D(f32x4_shared_bcf_row2col, torch::kFloat32, float,
                              4, 1)
TORCH_BINDING_MAT_TRANSPOSE2D(f32x4_shared_bcf_merge_write_row2col,
                              torch::kFloat32, float, 4, 1)

// CuTe implentations
extern void mat_transpose_cute_col2row_reg(torch::Tensor, torch::Tensor);
extern void mat_transpose_cute_row2col_reg(torch::Tensor, torch::Tensor);
extern void mat_transpose_cute_col_smem(torch::Tensor, torch::Tensor);
extern void mat_transpose_cute_row_smem(torch::Tensor, torch::Tensor);
extern void mat_transpose_cute_col_smem_swizzled(torch::Tensor, torch::Tensor);
extern void mat_transpose_cute_row_smem_swizzled(torch::Tensor, torch::Tensor);
extern void mat_transpose_cute_row_cvectorized(torch::Tensor, torch::Tensor);
extern void mat_transpose_cute_row_rvectorized(torch::Tensor, torch::Tensor);
extern void mat_transpose_cute_row_cvectorized_swizzled(torch::Tensor,
                                                        torch::Tensor);
extern void mat_transpose_cute_row_rvectorized_swizzled(torch::Tensor,
                                                        torch::Tensor);
extern void
    mat_transpose_cute_row_rvectorized_swizzled_optimized(torch::Tensor,
                                                          torch::Tensor);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // 1d index
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_f32_col2row)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_f32x4_col2row)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_f32_row2col)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_f32x4_row2col)
  // 2d index. easier for diagonal
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_f32_col2row2d)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_f32x4_col2row2d)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_f32_row2col2d)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_f32x4_row2col2d)
  // diagonal index method.
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_f32_diagonal2d)
  // shared memory optimize
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_f32x4_shared_col2row2d)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_f32x4_shared_row2col2d)
  // shared memory optimize with bcf
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_f32x4_shared_bcf_col2row2d)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_f32x4_shared_bcf_row2col2d)
  TORCH_BINDING_COMMON_EXTENSION(
      mat_transpose_f32x4_shared_bcf_merge_write_row2col2d)
  // CuTe implentations
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_cute_col2row_reg)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_cute_row2col_reg)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_cute_row_smem)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_cute_col_smem)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_cute_col_smem_swizzled)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_cute_row_smem_swizzled)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_cute_row_cvectorized)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_cute_row_rvectorized)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_cute_row_cvectorized_swizzled)
  TORCH_BINDING_COMMON_EXTENSION(mat_transpose_cute_row_rvectorized_swizzled)
  TORCH_BINDING_COMMON_EXTENSION(
      mat_transpose_cute_row_rvectorized_swizzled_optimized)
}
