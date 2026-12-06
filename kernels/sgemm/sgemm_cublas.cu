#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <mma.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

#include <torch/extension.h>
#include <torch/types.h>

#include "cublas_v2.h"

#define CHECK_CUBLAS(call)                                                     \
  do {                                                                         \
    cublasStatus_t status = (call);                                            \
    if (status != CUBLAS_STATUS_SUCCESS) {                                     \
      throw std::runtime_error("cuBLAS call failed");                         \
    }                                                                          \
  } while (0)

// NOTE: CUBLAS可以选择使用cuda core还是tensor core
// cublas (cuda core)
void cublas_sgemm(float *A, float *B, float *C, size_t M, size_t N, size_t K) {
  cublasHandle_t handle = nullptr;
  CHECK_CUBLAS(cublasCreate(&handle));
  CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH)); // 使用cuda core

  static float alpha = 1.0;
  static float beta = 0.0;

  // cuBLAS 默认按“列主序”解释矩阵；而 A(M×K), B(K×N), C(M×N) 在 PyTorch 里是连续的“行主序”内存
  // 所以要算 C = A·B（行主序），等价于算 Cᵀ = Bᵀ · Aᵀ（列主序）
  // cublasGemmEx计算C = α · op(A) · op(B) + β · C
  // NOTE: row major和col major是矩阵的存储格式，可以变化。row major矩阵转置后依然是row major（都是相对于自己来说的，转置前后是两个不同的矩阵）。但是想更改一个矩阵的存储格式，必须转置（都是相对于转置前的矩阵来说的，转置前后是相同的矩阵）
  // NOTE: 矩阵转置有两个用途：1.真正进行矩阵转置，此时逻辑数据发生改变；2.改变矩阵的存储格式，此时逻辑数据不发生改变。
  // NOTE: 可以参考goodnotes中的LeetCUDA笔记
  // NOTE: 现在，将B看作是某个矩阵的col major存储格式，那么这个矩阵就是Bᵀ 
  CHECK_CUBLAS(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                            B, CUDA_R_32F, N, A, CUDA_R_32F, K, &beta, C,
                            CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
  CHECK_CUBLAS(cublasDestroy(handle));
}

// cublas (tensor core)
void cublas_sgemm_tf32(float *A, float *B, float *C, size_t M, size_t N,
                       size_t K) {
  cublasHandle_t handle = nullptr;
  CHECK_CUBLAS(cublasCreate(&handle));
  CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH)); // 允许使用 TF32 Tensor Core

  static float alpha = 1.0;
  static float beta = 0.0;

  CHECK_CUBLAS(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                            B, CUDA_R_32F, N, A, CUDA_R_32F, K, &beta, C,
                            CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CHECK_CUBLAS(cublasDestroy(handle));
}

#define STRINGFY(str) #str
#define TORCH_BINDING_COMMON_EXTENSION(func)                                   \
  m.def(STRINGFY(func), &func, STRINGFY(func));

#define CHECK_TORCH_TENSOR_DTYPE(T, th_type)                                   \
  if (((T).options().dtype() != (th_type))) {                                  \
    std::cout << "Tensor Info:" << (T).options() << std::endl;                 \
    throw std::runtime_error("values must be " #th_type);                      \
  }

#define CHECK_TORCH_TENSOR_SHAPE(T, S0, S1)                                    \
  if (((T).size(0) != (S0)) || ((T).size(1) != (S1))) {                        \
    throw std::runtime_error("Tensor size mismatch!");                         \
  }

void sgemm_cublas(torch::Tensor a, torch::Tensor b, torch::Tensor c) {
  CHECK_TORCH_TENSOR_DTYPE(a, torch::kFloat32)
  CHECK_TORCH_TENSOR_DTYPE(b, torch::kFloat32)
  CHECK_TORCH_TENSOR_DTYPE(c, torch::kFloat32)
  const int M = a.size(0);
  const int K = a.size(1);
  const int N = b.size(1);
  CHECK_TORCH_TENSOR_SHAPE(a, M, K)
  CHECK_TORCH_TENSOR_SHAPE(b, K, N)
  CHECK_TORCH_TENSOR_SHAPE(c, M, N)

  cublas_sgemm(reinterpret_cast<float *>(a.data_ptr()),
               reinterpret_cast<float *>(b.data_ptr()),
               reinterpret_cast<float *>(c.data_ptr()), M, N, K);
}

// cublas tensor op
void sgemm_cublas_tf32(torch::Tensor a, torch::Tensor b, torch::Tensor c) {
  CHECK_TORCH_TENSOR_DTYPE(a, torch::kFloat32)
  CHECK_TORCH_TENSOR_DTYPE(b, torch::kFloat32)
  CHECK_TORCH_TENSOR_DTYPE(c, torch::kFloat32)
  const int M = a.size(0);
  const int K = a.size(1);
  const int N = b.size(1);
  CHECK_TORCH_TENSOR_SHAPE(a, M, K)
  CHECK_TORCH_TENSOR_SHAPE(b, K, N)
  CHECK_TORCH_TENSOR_SHAPE(c, M, N)

  cublas_sgemm_tf32(reinterpret_cast<float *>(a.data_ptr()),
                    reinterpret_cast<float *>(b.data_ptr()),
                    reinterpret_cast<float *>(c.data_ptr()), M, N, K);
}
