#include <stdio.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

// Warp Reduce Sum
template <const int kWarpSize = WARP_SIZE>
__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
#pragma unroll
  for (int mask = kWarpSize >> 1; mask >= 1; mask >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, mask);
  }
  return val;
}

// 测试不同的广播源
template <int BROADCAST_SRC>
__global__ void test_broadcast(float* output) {
  constexpr int NUM_WARPS = 8;
  int lane = threadIdx.x % WARP_SIZE;

  // 模拟前8个线程有不同的值,后24个线程是0
  float value = (lane < NUM_WARPS) ? (float)(lane + 1) : 0.0f;

  // 执行规约
  value = warp_reduce_sum_f32<NUM_WARPS>(value);

  // 使用指定的源线程广播
  value = __shfl_sync(0xffffffff, value, BROADCAST_SRC, 32);

  // 输出结果
  output[threadIdx.x] = value;

  if (threadIdx.x < 8 || threadIdx.x >= 28) {
    printf("BroadcastSrc=%d, Thread %2d: value=%.0f\n",
           BROADCAST_SRC, threadIdx.x, value);
  }
}

int main() {
  float *d_output, h_output[32];
  cudaMalloc(&d_output, 32 * sizeof(float));

  printf("=============================================\n");
  printf("测试: 验证线程0-7是否都有相同的规约结果\n");
  printf("初始: 线程0-7 有值 [1,2,3,4,5,6,7,8], 线程8-31 是 0\n");
  printf("规约: warp_reduce_sum<8> 应该让线程0-7都得到 36\n");
  printf("=============================================\n\n");

  // 测试从线程0广播
  printf("--- 从线程0广播 ---\n");
  test_broadcast<0><<<1, 32>>>(d_output);
  cudaDeviceSynchronize();
  cudaMemcpy(h_output, d_output, 32 * sizeof(float), cudaMemcpyDeviceToHost);
  printf("所有线程的值: ");
  for (int i = 0; i < 32; i++) printf("%.0f ", h_output[i]);
  printf("\n\n");

  // 测试从线程3广播
  printf("--- 从线程3广播 ---\n");
  test_broadcast<3><<<1, 32>>>(d_output);
  cudaDeviceSynchronize();
  cudaMemcpy(h_output, d_output, 32 * sizeof(float), cudaMemcpyDeviceToHost);
  printf("所有线程的值: ");
  for (int i = 0; i < 32; i++) printf("%.0f ", h_output[i]);
  printf("\n\n");

  // 测试从线程7广播
  printf("--- 从线程7广播 ---\n");
  test_broadcast<7><<<1, 32>>>(d_output);
  cudaDeviceSynchronize();
  cudaMemcpy(h_output, d_output, 32 * sizeof(float), cudaMemcpyDeviceToHost);
  printf("所有线程的值: ");
  for (int i = 0; i < 32; i++) printf("%.0f ", h_output[i]);
  printf("\n\n");

  // 测试从线程8广播（应该会得到0）
  printf("--- 从线程8广播（错误示范）---\n");
  test_broadcast<8><<<1, 32>>>(d_output);
  cudaDeviceSynchronize();
  cudaMemcpy(h_output, d_output, 32 * sizeof(float), cudaMemcpyDeviceToHost);
  printf("所有线程的值: ");
  for (int i = 0; i < 32; i++) printf("%.0f ", h_output[i]);
  printf("\n\n");

  printf("结论:\n");
  printf("- 从线程0-7广播: 所有线程都得到36 ✓\n");
  printf("- 从线程8广播: 所有线程都得到0 ✗ (因为线程8没有正确的规约结果)\n");

  cudaFree(d_output);
  return 0;
}
