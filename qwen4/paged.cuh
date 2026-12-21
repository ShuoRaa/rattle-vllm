// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>

// One physical page holds sixteen positions of both 256-wide KV heads.
// The host supplies physical row numbers in causal order after QSA selection.
constexpr unsigned PageTokens = 16, LayerCount = 10, KVStride = 1024;
constexpr unsigned MaxVisible = 2051, QuerySize = 4096;
struct RowOffsets {
  unsigned start[Batch];
};
__global__ void paged_attention(const float *arena, const float *input,
                                float *output, RowOffsets offsets) {
  input += offsets.start[blockIdx.y];
  int count = int(*input++);
  output += blockIdx.y * QuerySize;
  __shared__ float score[MaxVisible], reduction[256];
  const int head = blockIdx.x, channel = threadIdx.x;
  const int offset = (head / 8) * 256;
  const float *query = input + head * 256;
  const float *slots = input + QuerySize + KVStride;
  float maximum = -CUDART_INF_F;
  for (int t = channel; t < count; t += 256) {
    const float *key = arena + size_t(slots[t]) * KVStride + offset;
    float sum = 0;
    for (int j = 0; j < 256; ++j)
      sum = __fadd_rn(sum, __fmul_rn(query[j], key[j]));
    score[t] = sum / 16.f;
    maximum = fmaxf(maximum, score[t]);
  }
  reduction[channel] = maximum;
  __syncthreads();
  for (int s = 128; s; s /= 2) {
    if (channel < s)
      reduction[channel] = fmaxf(reduction[channel], reduction[channel + s]);
    __syncthreads();
  }
  for (int t = channel; t < count; t += 256)
    score[t] = float(exp(double(score[t] - reduction[0])));
  __syncthreads();
  float sum = 0, result = 0;
  for (int t = 0; t < count; t++) {
    float p = score[t];
    sum += p;
    float value = arena[size_t(slots[t]) * KVStride + 512 + offset + channel];
    result = __fadd_rn(result, __fmul_rn(p, value));
  }
  output[head * 256 + channel] = result / sum;
}
