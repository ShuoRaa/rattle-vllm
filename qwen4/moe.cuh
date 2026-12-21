// SPDX-License-Identifier: Apache-2.0
#pragma once
// One work item per selected expert and token. All three matrices stay on
// the same rank. Each FP8 matrix is followed by its 128x128 tile scales.
constexpr unsigned TopK = 8, Routes = Batch * TopK;
constexpr size_t MatrixBytes = 512 * 2048, Packed = MatrixBytes + 64 * 4;
struct RouteBatch {
  const char *base[Routes];
  unsigned row[Routes];
};

template <int Columns>
__device__ float expert_dot(const char *matrix, const float *x) {
  const auto *w = reinterpret_cast<const __nv_fp8_e4m3 *>(matrix);
  const auto *scale = reinterpret_cast<const float *>(matrix + MatrixBytes);
  const unsigned r = blockIdx.x, t = threadIdx.x;
  float v = 0;
  for (unsigned i = t; i < Columns; i += 256) {
    float a = float(w[r * Columns + i]) *
              scale[(r / 128) * (Columns / 128) + i / 128];
    v += a * x[i];
  }
  __shared__ float sums[256];
  sums[t] = v;
  __syncthreads();
  for (int step = 128; step; step /= 2) {
    if (t < step)
      sums[t] += sums[t + step];
    __syncthreads();
  }
  return sums[0];
}

__global__ void expert_gate(RouteBatch batch, const float *x, float *hidden) {
  unsigned i = blockIdx.y;
  const float *row = x + batch.row[i] * 2048;
  float gate = expert_dot<2048>(batch.base[i], row);
  __syncthreads();
  float up = expert_dot<2048>(batch.base[i] + Packed, row);
  if (!threadIdx.x)
    hidden[i * 512 + blockIdx.x] = round_bf(gate * logistic(gate) * up);
}

__global__ void expert_down(RouteBatch batch, const float *hidden, float *out) {
  unsigned i = blockIdx.y;
  float value = expert_dot<512>(batch.base[i] + 2 * Packed, hidden + i * 512);
  if (!threadIdx.x)
    out[i * 2048 + blockIdx.x] = round_bf(value);
}

__global__ void shared_output(float *out, const float *gates) {
  unsigned j = blockIdx.x * 256 + threadIdx.x;
  out[j] = round_bf(out[j]) * logistic(round_bf(gates[j / 2048]));
}
