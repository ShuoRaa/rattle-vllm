// SPDX-License-Identifier: Apache-2.0
#pragma once
// One resident state per (layer, socket lane). A chunk can contain several
// consecutive positions from one lane. Keep those updates ordered per column.
constexpr size_t Delta = 32 * 128 * 128, StateSize = Delta + 4 * 8192;
struct LinearRows {
  float *state[Batch];
  unsigned pos[Batch], width;
};

__device__ float round_bf(float x) {
  unsigned bits = __float_as_uint(x);
  return __uint_as_float((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000);
}
__device__ float logistic(float x) {
  return 1.f / (1.f + float(exp(double(-x))));
}
__device__ float dot_step(float acc, float x, float y) {
  return __fadd_rn(acc, __fmul_rn(x, y));
}

__global__ void causal_conv(LinearRows rows, float *t, const float *weight) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  for (unsigned r = 0; r < rows.width; r++) {
    unsigned pos = rows.pos[r];
    float *history = rows.state[r] + Delta + i;
    history[(pos % 4) * 8192] = round_bf(t[r * 8192 + i]);
    float y = 0;
    for (unsigned j = 0; j < 4 && j <= pos; j++)
      y = dot_step(y, history[((pos - j) % 4) * 8192], weight[4 * i + 3 - j]);
    t[r * 8192 + i] = y * logistic(y);
  }
}

__global__ void prepare_delta(float *t, float *a, float *b, const float *dt,
                              const float *logs) {
  int i = blockIdx.x * 32 + threadIdx.x;
  float *v = t + blockIdx.x * 8192 + threadIdx.x * 128;
  float sum = 0;
  for (int k = 0; k < 128; k++)
    sum = dot_step(sum, v[k], v[k]);
  float inv = 1.f / __fsqrt_rn(sum + 1.e-6f);
  for (int k = 0; k < 128; k++)
    v[k] *= inv;
  float rate = float(exp(double(logs[threadIdx.x])));
  float step = float(
      log(double(1.f + float(exp(double(round_bf(a[i]) + dt[threadIdx.x]))))));
  a[i] = float(exp(double(-rate * step)));
  b[i] = logistic(round_bf(b[i]));
}

__global__ void update_delta(LinearRows rows, const float *t, const float *a,
                             const float *b, float *out) {
  int h = blockIdx.x, j = threadIdx.x;
  for (unsigned r = 0; r < rows.width; r++) {
    // Adjacent threads handle adjacent value columns for coalesced access.
    float *m = rows.state[r] + h * 128 * 128 + j;
    const float *q = t + r * 8192 + (h / 2) * 128, *k = q + 2048;
    float prediction = 0, decay = a[r * 32 + h];
    if (rows.pos[r])
      for (int i = 0; i < 128; i++)
        prediction = dot_step(prediction, k[i], m[i * 128]);
    float delta =
        (t[r * 8192 + 4096 + h * 128 + j] - __fmul_rn(decay, prediction)) *
        b[r * 32 + h];
    float y = 0;
    for (int i = 0; i < 128; i++) {
      float old = rows.pos[r] ? m[i * 128] : 0.f;
      float next = dot_step(__fmul_rn(decay, old), k[i], delta);
      m[i * 128] = next;
      y = dot_step(y, q[i], next);
    }
    out[r * 4096 + h * 128 + j] = y / __fsqrt_rn(128.f);
  }
}

__global__ void gate_delta(float *out, const float *z, const float *norm) {
  int base = blockIdx.x * 4096 + threadIdx.x * 128;
  float sum = 0;
  for (int i = 0; i < 128; i++)
    sum = dot_step(sum, out[base + i], out[base + i]);
  float inv = 1.f / __fsqrt_rn(sum / 128.f + 1.e-6f);
  for (int i = 0; i < 128; i++) {
    int j = base + i;
    out[j] = round_bf((out[j] * (inv * norm[i])) * logistic(round_bf(z[j])));
  }
}
__global__ void round_output(float *out) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  out[j] = round_bf(out[j]);
}

// The projection uses rounded activations. Preserve unrounded residuals
// separately for the final weighted mean of the four streams.
__global__ void mix_input(const float *z, float *x) {
  unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
  x[j] = round_bf(z[j]);
}
__global__ void mix_low(float *low) {
  unsigned j = blockIdx.x * 256 + threadIdx.x;
  float v = round_bf(low[j]) * 0.25f;
  low[j] = round_bf(v * logistic(v));
}
__global__ void mix_output(const float *z, const float *up, float *out) {
  unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned base = (j / 2048) * 8192 + j % 2048;
  float acc = 0;
  for (int s = 0; s < 4; ++s) {
    unsigned k = base + s * 2048;
    acc = __fadd_rn(acc, __fmul_rn(z[k], logistic(round_bf(up[k]))) * 0.25f);
  }
  out[j] = acc;
}
__global__ void mix_inject(float *g) {
  g[threadIdx.x] = 2.f * logistic(round_bf(g[threadIdx.x]) * 0.25f);
}
