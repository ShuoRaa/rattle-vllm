// SPDX-License-Identifier: Apache-2.0
// Single-client, single-sequence CUDA reference backend for Stories260K.
#include <arpa/inet.h>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <unistd.h>
#include <vector>

void check(cudaError_t e) {
  if (e != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(e));
    exit(1);
  }
}
constexpr int D = 64, H = 172, N = 5, KV = 32, V = 512, C = 512;
constexpr int A = V * D, Q = A + N * D, K = Q + N * D * D, B = K + N * KV * D,
              O = B + N * KV * D, F = O + N * D * D, U = F + N * D,
              W = U + N * D * H, G = W + N * H * D, Z = G + N * H * D;
__device__ float dot(const float *a, const float *b, int n = D) {
  float s = 0;
  for (int i = 0; i < n; i++)
    s += a[i] * b[i];
  return s;
}
__device__ void norm(float *y, const float *x, const float *w) {
  int i = threadIdx.x;
  if (i < D)
    y[i] = x[i] * (1.f / sqrtf(dot(x, x) / D + 1e-5f)) * w[i];
  __syncthreads();
}
__device__ void rotate(float *x, int i, int pos) {
  double angle = pos / pow(10000., (i % 8) / 8.);
  float c = cos(angle), s = sin(angle), a = x[i], b = x[i + 1];
  x[i] = c * a - s * b;
  x[i + 1] = s * a + c * b;
}
// One block owns a sequence, so barriers cover all layer dependencies.
__global__ void forward(const float *w, float *keys, float *values, int token,
                        int pos, int *out) {
  __shared__ float x[D], y[D], q[D], att[D], u[H], logits[V], scores[8][C];
  int i = threadIdx.x;
  if (i < D)
    x[i] = w[token * D + i];
  __syncthreads();
  for (int l = 0; l < N; l++) {
    norm(y, x, w + A + l * D);
    float *k = keys + l * C * KV, *v = values + l * C * KV;
    if (i < D)
      q[i] = dot(y, w + Q + (l * D + i) * D);
    if (i < KV) {
      k[pos * KV + i] = dot(y, w + K + (l * KV + i) * D);
      v[pos * KV + i] = dot(y, w + B + (l * KV + i) * D);
    }
    __syncthreads();
    if (i < D / 2)
      rotate(q, 2 * i, pos);
    if (i < KV / 2)
      rotate(k + pos * KV, 2 * i, pos);
    __syncthreads();
    for (int t = i; t <= pos; t += blockDim.x)
      for (int h = 0; h < 8; h++)
        scores[h][t] = dot(q + h * 8, k + t * KV + h / 2 * 8, 8) / sqrtf(8.f);
    __syncthreads();
    if (i < D) {
      int h = i / 8;
      float m = scores[h][0], sum = 0, r = 0;
      for (int t = 1; t <= pos; t++)
        m = fmaxf(m, scores[h][t]);
      for (int t = 0; t <= pos; t++) {
        float p = exp(double(scores[h][t] - m));
        sum += p;
        r += p * v[t * KV + h / 2 * 8 + i % 8];
      }
      att[i] = r / sum;
    }
    __syncthreads();
    if (i < D)
      x[i] += dot(att, w + O + (l * D + i) * D);
    __syncthreads();
    norm(y, x, w + F + l * D);
    if (i < H) {
      float a = dot(y, w + U + (l * H + i) * D);
      u[i] = (a / (1.f + float(exp(-double(a))))) *
             dot(y, w + G + (l * H + i) * D);
    }
    __syncthreads();
    if (i < D)
      x[i] += dot(u, w + W + (l * D + i) * H, H);
    __syncthreads();
  }
  norm(y, x, w + Z);
  for (int j = i; j < V; j += blockDim.x)
    logits[j] = dot(y, w + j * D);
  __syncthreads();
  if (i == 0) {
    int best = 0;
    for (int j = 1; j < V; j++)
      if (logits[j] > logits[best])
        best = j;
    *out = best;
  }
}

int main() {
  FILE *f = fopen("stories260K.bin", "rb");
  std::vector<float> host(Z + D);
  if (!f || fseek(f, 28, SEEK_SET) ||
      fread(host.data(), 4, host.size(), f) != host.size())
    return 1;
  fclose(f);
  float *w, *k, *v;
  int *out;
  check(cudaMalloc(&w, host.size() * 4));
  check(cudaMalloc(&k, N * C * KV * 4));
  check(cudaMalloc(&v, N * C * KV * 4));
  check(cudaMalloc(&out, 4));
  check(cudaMemcpy(w, host.data(), host.size() * 4, cudaMemcpyHostToDevice));
  int fd = socket(AF_INET, SOCK_STREAM, 0), one = 1;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(18036);
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  if (bind(fd, (sockaddr *)&addr, sizeof(addr)) || listen(fd, 1)) {
    perror("listen");
    return 1;
  }
  puts("ready");
  fflush(stdout);
  int client = accept(fd, nullptr, nullptr);
  if (client < 0)
    return 1;
  // Little-endian (position, token) pairs. Only initialized prefixes can be
  // read.
  unsigned req[2], length = 0;
  for (;;) {
    auto n = recv(client, req, sizeof(req), MSG_WAITALL);
    if (n == 0)
      return 0;
    if (n != sizeof(req) || req[0] > length || req[0] >= C || req[1] >= V)
      return 1;
    forward<<<1, 256>>>(w, k, v, req[1], req[0], out);
    int prediction;
    check(cudaMemcpy(&prediction, out, 4, cudaMemcpyDeviceToHost));
    length = req[0] + 1;
    if (send(client, &prediction, 4, MSG_NOSIGNAL) != 4)
      return 1;
  }
}
