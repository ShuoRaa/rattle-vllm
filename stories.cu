// SPDX-License-Identifier: Apache-2.0
// Single-client, batched CUDA reference backend for Stories260K.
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
constexpr int Slots = 32, Stride = N * C * KV;
struct Row {
  unsigned slot, source, pos, token;
};
struct Batch {
  Row rows[Slots];
};
// One block owns a sequence, so barriers cover all layer dependencies.
__global__ void forward(const float *w, float *keys, float *values, Batch batch,
                        int *out) {
  Row row = batch.rows[blockIdx.x];
  int token = row.token, pos = row.pos;
  keys += row.slot * Stride;
  values += row.slot * Stride;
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
    out[blockIdx.x] = best;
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
  check(cudaMalloc(&k, Slots * Stride * 4));
  check(cudaMalloc(&v, Slots * Stride * 4));
  check(cudaMalloc(&out, Slots * 4));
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
  unsigned lengths[Slots]{};
  for (;;) {
    unsigned count;
    auto n = recv(client, &count, sizeof(count), MSG_WAITALL);
    if (n == 0)
      return 0;
    if (n != sizeof(count) || count == 0 || count > Slots)
      return 1;
    Batch batch{};
    auto bytes = count * sizeof(Row);
    if (recv(client, &batch, bytes, MSG_WAITALL) != ssize_t(bytes))
      return 1;
    bool seen[Slots]{}, copied[Slots]{};
    for (unsigned i = 0; i < count; ++i) {
      auto r = batch.rows[i];
      if (r.slot >= Slots || seen[r.slot] || r.source >= Slots ||
          r.token >= V || r.pos >= C || r.pos > lengths[r.source])
        return 1;
      seen[r.slot] = true;
      copied[r.slot] = r.slot != r.source;
    }
    // Fork from the previous iteration before any source row advances.
    for (unsigned i = 0; i < count; ++i) {
      auto r = batch.rows[i];
      if (r.source != r.slot) {
        if (copied[r.source])
          return 1;
        for (float *base : {k, v})
          check(cudaMemcpy2D(base + r.slot * Stride, C * KV * sizeof(float),
                             base + r.source * Stride, C * KV * sizeof(float),
                             r.pos * KV * sizeof(float), N,
                             cudaMemcpyDeviceToDevice));
      }
      lengths[r.slot] = r.pos + 1;
    }
    forward<<<count, 256>>>(w, k, v, batch, out);
    int predictions[Slots];
    check(cudaMemcpy(predictions, out, count * 4, cudaMemcpyDeviceToHost));
    if (send(client, predictions, count * 4, MSG_NOSIGNAL) !=
        ssize_t(count * 4))
      return 1;
  }
}
