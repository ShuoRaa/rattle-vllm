// SPDX-License-Identifier: Apache-2.0
// CUDA matrix-vector products and row reads for a trusted local tensor index.
#include <arpa/inet.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include "paged.cuh"
#include <fcntl.h>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
using namespace std;
void require(bool ok) {
  if (!ok)
    throw runtime_error("invalid tensor or request");
}
void check(cudaError_t e) {
  if (e != cudaSuccess)
    throw runtime_error(cudaGetErrorString(e));
}
struct Tensor {
  const char *p;
  string type;
  size_t rows, cols;
};
struct Mapping {
  const char *p;
  size_t bytes;
};
__global__ void mv(const char *w, const float *scale, const float *x,
                   float *out, int cols) {
  int r = blockIdx.x, t = threadIdx.x;
  x += blockIdx.y * cols;
  out += blockIdx.y * gridDim.x;
  __shared__ float sums[256];
  float v = 0;
  for (int j = t; j < cols; j += 256) {
    int i = r * cols + j;
    float a = scale
                  ? float(reinterpret_cast<const __nv_fp8_e4m3 *>(w)[i]) *
                        scale[(r / 128) * (cols / 128) + j / 128]
                  : __uint_as_float(
                        unsigned(reinterpret_cast<const unsigned short *>(w)[i])
                        << 16);
    v += a * x[j];
  }
  sums[t] = v;
  __syncthreads();
  for (int step = 128; step; step /= 2) {
    if (t < step)
      sums[t] += sums[t + step];
    __syncthreads();
  }
  if (!t)
    out[r] = sums[0];
}
float bf(const char *p) {
  unsigned u = unsigned(*reinterpret_cast<const unsigned short *>(p)) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
constexpr unsigned Batch = 8;
int main(int argc, char **argv) {
  require(argc == 3);
  map<string, Mapping> files;
  map<string, Tensor> tensors;
  ifstream idx(argv[2]);
  string name, file, type;
  size_t off, r, c;
  while (idx >> name >> file >> off >> type >> r >> c) {
    require(file.find('/') == string::npos);
    if (!files.count(file)) {
      int f = open((string(argv[1]) + "/" + file).c_str(), O_RDONLY);
      struct stat st;
      require(f >= 0 && fstat(f, &st) == 0);
      auto p = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, f, 0);
      close(f);
      require(p != MAP_FAILED);
      files[file] = {static_cast<const char *>(p), size_t(st.st_size)};
    }
    auto m = files.at(file);
    size_t elem = type == "BF16"      ? 2
                  : type == "F8_E4M3" ? 1
                  : type == "F32"     ? 4
                                      : 8;
    require(off < m.bytes && c && r && r < 2000000 && c <= 8192 &&
            r * c * elem <= m.bytes - off);
    tensors[name] = {m.p + off, type, r, c};
  }
  require(idx.eof() && tensors.count("lm_head.weight"));
  // Reserve a bounded arena once. Prefer dense weights reused by every token.
  const char *limit = getenv("QWEN_CACHE_MIB");
  size_t capacity = limit ? stoul(limit) : 6144;
  require(capacity <= 24576);
  capacity <<= 20;
  const char *parallel = getenv("QWEN_TP");
  int available = 0;
  check(cudaGetDeviceCount(&available));
  int tp = parallel ? stoi(parallel) : 1;
  require((tp == 1 || tp == 2 || tp == 4) && tp <= available);
  // Each rank gets a separate bounded FP8 arena, including scale tiles.
  const char *expert_limit = getenv("QWEN_EXPERT_MIB");
  size_t expert_capacity = expert_limit ? stoul(expert_limit) : 0;
  require(expert_capacity <= 24576);
  expert_capacity <<= 20;
  // Page IDs are shared across layers; distribute whole layers across ranks.
  const char *kv_limit = getenv("QWEN_KV_MIB");
  size_t kv_mib = kv_limit ? stoul(kv_limit) : 1024;
  require(kv_mib >= 1 && kv_mib <= 24576);
  size_t layers = (LayerCount + tp - 1) / tp;
  size_t pages =
      (kv_mib << 20) / (layers * PageTokens * KVStride * sizeof(float));
  require(pages && pages * PageTokens < (1u<<24));
  struct Device {
    float *kv = nullptr;
    char *arena = nullptr, *staging;
    float *dx, *dy, *ds;
    char *experts = nullptr;
    size_t expert_used = 0, used = 0;
    map<string, char *> resident;
  };
  vector<Device> devices(tp);
  for (int i = 0; i < tp; i++) {
    check(cudaSetDevice(i));
    auto &d = devices[i];
    check(cudaMalloc(&d.kv, pages * layers * PageTokens * KVStride * sizeof(float)));
    if (expert_capacity)
      check(cudaMalloc(&d.experts, expert_capacity));
    if (capacity)
      check(cudaMalloc(&d.arena, capacity));
    check(cudaMalloc(&d.staging, 1024ull * 1024 * 1024));
    check(cudaMalloc(&d.dx, Batch * 8192 * 4));
    check(cudaMalloc(&d.dy, Batch * 248320 * 4));
    check(cudaMalloc(&d.ds, 1024 * 1024));
  }
  int fd = socket(AF_INET, SOCK_STREAM, 0), one = 1;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(18038);
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  require(!bind(fd, (sockaddr *)&addr, sizeof(addr)) && !listen(fd, 1));
  puts("ready");
  fflush(stdout);
  int client = accept(fd, nullptr, nullptr);
  require(client >= 0);
  for (;;) {
    unsigned h[4];
    auto n = recv(client, h, sizeof(h), MSG_WAITALL);
    if (!n)
      return 0;
    require(n == sizeof(h) && h[0] && h[0] < 256 && h[1] <= Batch * 8192 && h[2] &&
            h[2] <= Batch * 248320);
    string key(h[0], ' ');
    require(recv(client, key.data(), key.size(), MSG_WAITALL) == h[0]);
    if (key == "@kv.capacity") {
      require(!h[1] && h[2] == 1);
      float result = float(pages);
      require(send(client, &result, sizeof(result), MSG_NOSIGNAL) ==
              sizeof(result));
      continue;
    }
    if (key == "@kv.attention") {
      unsigned layer = h[3];
      require(layer < LayerCount && h[2] == QuerySize &&
              h[1] > QuerySize + KVStride + 1 &&
              h[1] <= QuerySize + KVStride + MaxVisible + 1);
      const unsigned count = h[1] - QuerySize - KVStride - 1;
      vector<float> input(h[1]), output(QuerySize);
      require(recv(client, input.data(), h[1] * 4, MSG_WAITALL) ==
              ssize_t(h[1] * 4));
      for (unsigned i = QuerySize + KVStride; i < h[1]; i++)
        require(input[i] >= 0 && input[i] < pages * PageTokens &&
                truncf(input[i]) == input[i]);
      int rank = layer % tp;
      check(cudaSetDevice(rank));
      auto &d = devices[rank];
      auto *arena = d.kv + size_t(layer / tp) * pages * PageTokens * KVStride;
      const size_t dest = size_t(input.back()) * KVStride;
      check(cudaMemcpy(d.dx, input.data(), h[1] * 4, cudaMemcpyHostToDevice));
      check(cudaMemcpyAsync(arena + dest, d.dx + QuerySize, KVStride * 4,
                            cudaMemcpyDeviceToDevice));
      paged_attention<<<16, 256>>>(arena, d.dx, d.dy, count);
      check(cudaMemcpy(output.data(), d.dy, QuerySize * 4,
                       cudaMemcpyDeviceToHost));
      size_t left = QuerySize * 4;
      const char *data = reinterpret_cast<const char *>(output.data());
      while (left) {
        auto sent = send(client, data, left, MSG_NOSIGNAL);
        require(sent > 0);
        data += sent;
        left -= sent;
      }
      continue;
    }
    auto a = tensors.at(key);
    vector<float> x(h[1]), y(h[2]);
    if (!x.empty()) {
      unsigned width = h[3] ? h[3] : 1;
      require(width <= Batch && a.rows * width == y.size() && a.cols * width == x.size());
      require(recv(client, x.data(), x.size() * 4, MSG_WAITALL) ==
              ssize_t(x.size() * 4));
      bool fp = a.type == "F8_E4M3";
      size_t bytes = a.rows * a.cols * (fp ? 1 : 2);
      require((fp || a.type == "BF16") && bytes <= 1024ull * 1024 * 1024);
      // Finish on 128-row boundaries so FP8 scale tiles stay intact.
      int parts = a.rows >= 512 && a.rows % (128 * tp) == 0 ? tp : 1;
      size_t rows = a.rows / parts, chunk = bytes / parts;
      for (int rank = 0; rank < parts; rank++) {
        if (tp > 1)
          check(cudaSetDevice(rank));
        auto &d = devices[rank];
        char *matrix = d.staging;
        float *scale = nullptr;
        auto cached = d.resident.find(key);
        if (cached != d.resident.end()) {
          matrix = cached->second;
          if (fp) scale = reinterpret_cast<float *>(matrix + chunk);
        } else {
          if (fp) {
            auto s = tensors.at(key + "_scale_inv");
            require(s.type == "F32" && s.rows * 128 == a.rows &&
                    s.cols * 128 == a.cols && s.rows * s.cols <= 262144);
            size_t scales = s.rows * s.cols * 4 / parts;
            scale = d.ds;
            if (chunk + scales <= expert_capacity - d.expert_used) {
              matrix = d.experts + d.expert_used;
              scale = reinterpret_cast<float *>(matrix + chunk);
              d.expert_used += chunk + scales;
              d.resident.emplace(key, matrix);
            }
            check(cudaMemcpy(scale, s.p + rank * scales, scales, cudaMemcpyHostToDevice));
          } else if (chunk <= capacity - d.used) {
            matrix = d.arena + d.used;
            d.resident.emplace(key, matrix);
            d.used += chunk;
          }
          check(cudaMemcpy(matrix, a.p + rank * chunk, chunk,
                           cudaMemcpyHostToDevice));
        }
        check(cudaMemcpy(d.dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        mv<<<dim3(rows, width), 256>>>(matrix, scale, d.dx, d.dy, a.cols);
        check(cudaGetLastError());
      }
      for (int rank = 0; rank < parts; rank++) {
        if (tp > 1)
          check(cudaSetDevice(rank));
        check(cudaMemcpy2D(y.data() + rank * rows, a.rows * sizeof(float),
                           devices[rank].dy, rows * sizeof(float), rows * sizeof(float),
                           width, cudaMemcpyDeviceToHost));
      }
    } else {
      size_t start = size_t(h[3]) * a.cols;
      require(start + y.size() <= a.rows * a.cols);
      if (a.type == "BF16") {
        for (size_t i = 0; i < y.size(); ++i)
          y[i] = bf(a.p + 2 * (start + i));
      } else {
        require(a.type == "F8_E4M3" && a.cols == 128 && y.size() == 128);
        auto s = tensors.at(
            "layers.1.ple.ple_embedding.ngram_embedding.weight_scale");
        for (size_t i = 0; i < 128; ++i)
          y[i] =
              float(reinterpret_cast<const __nv_fp8_e4m3 *>(a.p)[start + i]) *
              bf(s.p);
      }
    }
    size_t left = y.size() * 4;
    auto p = reinterpret_cast<char *>(y.data());
    while (left) {
      auto sent = send(client, p, left, MSG_NOSIGNAL);
      require(sent > 0);
      p += sent;
      left -= sent;
    }
  }
}
