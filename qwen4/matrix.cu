// SPDX-License-Identifier: Apache-2.0
// CUDA matrix-vector products and row reads for a trusted local tensor index.
#include <arpa/inet.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
constexpr unsigned Batch = 32;
#include "paged.cuh"
#include "linear.cuh"
#include "moe.cuh"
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
                   float *out, int cols, bool combine) {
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
  if (!t) {
    // The up projection consumes the gate left in this rank’s output buffer.
    if (combine) {
      float gate = out[r];
      float sigmoid = 1.f / (1.f + float(exp(double(-gate))));
      out[r] = gate * sigmoid * sums[0];
    } else
      out[r] = sums[0];
  }
}
float bf(const char *p) {
  unsigned u = unsigned(*reinterpret_cast<const unsigned short *>(p)) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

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
  size_t slots=0;
  struct Device {
    float *linear = nullptr;
    map<unsigned, float *> params;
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
    check(cudaMalloc(&d.kv,
                     pages * layers * PageTokens * KVStride * sizeof(float)));
    if (expert_capacity)
      check(cudaMalloc(&d.experts, expert_capacity));
    if (capacity)
      check(cudaMalloc(&d.arena, capacity));
    check(cudaMalloc(&d.staging, 1024ull * 1024 * 1024));
    check(cudaMalloc(&d.dx, Batch * 8192 * 4));
    check(cudaMalloc(&d.dy, Batch * 248320 * 4));
    check(cudaMalloc(&d.ds, 1024 * 1024));
  }
  // Reuse the bounded dense arena. A streamed matrix is consumed on
  // the default stream before the next copy reuses staging.
  auto dense = [&](Device &d, unsigned width, string id, int cols, int n,
                   float *src, float *dst, bool combine = false) {
    auto w = tensors.at(id);
    require(w.type == "BF16" && w.rows == size_t(n) && w.cols == size_t(cols));
    // Whole matrices and TP shards have different layouts.
    id = "@whole:" + id;
    char *ptr = d.staging;
    auto it = d.resident.find(id);
    if (it != d.resident.end())
      ptr = it->second;
    else {
      size_t bytes = w.rows * w.cols * 2;
      if (bytes <= capacity - d.used) {
        ptr = d.arena + d.used;
        d.used += bytes;
        d.resident.emplace(id, ptr);
      }
      check(cudaMemcpy(ptr, w.p, bytes, cudaMemcpyHostToDevice));
    }
    mv<<<dim3(n, width), 256>>>(ptr, nullptr, src, dst, cols, combine);
    check(cudaGetLastError());
  };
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
    require(n == sizeof(h) && h[0] && h[0] < 256 && h[1] <= Batch * 8192 &&
            h[2] && h[2] <= Batch * 248320);
    string key(h[0], ' ');
    require(recv(client, key.data(), key.size(), MSG_WAITALL) == h[0]);
    if (key == "@ple.rows") {
      const unsigned width = h[3];
      require(width && width <= Batch && h[1] == width * 32 &&
              h[2] == width * (8192 + 2048));
      vector<float> indices(h[1]), embedding(width * 2048), output(h[2]);
      require(recv(client, indices.data(), h[1] * 4, MSG_WAITALL) ==
              ssize_t(h[1] * 4));
      const string prefix = "layers.1.ple.ple_embedding.ngram_embedding.";
      const auto scale = tensors.at(prefix + "weight_scale");
      require(scale.type == "BF16" && scale.rows * scale.cols == 1);
      float factor = bf(scale.p);
      for (unsigned j = 0; j < width * 16; ++j) {
        float shard = indices[j * 2], row = indices[j * 2 + 1];
        require(shard >= 0 && shard < 128 && truncf(shard) == shard);
        const auto w = tensors.at(prefix + "shard_" +
                                  to_string(unsigned(shard)) + ".weight");
        require(w.type == "F8_E4M3" && w.cols == 128 && row >= 0 &&
                row < w.rows && truncf(row) == row);
        auto src =
            reinterpret_cast<const __nv_fp8_e4m3 *>(w.p) + size_t(row) * 128;
        for (unsigned k = 0; k < 128; ++k)
          embedding[j * 128 + k] = float(src[k]) * factor;
      }
      check(cudaSetDevice(0));
      auto &d = devices[0];
      check(cudaMemcpy(d.dx, embedding.data(), width * 2048 * 4,
                       cudaMemcpyHostToDevice));
      dense(d, width, "layers.1.ple.key_proj.weight", 2048, 8192, d.dx, d.dy);
      dense(d, width, "layers.1.ple.value_proj.weight", 2048, 2048, d.dx,
            d.dy + width * 8192);
      check(cudaMemcpy(output.data(), d.dy, h[2] * 4, cudaMemcpyDeviceToHost));
      size_t left = h[2] * 4;
      const char *data = reinterpret_cast<const char *>(output.data());
      while (left) {
        auto sent = send(client, data, left, MSG_NOSIGNAL);
        require(sent > 0);
        data += sent;
        left -= sent;
      }
      continue;
    }
    if (key.rfind("@mix:", 0) == 0) {
      string name = key.substr(5);
      bool last = name == "hyper_connection_mixer";
      unsigned width = h[3];
      require(width && width <= Batch && h[1] == width * 8192 &&
              h[2] == width * (last ? 2048 : 2052));
      vector<float> input(h[1]), output(h[2]);
      require(recv(client, input.data(), h[1] * 4, MSG_WAITALL) ==
              ssize_t(h[1] * 4));
      int rank = last ? 0 : int(stoul(name.substr(7)) % tp);
      check(cudaSetDevice(rank));
      auto &d = devices[rank];
      float *z = d.dy, *low = z + h[1], *up = low + width * 256,
            *out = up + h[1], *g = out + width * 2048;
      check(cudaMemcpy(z, input.data(), h[1] * 4, cudaMemcpyHostToDevice));
      mix_input<<<width * 32, 256>>>(z, d.dx);
      dense(d, width, name + ".input_mix_weight_down.weight", 8192, 256, d.dx,
            low);
      mix_low<<<width, 256>>>(low);
      dense(d, width, name + ".input_mix_weight_up.weight", 256, 8192, low, up);
      mix_output<<<width * 8, 256>>>(z, up, out);
      if (!last) {
        dense(d, width, name + ".block_inject_weight.weight", 8192, 4, d.dx, g);
        mix_inject<<<1, width * 4>>>(g);
      }
      check(cudaMemcpy(output.data(), out, h[2] * 4, cudaMemcpyDeviceToHost));
      size_t left = h[2] * 4;
      const char *data = reinterpret_cast<const char *>(output.data());
      while (left) {
        auto sent = send(client, data, left, MSG_NOSIGNAL);
        require(sent > 0);
        data += sent;
        left -= sent;
      }
      continue;
    }
    if (key.rfind("@experts:", 0) == 0) {
      const unsigned width = h[3], size = width * 2048;
      require(width && width <= Batch &&
              h[1] == size + width * (2 * TopK + 1) && h[2] == size);
      vector<float> input(h[1]), result(width * TopK * 2048);
      require(recv(client, input.data(), h[1] * 4, MSG_WAITALL) ==
              ssize_t(h[1] * 4));
      vector<float> shared(size);
      float *y = shared.data(), *routes = input.data() + size,
            *sums = routes + width * TopK * 2;
      unsigned offset[Routes], counts[4] = {}, start[4] = {};
      string prefix = key.substr(9) + ".experts.";
      // Whole shared expert on one rank. Its input is also used by routed
      // experts on that rank, so the activation transfer is shared.
      int owner = stoul(key.substr(16)) % tp;
      check(cudaSetDevice(owner));
      auto &dev = devices[owner];
      string baseName = key.substr(9) + ".shared_expert";
      float *hidden = dev.dy, *rounded = hidden + width * 512,
            *gate = rounded + size, *out = gate + width;
      check(cudaMemcpy(dev.dx, input.data(), size * 4, cudaMemcpyHostToDevice));
      dense(dev, width, baseName + ".gate_proj.weight", 2048, 512, dev.dx,
            hidden);
      dense(dev, width, baseName + ".up_proj.weight", 2048, 512, dev.dx, hidden,
            true);
      round_output<<<width * 2, 256>>>(hidden);
      dense(dev, width, baseName + ".down_proj.weight", 512, 2048, hidden, out);
      mix_input<<<width * 8, 256>>>(dev.dx, rounded);
      dense(dev, width, baseName + "_gate.weight", 2048, 1, rounded, gate);
      shared_output<<<width * 8, 256>>>(out, gate);
      check(cudaMemcpy(y, out, size * 4, cudaMemcpyDeviceToHost));
      unsigned total = 0;
      for (int rank = 0; rank < tp; rank++) {
        check(cudaSetDevice(rank));
        auto &d = devices[rank];
        RouteBatch batch{};
        start[rank] = total;
        size_t staged = 0;
        for (unsigned j = 0; j < width * TopK; j++) {
          float id = routes[j * 2];
          require(id >= 0 && id < 256 && truncf(id) == id);
          if (int(id) % tp != rank)
            continue;
          string name = prefix + to_string(unsigned(id));
          auto found = d.resident.find(name);
          char *base;
          if (found != d.resident.end())
            base = found->second;
          else {
            if (3 * Packed <= expert_capacity - d.expert_used) {
              base = d.experts + d.expert_used;
              d.expert_used += 3 * Packed;
              d.resident.emplace(name, base);
            } else {
              require(staged + 3 * Packed <= 1024ull * 1024 * 1024);
              base = d.staging + staged;
              staged += 3 * Packed;
            }
            const char *parts[] = {".gate_proj.weight", ".up_proj.weight",
                                   ".down_proj.weight"};
            for (int k = 0; k < 3; k++) {
              string part = name + parts[k];
              auto w = tensors.at(part),
                   scale = tensors.at(part + "_scale_inv");
              require(w.type == "F8_E4M3" && w.rows == (k == 2 ? 2048 : 512) &&
                      w.rows * w.cols == MatrixBytes && scale.type == "F32" &&
                      scale.rows * 128 == w.rows && scale.cols * 128 == w.cols);
              check(cudaMemcpy(base + k * Packed, w.p, MatrixBytes,
                               cudaMemcpyHostToDevice));
              check(cudaMemcpy(base + k * Packed + MatrixBytes, scale.p, 64 * 4,
                               cudaMemcpyHostToDevice));
            }
          }
          unsigned local = counts[rank]++;
          batch.base[local] = base;
          batch.row[local] = j / TopK;
          offset[j] = total++ * 2048;
        }
        if (!counts[rank])
          continue;
        if (rank != owner)
          check(
              cudaMemcpy(d.dx, input.data(), size * 4, cudaMemcpyHostToDevice));
        expert_gate<<<dim3(512, counts[rank]), 256>>>(batch, d.dx, d.ds);
        expert_down<<<dim3(2048, counts[rank]), 256>>>(batch, d.ds, d.dy);
        check(cudaGetLastError());
      }
      for (int rank = 0; rank < tp; rank++) {
        if (!counts[rank])
          continue;
        check(cudaSetDevice(rank));
        check(cudaMemcpy(result.data() + start[rank] * 2048, devices[rank].dy,
                         counts[rank] * 2048 * 4, cudaMemcpyDeviceToHost));
      }
      for (unsigned j = 0; j < width * TopK; j++) {
        unsigned row = j / TopK;
        for (unsigned k = 0; k < 2048; k++)
          y[row * 2048 + k] +=
              result[offset[j] + k] * routes[j * 2 + 1] / sums[row];
      }
      size_t remaining = size * 4;
      const char *data = reinterpret_cast<const char *>(y);
      while (remaining) {
        auto sent = send(client, data, remaining, MSG_NOSIGNAL);
        require(sent > 0);
        data += sent;
        remaining -= sent;
      }
      continue;
    }
    if (key == "@linear.init") {
      require(!slots && !h[1] && h[2] == 1 && h[3]);
      slots = h[3];
      for (int rank = 0; rank < tp; rank++) {
        check(cudaSetDevice(rank));
        size_t count = (30 + tp - 1 - rank) / tp;
        check(cudaMalloc(&devices[rank].linear,
                         count * slots * StateSize * sizeof(float)));
      }
      float ok = 1;
      require(send(client, &ok, 4, MSG_NOSIGNAL) == 4);
      continue;
    }
    if (key == "@linear.rows") {
      unsigned layer = h[3], width = h[2] / 2048;
      require(slots && layer < 40 && layer % 4 != 3 && width &&
              width <= Batch && h[2] == width * 2048 && h[1] == width * 2050);
      vector<float> input(h[1]), output(h[2]);
      require(recv(client, input.data(), h[1] * 4, MSG_WAITALL) ==
              ssize_t(h[1] * 4));
      unsigned index = layer - layer / 4;
      int rank = index % tp;
      check(cudaSetDevice(rank));
      auto &d = devices[rank];
      LinearRows rows{};
      rows.width = width;
      for (unsigned r = 0; r < width; r++) {
        float lane = input[2 * r], pos = input[2 * r + 1];
        require(lane >= 0 && lane < slots && truncf(lane) == lane && pos >= 0 &&
                pos < 1048576 && truncf(pos) == pos);
        rows.state[r] =
            d.linear + (size_t(index / tp) * slots + size_t(lane)) * StateSize;
        rows.pos[r] = unsigned(pos);
      }
      string prefix = "layers." + to_string(layer) + ".linear_attn.";
      auto project = [&](string name, int cols, int n, float *src, float *dst) {
        dense(d, width, prefix + name + ".weight", cols, n, src, dst);
      };
      auto &params = d.params[layer];
      if (!params) {
        vector<float> values;
        auto append = [&](string name, size_t size) {
          auto w = tensors.at(prefix + name);
          require(w.type == "BF16" && w.rows * w.cols == size);
          for (size_t i = 0; i < size; i++)
            values.push_back(bf(w.p + 2 * i));
        };
        append("conv1d.weight", 32768);
        append("dt_bias", 32);
        append("A_log", 32);
        append("norm.weight", 128);
        check(cudaMalloc(&params, values.size() * 4));
        check(cudaMemcpy(params, values.data(), values.size() * 4,
                         cudaMemcpyHostToDevice));
      }
      check(cudaMemcpy(d.dx, input.data() + width * 2, h[2] * 4,
                       cudaMemcpyHostToDevice));
      float *t = d.dy, *z = t + 8192 * width, *a = z + 4096 * width,
            *b = a + 32 * width, *y = b + 32 * width;
      project("in_proj_qkv", 2048, 8192, d.dx, t);
      project("in_proj_z", 2048, 4096, d.dx, z);
      project("in_proj_a", 2048, 32, d.dx, a);
      project("in_proj_b", 2048, 32, d.dx, b);
      causal_conv<<<32, 256>>>(rows, t, params);
      prepare_delta<<<width, 32>>>(t, a, b, params + 32768, params + 32800);
      update_delta<<<32, 128>>>(rows, t, a, b, y);
      gate_delta<<<width, 32>>>(y, z, params + 32832);
      check(cudaGetLastError());
      project("out_proj", 4096, 2048, y, d.dx);
      round_output<<<width * 8, 256>>>(d.dx);
      check(cudaMemcpy(output.data(), d.dx, h[2] * 4, cudaMemcpyDeviceToHost));
      size_t left = h[2] * 4;
      const char *data = reinterpret_cast<const char *>(output.data());
      while (left) {
        auto sent = send(client, data, left, MSG_NOSIGNAL);
        require(sent > 0);
        data += sent;
        left -= sent;
      }
      continue;
    }
    if (key == "@kv.capacity") {
      require(!h[1] && h[2] == 1);
      float result = float(pages);
      require(send(client, &result, sizeof(result), MSG_NOSIGNAL) ==
              sizeof(result));
      continue;
    }
    if (key == "@kv.rows") {
      unsigned layer = h[3], width = h[2] / QuerySize;
      require(layer < LayerCount && width && width <= Batch &&
              h[2] == width * QuerySize && h[1]);
      vector<float> input(h[1]), output(h[2]);
      require(recv(client, input.data(), h[1] * 4, MSG_WAITALL) ==
              ssize_t(h[1] * 4));
      int rank = layer % tp;
      check(cudaSetDevice(rank));
      auto &d = devices[rank];
      auto *arena = d.kv + size_t(layer / tp) * pages * PageTokens * KVStride;
      check(cudaMemcpy(d.dx, input.data(), h[1] * 4, cudaMemcpyHostToDevice));
      RowOffsets offsets{};
      unsigned at = 0;
      // Publish this chunk before reading it. Each causal list only names
      // its own sequence's rows through the current position.
      for (unsigned j = 0; j < width; j++) {
        require(at < h[1] && input[at] >= 1 && input[at] <= MaxVisible &&
                truncf(input[at]) == input[at]);
        offsets.start[j] = at;
        unsigned start = at + 1 + QuerySize;
        at = start + KVStride + unsigned(input[at]) + 1;
        require(at <= h[1]);
        for (unsigned i = start + KVStride; i < at; i++)
          require(input[i] >= 0 && input[i] < pages * PageTokens &&
                  truncf(input[i]) == input[i]);
        check(cudaMemcpyAsync(arena + size_t(input[at - 1]) * KVStride,
                              d.dx + start, KVStride * 4,
                              cudaMemcpyDeviceToDevice));
      }
      require(at == h[1]);
      paged_attention<<<dim3(16, width), 256>>>(arena, d.dx, d.dy, offsets);
      check(cudaMemcpy(output.data(), d.dy, h[2] * 4, cudaMemcpyDeviceToHost));
      size_t left = h[2] * 4;
      const char *data = reinterpret_cast<const char *>(output.data());
      while (left) {
        auto sent = send(client, data, left, MSG_NOSIGNAL);
        require(sent > 0);
        data += sent;
        left -= sent;
      }
      continue;
    }
    bool greedy = key == "@greedy";
    if (greedy) {
      require(h[1] && h[3] && h[3] <= Batch && h[2] == h[3]);
      key = "lm_head.weight";
    }
    bool fused = key.rfind("@gate:", 0) == 0;
    string prefix = fused ? key.substr(6) : "";
    if (fused)
      key = prefix + ".gate_proj.weight";
    auto a = tensors.at(key);
    vector<float> x(h[1]), y(greedy ? h[2] * 248320 : h[2]);
    if (!x.empty()) {
      unsigned width = h[3] ? h[3] : 1;
      require(width <= Batch && a.rows * width == y.size() &&
              a.cols * width == x.size());
      require(recv(client, x.data(), x.size() * 4, MSG_WAITALL) ==
              ssize_t(x.size() * 4));
      size_t rows = 0;
      int parts = 0;
      for (int pass = 0; pass < (fused ? 2 : 1); pass++) {
        if (pass) {
          key = prefix + ".up_proj.weight";
          auto up = tensors.at(key);
          require(up.rows == a.rows && up.cols == a.cols);
          a = up;
        }
        bool fp = a.type == "F8_E4M3";
        size_t bytes = a.rows * a.cols * (fp ? 1 : 2);
        require((fp || a.type == "BF16") && bytes <= 1024ull * 1024 * 1024);
        // Finish on 128-row boundaries so FP8 scale tiles stay intact.
        parts = a.rows >= 512 && a.rows % (128 * tp) == 0 ? tp : 1;
        rows = a.rows / parts;
        size_t chunk = bytes / parts;
        for (int rank = 0; rank < parts; rank++) {
          if (tp > 1)
            check(cudaSetDevice(rank));
          auto &d = devices[rank];
          char *matrix = d.staging;
          float *scale = nullptr;
          auto cached = d.resident.find(key);
          if (cached != d.resident.end()) {
            matrix = cached->second;
            if (fp)
              scale = reinterpret_cast<float *>(matrix + chunk);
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
              check(cudaMemcpy(scale, s.p + rank * scales, scales,
                               cudaMemcpyHostToDevice));
            } else if (chunk <= capacity - d.used) {
              matrix = d.arena + d.used;
              d.resident.emplace(key, matrix);
              d.used += chunk;
            }
            check(cudaMemcpy(matrix, a.p + rank * chunk, chunk,
                             cudaMemcpyHostToDevice));
          }
          if (!pass)
            check(cudaMemcpy(d.dx, x.data(), x.size() * 4,
                             cudaMemcpyHostToDevice));
          mv<<<dim3(rows, width), 256>>>(matrix, scale, d.dx, d.dy, a.cols,
                                         pass != 0);
          check(cudaGetLastError());
        }
      }
      for (int rank = 0; rank < parts; rank++) {
        if (tp > 1)
          check(cudaSetDevice(rank));
        check(cudaMemcpy2D(y.data() + rank * rows, a.rows * sizeof(float),
                           devices[rank].dy, rows * sizeof(float),
                           rows * sizeof(float), width,
                           cudaMemcpyDeviceToHost));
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
    // Return one token ID per row instead of sending the full vocabulary.
    if (greedy) {
      for (unsigned r = 0; r < h[2]; r++) {
        float *row = y.data() + r * 248320;
        unsigned best = 0;
        for (unsigned j = 1; j < 248320; j++)
          if (row[j] > row[best])
            best = j;
        require(isfinite(row[best]));
        y[r] = float(best);
      }
      y.resize(h[2]);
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
