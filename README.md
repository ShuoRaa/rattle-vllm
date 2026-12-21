# rattle-vllm

An independent inference engine built with [Rattle](https://github.com/anthropics/rattle). The [rattlevllm delivery guide](DELIVERY.md) covers the Linux Qwen4 FP8 binary, dual-GPU startup, smoke checks and outstanding production work. [Qwen4](qwen4/README.md) supports text chat, streamed completions and grouped expert projections through a separate CUDA helper.

The smaller Stories260K runtime below provides a CPU reference and optional CUDA execution. Both runtimes operate without Python, PyTorch or vLLM after offline model preparation. This project is unaffiliated with vLLM and Anthropic.

## Run locally

Use x86-64 Linux with AVX2. Follow the [official compiler bootstrap instructions](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle#building-from-source) first. The tested Anthropic Rattle commit is `3237c1496`. The compiler bootstrap can take hours.

```bash
export RATTLE_DIR=/absolute/path/to/anthropics-rattle/rattle
(cd "$RATTLE_DIR" && bazel build --output_groups=code //library/{core,os,access,heap,global,alloc,std})
./fetch.sh
./build.sh
printf '32\n10 Once upon a time\n' | ./engine
```

Each line contains a generation limit and an optional prompt. The result contains prompt length including BOS, generated token count, reused token count and the completion. In this example the second request reuses four positions from the first.

```text
1 32 0 "Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One"
5 10 4 ", there was a little girl named Lily"
```

## Optional CUDA execution

The CLI and HTTP scheduler can run the complete Stories260K forward pass in a CUDA C++ helper. Rattle handles tokenization, prefix matching and generation. The helper holds a contiguous GPU cache and accepts one local client on port 18036. Use a trusted host and the same checkpoint in both processes. Start the helper first, then run `./engine --serve --cuda --slots 4` for batched HTTP decoding. Rebuild both executables together when the wire format changes.

Tested on an RTX 5090 with CUDA 13. Build and compare against CPU output with:

```sh
nvcc -arch=sm_120 -O3 --fmad=false stories.cu -o stories-cuda
python3 test_cuda.py
TEST_CUDA_HTTP=1 python3 test_engine.py -v
```

For interactive use, start `./stories-cuda` in one terminal and `./engine --cuda` in another. The helper exits when the CLI disconnects. Each iteration uses one loopback round trip and one CUDA launch with one block per active sequence. The helper reserves 32 contiguous slots (20 MiB of KV payload). Rattle assigns stable slot IDs across batch changes and requests device-to-device prefix copies on forks. GPU pages are not shared.

## Local HTTP demo

Start `./engine --serve` and run the following command in another shell.

```bash
curl -sS --http1.1 http://127.0.0.1:8036/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"stories260K","prompt":"Once upon a time","max_tokens":10}'
```

Use `./engine --serve --port 8036 --slots 4` to set the loopback port and concurrent sequence limit (1–32, default 2). Each slot adds one socket worker and up to 640 KiB of CPU KV payload. `GET /health` returns `ok` and `GET /metrics` exposes capacity, active and pending sequences, completed requests, generated tokens and reused tokens in Prometheus text format. Both endpoints share the worker pool and can wait under load. Pending counts exclude connections waiting in the OS backlog.

The loopback server implements a narrow subset of the OpenAI completions format. It accepts one UTF-8 string prompt, an optional model name and an optional positive integer limit (default 32). Send raw UTF-8 with Content-Length. The parser handles simple string escapes but does not decode Unicode escape sequences. Requests are limited to 8 KiB including headers, prompts to 1024 bytes and model context to 512 positions. Chat, streaming, sampling controls and public deployments are outside this demo.

## Implementation

- [engine.rt](engine.rt) manages sequence state and stopping. [cuda.rt](cuda.rt) drives the optional CUDA helper.
- [stories.rt](stories.rt) loads the fixed checkpoint layout, executes RMSNorm, grouped-query attention with RoPE, SwiGLU and greedy decoding. Each cache maps logical positions to independently allocated 16-token pages. Each page holds keys and values for all layers. Attention reads these pages directly in token order. A new prompt keeps the exact matching prefix up to its penultimate token and recomputes the last position for logits.
- [tokenizer.rt](tokenizer.rt) loads the 512-piece vocabulary and performs score-based BPE with byte fallback.
- [api.rt](api.rt) defaults to two HTTP threads and one [CPU scheduler](scheduler.rt). Each HTTP thread submits at most one request at a time. Between iterations the scheduler fills vacant slots using the longest matching prefix across idle and active caches. Each iteration advances all active sequences by one prompt or decode token, layer by layer. Completed requests leave immediately. The response header `X-Rattle-Peak-Batch` reports the largest batch the request joined.
- On CPU, when a new request matches an active sequence better than an idle cache, it shares reference-counted KV pages for the matching prefix. A write to a shared partial page copies it first. The scheduler recycles a detached page only after its last owner releases it. At default capacity, two 512-position caches need at most 64 pages (1.25 MiB of KV data). Matrix operations still run one row at a time. Continuous batching here provides interleaving, with no throughput claim.
- [test_engine.py](test_engine.py) uses the Python standard library for black-box tests. Stop the server first, then run `python3 test_engine.py -v`. Tests cover greedy text, prefix reuse versus fresh processes, page recycling, live prefix forks, mid-request slot refill, context limits and concurrent HTTP requests.

## Limits and provenance

The root HTTP server supports Stories260K. The Qwen4 experiment uses a separate server. Full vLLM compatibility remains out of scope for this build. The compiler uses Rattle's Rust dialect with `--unproved`. No formal verification is claimed. Use only trusted local inputs and weights.

The [TinyLlamas model and tokenizer](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K) are downloaded separately and checked against [pinned checksums](weights.sha256). The checkpoint format and expected greedy output follow [llama2.c](https://github.com/karpathy/llama2.c). No model weights are included. Project source is licensed under [Apache-2.0](LICENSE).

## Linux deployment bundle

Run `./deploy/package.sh --cuda` from a prepared Linux checkout to build an archive under `dist/`. Omit `--cuda` for a CPU-only package. The bundle excludes model weights and the experimental Qwen4 executable. On the target machine, verify the archive checksum, extract it and enter the extracted folder. Run `sha256sum -c SHA256SUMS`, then `./fetch.sh` or supply both weights and run `sha256sum -c weights.sha256`. Launch `./engine --serve` from this directory. Python is only required for the optional tests.

The included Dockerfile packages the static CPU executable. From the extracted directory run `docker build -t rattle-stories .` then `docker run --rm --read-only --network host -v "$PWD:/model:ro" rattle-stories` on Linux. The service binds to host loopback. Give the container user read access to both model files. This local deployment has no authentication or TLS.

See the [CPU compiler comparison](benchmarks/README.md) for build times and request latency with Rattle and rustc.

See the [Qwen4 operations guide](docs/qwen4-operations.md) for release checks, local examples, load testing and rollback.
