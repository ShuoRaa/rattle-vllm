# Stories260K CPU compiler comparison

Run `python3 benchmarks/compare.py > results.json` from the root on x86-64 Linux with weights, prebuilt Rattle standard libraries, `RATTLE_DIR` and `rustc` available. Set `RUSTC` to override the compiler path and `CPU` to select a logical CPU. This compares the same inference code, removing only the Rattle dialect attribute and renaming source files for rustc.

The [raw three-way run](epyc.json) used AMD EPYC 9355 core 0 for inference. The [earlier two-way run](release.json) used the same release options. Each build starts a compiler process with no application binary or object files. Toolchain setup, libraries, CUDA and weight downloads are excluded. The OS page cache was left warm. Each runtime trial launches a process and feeds four successive requests, checking identical output across all trials. Build order rotates, and compilation uses normal CPU affinity. The results below are wall-clock medians in milliseconds.

| Workload | Rattle default | Rattle -O3 | rustc -O |
|---|---:|---:|---:|
| Application build, 6 trials | 34.40 | 431.27 | 343.08 |
| Launch through first token, 12 trials | 1.363 | 0.703 | 1.403 |
| Warm 32-token completion | 3.700 | 2.558 | 2.716 |
| 256-token prompt, one cached token | 45.387 | 29.484 | 30.325 |
| Same prompt, 255 cached tokens | 0.410 | 0.227 | 0.252 |

Rust built the release application faster. Optimized Rattle recorded lower median request times here. Sub-millisecond measurements include pipe I/O and scheduling noise. The launch metric includes checkpoint loading. These measurements do not establish a general language speed advantage or characterize GPU workloads, Qwen4, concurrent serving or vLLM. Both Rattle configurations use `--unproved`.

## Independent Rust check

Run `python3 benchmarks/check_reference.py` after building the engine. This compiles [a separate Rust forward pass](reference.rs) with contiguous per-layer history and no Rattle imports. The driver supplies known prompt IDs, decodes generated IDs and compares text and counts against 13 cold CLI runs including page boundaries and the full context. The independent implementation has different cache and tokenizer responsibilities, so its timings are excluded from the compiler comparison.

## Qwen4 FP8 HTTP baseline

[EvalScope results](qwen4-evalscope.json) were collected on the inference host via loopback with two RTX 5090s, two projection ranks and a 3072 MiB dense matrix cache per rank. Run [perf.sh](../qwen4/perf.sh) for the short workload. The server and helper started before the first request. All 24 requests succeeded. As client concurrency rose from 1 to 4, mean latency rose from 1.66 to 6.38 seconds. Serialized execution limits throughput. These tiny samples do not establish tail latency under sustained load.

The last record is a separate boundary test. Its prompt contains 124 copies of ID 220 followed by 760, 6511, 314, 9338, 369. One request generated two tokens in 41.047 s. EvalScope reports full response latency as TTFT for these non-streaming requests. Streaming timing and per-token decode latency are unavailable.

## Official vLLM comparison

The [reference commit](https://github.com/vllm-project/vllm/tree/5a02ff785caf2427521d543e4d41f4cc445db546) was resolved from upstream main on 2026-12-21. The baseline helper checks the local image revision against [vllm.sha](vllm.sha) and runs the immutable image ID. Set `VLLM_IMAGE` to the matching image, then run `benchmarks/vllm-baseline.sh --check`. With Rattle stopped and `MODEL` set to the same snapshot, start `benchmarks/vllm-baseline.sh` and run `PORT=18040 qwen4/perf.sh` on the same host. Run Rattle separately with port 18039. Both use greedy token IDs. Record admission failures and any explicit MAX_MODEL_LEN override. Neither of the available local images matched this commit. The following comparison used the pinned official wheel instead.

Run `MODEL=/path/to/checkpoint benchmarks/vllm-wheel.sh --check` to verify the SHA-256 of the [upstream wheel](https://wheels.vllm.ai/5a02ff785caf2427521d543e4d41f4cc445db546/vllm-0.36.0rc1.dev474%2Bg5a02ff785-cp311-abi3-manylinux_2_28_x86_64.whl), imported module path and embedded revision. Omit `--check` to serve. The script requires uv and a local Python 3.14 container with PyTorch 2.14.0+cu132. The default image ID identifies the dependency environment used for this test. Set `VLLM_RUNTIME` to supply another compatible environment. The installed vLLM in that image was shadowed by the read-only wheel directory. The measured version was `0.36.0rc1.dev474+g5a02ff785`. FlashInfer 0.7.7 ignored incompatible cached kernels from 0.7.6. Official settings included TP2, eager execution, automatic context sizing and CPU Engram offload.

Both servers ran separately on GPUs 0 and 1 with the same Qwen4-35B-A3B-FP8 snapshot. Rattle used four slots and a 1 GiB KV pool per rank. The engines have different memory budgets and execution paths. Timings exclude startup. Run the streaming commands below in order. For the final row run `python3 benchmarks/long_prompt.py --port 18040` or use 18039 for Rattle. Both sparse tests used warmed servers with no concurrent requests. The upstream prefix hit counter was zero.

| Workload | Rattle 75f057d | Official 5a02ff785 |
|---|---:|---:|
| 5 in / 2 out, concurrency 1, output tokens/s | 3.49 | 8.33 |
| Same, concurrency 2 | 4.49 | 16.58 |
| Same, concurrency 4 | 4.20 | 23.11 |
| 1,024 in / 128 out, first token | 61.497 s | 0.065 s |
| 1,024 in / 128 out, total | 76.657 s | 5.885 s |
| 2,055 in / 2 out, buffered total | 138.989 s | 0.188 s |

The [Rattle](paged-short.json) and [official](official-short.json) short runs each completed 24 requests. Grouping EvalScope responses by prompt ID, both produced the same text for 16 of 24 cases. For 6124 and 14898 the official engine used a period instead of a comma in one and two responses respectively. For 9564 Rattle returned underscores six times. Upstream returned underscores once and “ Berlin.” five times. The variations remain unresolved.

The [Rattle](paged-1k.json) and [official](official-1k.json) 128-token continuations had identical UTF-8 SHA-256 `759a5327d529496106b14c8f926d49f1ff416e1d874309917abf017656f4b7f8`. Both [Rattle](sparse-idle.json) and [official](sparse-official.json) sparse requests returned “ Paris.”. Each long case ran once per engine. These synthetic checks do not establish numerical equivalence or production capacity.

| Upstream component under vllm/ | Local coverage | Next acceptance check |
|---|---|---|
| v1/engine/core.py and v1/core/sched/scheduler.py | Stories scheduling, separate Qwen4 execution | Reduce long-request slowdown under sustained traffic |
| v1/core/kv_cache_manager.py | CPU Stories pages, GPU Qwen4 pages | Exercise simultaneous long prompts |
| v1/worker/gpu/model_runner.py | Batched Stories kernel, Qwen4 matrix calls | Compare batched logits with cold runs |
| models/qwen4_exp/nvidia/model.py and common/qsa_indexer.py | FP8 text model and block selection | Compare real long-context token outputs |
| distributed/parallel_state.py | Local projection row splits | Verify collectives and recovery |
| entrypoints/openai/completion/serving.py | Non-streaming token IDs | Measure streaming TTFT and cancellation |

The [interleaved Qwen4 run](qwen4-interleaved.json) uses the same prompts, ranks and request counts with four server slots. It passed 24/24 requests. At concurrency four, output throughput was 1.17 tokens/s and mean latency was 6.68 s. This small run does not establish a speedup. The separate scheduler test verifies that two short completions can finish while a longer prompt is still active.

The [streaming run](qwen4-stream.json) used `STREAM=1 qwen4/perf.sh` on the same two devices. All 24 completions succeeded. Mean TTFT was 1.37, 2.68 and 5.31 seconds at concurrency 1, 2 and 4. Throughput stayed near 1.2 output tokens/s. Each two-token response gives only one inter-token interval. These results measure Rattle alone.

### Two-rank release measurements

The [resident expert run](qwen4-resident.json) enables Rattle release optimization and 16 GiB of FP8 caching on each card. The [batched run](qwen4-batched.json) adds grouped expert and dense projections. The same four slots and streaming workload were used on both runs. At concurrency four, the observed output rates were 2.78 and 4.46 tokens/s respectively. Both runs used repeated short inputs, so expert cache reuse can be high. Neither result predicts sustained performance for diverse prompts.

The [1K streaming check](qwen4-1k.json) sent 1,019 copies of ID 220 followed by 760, 6511, 314, 9338, 369. One request generated 128 tokens in 92.11 s with 72.26 s TTFT. This synthetic workload validates the request length. Its repetitive content is not a quality benchmark.

### Mixed request regression

Run `python3 benchmarks/soak.py --clients 8 --requests 100` against the loopback service. The driver records a serial reference per prompt, then alternates between streamed and buffered calls. It compares generated text, finish reason and usage. The [100-request run](qwen4-mixed.json) used the archive built from `a549af3`, four slots, two ranks, 3072 MiB dense and 16384 MiB expert caching per rank. A separate 2,055-token request was in flight throughout the short workload. The short requests all matched their reference, with p50/p95/p99 latency of 4.73/6.29/6.82 seconds. The throughput count excludes the long request. Use `--prompts FILE` and `--output-tokens N` for other inputs. This is a short concurrency regression, not an endurance test.

The separate boundary request used 2,050 copies of ID 220 and the five-token France suffix. It returned IDs decoded as “ Paris.” in 381.88 seconds including contention with the short workload. This exercised selection beyond 512 complete blocks. Run `python3 benchmarks/long_prompt.py` against the API to check the same suffix. The time is unsuitable for interactive long prompts and this isolated check cannot establish long-context accuracy.

## Qwen4 host compiler comparison

From a checkout with a built `qwen4/matrix` and matching `qwen4/tensors.idx`, stop the API, export `MODEL`, `RATTLE_DIR` and `RUSTC`, and run `python3 benchmarks/qwen4_compilers.py`. The [raw results](qwen4-compilers.json) use the Qwen4 source from `a549af3` on GPUs 0 and 1. Only the dialect line and file extensions change for rustc. Six clean builds per configuration alternate order. Prebuilt toolchains, CUDA compilation and data preparation are excluded.

| Median | Rattle -O3 --unproved | rustc -O |
|---|---:|---:|
| Application build | 772.03 ms | 1,382.50 ms |
| CLI launch through three generated tokens | 1,919.08 ms | 2,102.28 ms |
| Host executable size | 532,656 bytes | 4,780,032 bytes |

All twelve runs produced 11751, 13, 561. Each run starts a fresh instance of the same CUDA helper before timing the CLI. Measurements include first-use weight transfers and exclude helper initialization. Rattle had lower medians in this workload, but one request took 3.14 seconds. These same-source trials do not measure steady-state throughput, identify a causal language advantage or substitute for an independent vLLM baseline.

### GPU paging measurements

Run `STREAM=1 bash qwen4/perf.sh` followed by `bash benchmarks/long-eval.sh` with the EvalScope interpreter in `PYTHON`. Select port 18039 for Rattle or 18040 for the isolated upstream process. The long input contains 1,019 copies of token 220 followed by the five-token France prompt. This synthetic input exercises attention length and says little about retrieval quality.

On two RTX 5090s, the [paged run](paged-1k.json) took 76.6565 s with 61.497 s to first token, compared with 92.1094 s and 72.265 s in the [earlier run](qwen4-1k.json). Both generated 128 tokens. The change includes caching immutable vector weights and moving full attention to a GPU page pool. Each result is one request. The [short run](paged-short.json) completed 24 requests. At concurrency four it measured 4.20 output tokens/s, down from 4.46 in the earlier run.

### Timed mixed-load validation

Launch `serve.sh` from the Qwen4 directory with `MODEL` exported and four slots. For process monitoring record its PID with `echo $! >supervisor.pid` immediately after starting it in the background. In that directory run the following on the same host.

```bash
python3 ../benchmarks/long_prompt.py >sparse.json &
sparse=$!
python3 ../benchmarks/soak.py --seconds 1800 --clients 8 --monitor samples.jsonl >timed.json
wait "$sparse"
curl -fsS http://127.0.0.1:18039/metrics
```

The [timed run](endurance.json) completed 3,372 two-token requests in 1,803.47 seconds. Eight clients alternated buffered and streaming calls using eight country prompts. Every result matched that prompt's initial serial response for text, usage and finish reason. This checks consistency only. The separate [2,055-token sparse request](sparse-paged.json) overlapped setup and the first part of the timed workload. It returned “ Paris.” after 711.86 seconds and is excluded from the short latency distribution. Short request P50/P95/P99 were 4.08/6.35/7.98 seconds. No timed request failed.

All 179 [samples](paged-telemetry.jsonl) reported 22,022 MiB used on each GPU. Worker RSS ranged from 19,264,168 to 19,557,244 KiB and server RSS from 85,524 to 307,028 KiB. These are process resident sizes including mapped files. After drain the scheduler reported zero active, pending, used and reserved pages and a lifetime peak of 132 pages. Two intentional admission failures from the earlier boundary test remained in the cumulative counter. The measurement covers one local half-hour run with a single long request. Multi-hour stability, diverse long prompts and distributed failures still need separate tests.
