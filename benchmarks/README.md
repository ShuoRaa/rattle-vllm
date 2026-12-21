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

### Batched prefill and expert gating

Revision 19f8ed4 batches QKV, indexer and output projections for up to eight rows, keeps linear state updates in sequence order and submits all full-attention rows in one worker request. Each expert uses two worker calls instead of three. The gate and up projections share the input and the up kernel applies the gate before returning data. At the worker interface each expert row now transfers 2,048 input values and 512 output values for the paired projections instead of twice those amounts. The down projection still needs a separate round trip. Values on this interface are FP32.

The following runs used the same dual RTX 5090 host with the 5/2 and 1,024/128 streaming workloads above. The intermediate build kept FP32 projection boundaries. The selected build rounds batched projection inputs and outputs to BF16 precision except the final logits.

| Build | Concurrency 4 output tokens/s | 1K first token (s) | 1K total (s) |
|---|---:|---:|---:|
| [Paged](paged-short.json) [baseline](paged-1k.json) | 4.20 | 61.497 | 76.657 |
| [Intermediate](fused-short.json) [FP32](fused-1k.json) | 8.63 | 37.769 | 46.909 |
| [Selected](aligned-short.json) [BF16 boundaries](aligned-1k.json) | 7.20 | 51.225 | 64.013 |
| [Official](official-short.json) [5a02ff785](official-1k.json) | 23.11 | 0.065 | 5.885 |

Each short run completed all 24 requests. The selected build produced Paris with a period, Tokyo and Rome with commas and Berlin with a period on each repetition. Comparing counts of identical strings per prompt against the stored official sample gives 20 matches out of 24, up from 16. Upstream produced three different punctuation marks across the Tokyo and Rome responses and one underscore response for Berlin. The 128-token continuation matched the upstream text digest reported above. These probes guided precision selection and cannot establish general quality. Single-run timings include variation in cache state and system load.

### One-hour release exercise

The extracted 19f8ed4 release served eight clients with four slots for [3,607.51 seconds](mixed-hour.json). The [ten prompts](mixed.txt) include Chinese, English, code and reasoning tasks with up to eight generated tokens. The 3,758 timed requests had zero failures against their serial references. P50/P95/P99 were 7.03/13.08/16.24 seconds. A separate [2,055-token request](mixed-sparse.json) returned “ Paris.” in 467.24 seconds while the clients continued. This workload differs from the earlier two-token test.

All 357 [samples](mixed-samples.jsonl) reported 22,022 MiB per GPU. Worker RSS rose from 27,483,628 KiB to a peak of 28,537,104 KiB and ended at 28,051,176 KiB. Server RSS peaked at 321,220 KiB and ended at 86,340 KiB. Active requests, pending requests, KV reservations and KV usage drained to zero. The lifetime peak was 134 pages. Both rejection events came from pre-load testing. The run covers a single host and one overlapping sparse request. See the [replay instructions](../docs/qwen4-operations.md).

### GPU linear recurrence versus the upstream main snapshot

On 2026-12-21 both hosts resolved upstream main to [a2d80a367](https://github.com/vllm-project/vllm/tree/a2d80a367b857fef10e74668fea7eefc9833d119). Its wheel index returned HTTP 404. The reference used that revision's Python source over the earlier 5a02ff785 wheel, retaining the compiled extensions and generated version metadata. The [12-commit diff](https://github.com/vllm-project/vllm/compare/5a02ff785caf2427521d543e4d41f4cc445db546...a2d80a367b857fef10e74668fea7eefc9833d119) included Rust changes and no changes to csrc. This is a source overlay comparison. The installed wheel still identifies itself as 5a02ff785. Run `SOURCE_A2=1 bash benchmarks/vllm-wheel.sh --check` to verify both artifacts, then omit `--check` to serve. The original wheel benchmark remains available with SOURCE_A2 unset.

Both engines ran separately on the same two RTX 5090s and Qwen4 FP8 snapshot. Use the streaming workloads and buffered sparse check above. Short tests had 24 successes per engine. The single long measurements exclude startup and use synthetic padding. The previous Rattle column comes from historical runs.

| Measurement | Previous 19f8ed4 | Rattle e8224c5 | Upstream a2d80a367 overlay |
|---|---:|---:|---:|
| Output tokens/s at concurrency 1 | 3.69 | 7.80 | 8.98 |
| Output tokens/s at concurrency 2 | 5.88 | 12.11 | 15.66 |
| Output tokens/s at concurrency 4 | 7.20 | 14.63 | 29.28 |
| 1,024 in / 128 out, first token (s) | 51.225 | 22.056 | 0.074 |
| 1,024 in / 128 out, total (s) | 64.013 | 29.581 | 6.974 |
| 2,055 in / 2 out, total (s) | — | 45.512 | 0.186 |

Compare [Rattle short](delta-short.json) with [upstream short](main-a2-short.json). Counts of exact texts grouped by prompt matched for 21 of 24 samples. Rattle produced a comma after Rome six times. Upstream emitted three commas and three periods. The [Rattle 1K](delta-1k.json) and [upstream 1K](main-a2-1k.json) continuations had the same UTF-8 digest as the earlier 128-token result. The [Rattle sparse](delta-sparse.json) and [upstream sparse](main-a2-sparse.json) continuations both read “ Paris.”. These cases do not establish numerical parity.

Per linear layer and row the steady-state worker payload falls from 26,688 FP32 values to 4,098 including the lane and position, excluding headers and initial weight loads. Greedy selection returns one ID in place of 248,320 scores. The worker still copies logits from device to host. Four slots used 22,152 MiB per GPU during this run. The one-hour test above covered the previous revision.

### Grouped experts, residual mixing and batched PLE

Revision 761a696 processes up to 32 positions per chunk. The worker batches routed experts, keeps whole shared experts on device and combines residual mixer projections. PLE lookups and projections use one call per chunk. [Intermediate trials](prefill-trials.json) cover grouped experts, residual mixing, shared expert fusion and the 32-row chunk in that order. The extra warm grouped run followed the long prompt.

The [upstream snapshot](https://github.com/vllm-project/vllm/tree/82a2e12f89573f753620d2150874ea2b6755fc52) wheel index returned HTTP 404. Run `SOURCE_SNAPSHOT=82a2e12f8 bash benchmarks/vllm-wheel.sh --check` to verify the source archive and the original 5a02ff785 extension wheel. Omit `--check` to serve. The [20-commit diff](https://github.com/vllm-project/vllm/compare/5a02ff785caf2427521d543e4d41f4cc445db546...82a2e12f89573f753620d2150874ea2b6755fc52) had no csrc changes. This reference runs the new Python sources with the older binary extensions, eager mode and TP2. Both servers used the same checkpoint separately on GPUs 0 and 1.

Run `STREAM=1 bash qwen4/perf.sh` then `bash benchmarks/long-eval.sh` three times on each endpoint using PORT 18039 and 18040 respectively. [Rattle results](prefill-replay.json) and [upstream results](upstream-82-replay.json) alternate the three short concurrency levels with a single 1,024-input, 128-output request in each round. For isolated long inputs set a different `CACHE_SALT` for each upstream long-eval run and use `--cache-salt` for upstream long_prompt.py. [Isolated results](isolated-inputs.json) include 2,055 and 4,096 token buffered requests. The upstream prefix hit counter stayed at 3,264 during isolated tests.

| Workload | Rattle | Upstream source overlay |
|---|---:|---:|
| 5 in / 2 out, concurrency 1, output tokens/s | 17.37 | 19.54 |
| Concurrency 2, output tokens/s | 20.52 | 21.27 |
| Concurrency 4, output tokens/s | 23.17 | 37.00 |
| 1,024 in / 128 out, isolated first token | 13.430 s | 0.061 s |
| Same, total time | 16.470 s | 5.944 s |
| 2,055 in / 2 out, buffered | 27.213 s | 0.153 s |
| 4,096 in / 2 out, buffered, single run | 54.188 s | 0.205 s |

Numbers are three-run medians except the 4,096-token row. Rattle concurrency-four throughput ranged from 22.38 to 32.05 tokens/s. Upstream ranged from 20.99 to 37.15. The earlier delta result of 14.63 tokens/s and 29.58 s for 1K was a single historical run. There were 72 successful short completions per engine. Grouping exact texts by input, 69 of 72 matched. Upstream emitted two periods instead of commas after Rome and one underscore answer instead of Berlin. All three unsalted 128-token outputs per engine matched the previous UTF-8 digest. These repeated whitespace prompts test length and throughput only.
