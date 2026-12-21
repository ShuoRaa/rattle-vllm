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
