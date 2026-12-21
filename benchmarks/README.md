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
