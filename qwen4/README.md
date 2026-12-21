# Qwen4 short-context reference

This standalone experiment supports token IDs from the [Qwen4-35B-A3B-FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8). Use a trusted local snapshot with the original 128 PLE shards, 128×128 expert scales and tiktoken.model. The tensor index is tied to the snapshot. Rebuild it if any file changes.

With the same Rattle prerequisites as the root project, CUDA 13 and an RTX 5090, run from this folder:

```sh
export MODEL=/path/to/Qwen4-35B-A3B-FP8
./build.sh
python3 index.py "$MODEL" > tensors.idx
CUDA_VISIBLE_DEVICES=0 python3 test_model.py "$MODEL"
```

For one request start `./matrix "$MODEL" tensors.idx` and wait for `ready`. In another terminal run `./qwen 2 760 6511 314 9338 369`. The first argument limits generation, followed by prompt IDs for “The capital of France is”. Output is one ID per line. The first generated ID in the smoke test is 11751 (“ Paris”). The helper accepts one local connection on port 18038 and exits on disconnect. Use only on a trusted machine.

Rattle evaluates all 40 text layers, including four residual streams, n-gram embeddings, recurrent gated delta attention, dense causal attention for short sequences and eight routed experts plus a shared expert. The helper maps checkpoint files, reads rows and performs BF16 and block-scaled FP8 matrix-vector products with FP32 accumulation. Python prepares the index and drives tests. Neither inference executable loads vLLM, Transformers or PyTorch.

The implementation follows the model configuration and equations in the Apache-2.0 [Transformers Qwen4 implementation](https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen4_exp). It hardcodes the observed PLE parameters. Activations use FP32. The 128-position limit keeps full attention within the checkpoint's sparse index budget. No long-context selection, multimodal input, chat formatting, HTTP scheduling or speculative decoding is provided here. The three factual completions are smoke checks only. Logit parity and production reliability remain unverified.

The helper reserves 6144 MiB for frequently used BF16 matrices and 1 GiB of staging space in addition to runtime overhead. Set `QWEN_CACHE_MIB=0` before starting the helper to stream all matrices. FP8 expert weights are streamed on demand. On one RTX 5090, two runs of `./qwen 3 760 6511 314 9338 369` took 3.002 and 3.663 seconds with caching disabled and 2.179 and 2.191 seconds with caching enabled. Each run started with a fresh helper, measured after readiness, and produced IDs 11751, 13, 561. These short runs include cache population and do not measure steady-state throughput.

For local row parallelism, set `CUDA_VISIBLE_DEVICES=0,1 QWEN_TP=2 QWEN_CACHE_MIB=3072` before the test or helper command. Cache limits apply per device. Large projections split across devices where each shard contains whole 128-row tiles. Small projections stay on the first device. Each rank receives the same activation, and the host gathers disjoint output rows in order. This single-process implementation uses no NCCL. The three smoke prompts passed with two RTX 5090s. Four-way partitioning is experimental and unverified. No speedup is assumed.
