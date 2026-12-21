# Qwen4 FP8 text reference

This standalone experiment supports ordinary text and token IDs from the [Qwen4-35B-A3B-FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8). Use a trusted local snapshot with the original 128 PLE shards, 128×128 expert scales and tiktoken.model. The tensor index is tied to the snapshot. Rebuild it if any file changes.

With the same Rattle prerequisites as the root project, CUDA 13 and an RTX 5090, run from this folder:

```sh
export MODEL=/path/to/Qwen4-35B-A3B-FP8
./build.sh
python3 index.py "$MODEL" > tensors.idx
CUDA_VISIBLE_DEVICES=0 python3 test_model.py "$MODEL"
```

For one request start `./matrix "$MODEL" tensors.idx` and wait for `ready`. In another terminal run `./qwen 2 760 6511 314 9338 369`. The first argument limits generation, followed by prompt IDs for “The capital of France is”. Output is one ID per line. The first generated ID in the smoke test is 11751 (“ Paris”). The helper accepts one local connection on port 18038 and exits on disconnect. Use only on a trusted machine.

Rattle evaluates all 40 text layers, including four residual streams, n-gram embeddings, recurrent gated delta attention, dense causal attention for short sequences and eight routed experts plus a shared expert. The helper maps checkpoint files, reads rows and performs BF16 and block-scaled FP8 matrix-vector products with FP32 accumulation. Python prepares the index and drives tests. Neither inference executable loads vLLM, Transformers or PyTorch.

The implementation follows the model configuration and equations in the Apache-2.0 [Transformers Qwen4 implementation](https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen4_exp). It hardcodes the observed PLE parameters. Batched matrix projections round input and output activations to BF16 precision. Residuals and final logits stay in FP32. The context check uses the checkpoint limit of 1,048,576 evaluated positions. The indexer pools four keys per block and selects up to 512 blocks plus the unfinished tail. Run `./qwen --test-index` for a synthetic 2,055-position selection check. A 2,055-token synthetic prompt has been exercised on RTX 5090. Full context remains unverified. Full attention uses GPU KV pages. GPU memory holds recurrent state. The sparse block index remains on the CPU. Multimodal input and speculative decoding are unsupported. The three factual completions are smoke checks only. Logit parity and production reliability remain unverified.

The helper reserves 6144 MiB for frequently used BF16 matrices and 1 GiB of staging space in addition to runtime overhead. Set `QWEN_CACHE_MIB=0` before starting the helper to stream all matrices. FP8 expert weights are streamed unless the expert arena is enabled. On one RTX 5090, two runs of `./qwen 3 760 6511 314 9338 369` took 3.002 and 3.663 seconds with caching disabled and 2.179 and 2.191 seconds with caching enabled. Each run started with a fresh helper, measured after readiness, and produced IDs 11751, 13, 561. These short runs include cache population and do not measure steady-state throughput.

For local row parallelism, set `CUDA_VISIBLE_DEVICES=0,1 QWEN_TP=2 QWEN_CACHE_MIB=3072` before the test or helper command. Cache limits apply per device. Large projections split across devices where each shard contains whole 128-row tiles. Small projections stay on the first device. Each rank receives the same activation, and the host gathers disjoint output rows in order. This single-process implementation uses no NCCL. The three smoke prompts passed with two RTX 5090s. Four-way partitioning is experimental and unverified. No speedup is assumed.

## Local EvalScope test

Run `python3 vocab.py "$MODEL"` to export byte decoding, merge rules and Unicode classes. This requires the matching tokenizer-compat/tokenizer.json. Repeat this step when upgrading from an older package. Start `CUDA_VISIBLE_DEVICES=0,1 QWEN_TP=2 QWEN_CACHE_MIB=3072 ./matrix "$MODEL" tensors.idx`, wait for readiness and run `./qwen --serve` in another terminal. The helper stays connected across requests. The endpoint accepts greedy string or token-ID completions. Set `stream: true` for server-sent events. The final event includes usage and the finish reason, followed by `[DONE]`. A failed token write marks the sequence for cancellation at a scheduling boundary. Disconnects during prefill are only detected when a write is attempted.

```sh
curl -sS http://127.0.0.1:18039/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-FP8","prompt":[760,6511,314,9338,369],"max_tokens":2}'
./perf.sh
```

Run the script on the same host with EvalScope available to Python. Set `PYTHON` and `PYTHONPATH` for a source installation. It measures client concurrency 1, 2 and 4 with five input and two output tokens. The server accepts `--serve --slots N` (default 4). Every active sequence maintains independent recurrent state, convolution buffers and attention history. Each CUDA projection group contains at most 32 rows, which can include multiple prompt positions. Longer prompts advance one position while shorter work is active. Residual mixers, common and routed experts, and the vocabulary head use batched projections. Rattle selects the eight routes per token. The worker assigns whole FP8 experts by expert ID modulo rank count, runs grouped kernels and reduces results in each token’s original routing order. The scheduler packs causal slot lists for a batch of queries. A single CUDA launch evaluates all query rows in a full attention layer. Recurrent updates still execute in causal order. The worker keeps both intermediate expert activations and mixer projections on device. Each non-final mixer returns the weighted mean and injection gates in one response. The worker preallocates 63.75 MiB per configured slot across all ranks for linear recurrence and convolution history, in addition to attention pages and transient buffers. Additional connections wait in the socket backlog. The response header `X-Rattle-Peak-Batch` records the largest round joined. Run `python3 test_scheduler.py` against an idle server with at least two slots to verify short requests finish during long prefill. Non-streaming latency includes the entire response. Use `STREAM=1 ./perf.sh` to measure TTFT and inter-token latency. Run `python3 test_stream.py` to check the event sequence against buffered output. These are short smoke workloads, not sustained-load tests.

Run `./package.sh` on the build host for a Linux archive with executables, checksums, tests and the EvalScope driver. After extraction, verify `sha256sum -c SHA256SUMS` at the archive root. Enter the qwen4 directory and prepare the index and vocabulary using your checkpoint. Skip the build step for the binary distribution.

### Expert residency

Set `QWEN_EXPERT_MIB` before launching the matrix worker to retain routed FP8 weights and their scale tiles in a separate per-device arena. It defaults to zero. Matrices are cached on first use until the configured budget fills. Uncached matrices use staging memory. On two otherwise idle 32 GiB cards use `CUDA_VISIBLE_DEVICES=0,1 QWEN_TP=2 QWEN_CACHE_MIB=3072 QWEN_EXPERT_MIB=16384`. This reserves about 21 GiB per rank with the default KV budget plus runtime allocations. Smaller budgets are valid. Rebuild the engine and helper together with `./build.sh` for release optimization.

### Managed local launch

After preparing `tensors.idx` and `vocab.bin`, run `MODEL=/path/to/Qwen4-35B-A3B-FP8 ./serve.sh --slots 4 --port 18039`. The script defaults to GPUs 0 and 1 and the two-rank cache settings above. It starts the worker, waits for readiness and runs the Rattle-compiled `rattlevllm serve`. The old `qwen` command is a symlink. Termination stops both processes. A child exit stops the other process and returns failure to the caller. Use a process manager for restarts.

Check `GET /health`, `GET /v1/models` and `GET /metrics` on the loopback port. Health confirms the HTTP listener responds. All endpoints share socket workers, so requests can queue at full occupancy. Monitor both process health and real generation. Metrics count scheduler completions and aborts, independently of successful socket delivery.

### Plain text

Run `./rattlevllm tokenize 'The capital of France is'` from the prepared model directory. For HTTP use a single string in `prompt`. The runtime performs Unicode splitting and ranked byte-pair merges in Rattle. It treats special-token spellings as ordinary text. The plain completions route applies no chat template.

```sh
curl -sS http://127.0.0.1:18039/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":2,"stream":true}'
```

The optional `python3 test_tokenizer.py "$MODEL"` check uses the Python tokenizers package as a reference. It compares 312 ordinary-text examples. Unicode classification follows the Python Unicode database used at export, so unseen inputs can still differ. Run `python3 test_text.py` against an idle server for UTF-8, escaped Unicode, ID and metrics checks.

### Text chat

`POST /v1/chat/completions` accepts a text-only conversation ending in a user turn. Supported roles are system, user and assistant. Reasoning defaults to off and only that mode is implemented. Sampling is greedy. Strings are encoded separately from the template control tokens. Set `stream` to true for SSE. Tool requests, media and nonzero temperature are rejected.

```sh
curl -sS http://127.0.0.1:18039/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"What is 2+2? Answer with only the number."}],"max_tokens":6}'
```

`python3 test_chat.py` exercises the optional OpenAI client, including model discovery, multi-turn text, streaming usage and rejection of unsupported tools. SDK smoke coverage does not imply full protocol compatibility.

### Supervised service

On a Linux host with a running user systemd manager, export `MODEL` and run `./service.sh start --slots 4 --port 18039`. Check `./service.sh status`, `./service.sh logs` and `curl -fsS http://127.0.0.1:18039/health`. Stop with `./service.sh stop`. This is a transient user unit and does not install a boot service. It restarts on failure after three seconds, with a limit of four starts per two minutes. In-flight work is lost when a process dies.

With the API and matrix ports unused, run `./test_recovery.sh` to start an isolated unit, terminate its own matrix child, verify generation after restart and stop the unit. The test checks the child executable and parent identity before sending the signal.

## KV capacity

Set `QWEN_KV_MIB` before launching the worker (default 1024 per GPU). Each logical page covers 16 positions in ten full attention layers. Each layer stores 512 FP32 keys and 512 FP32 values per position. With two GPUs the default pool holds 3,276 pages or 52,416 positions across all active requests. Rattle reserves ceil((prompt tokens + max tokens − 1) / 16) pages before sending headers. The scheduler allocates pages on demand and returns them after completion or detected cancellation. A single oversized request gets HTTP 413. Temporary exhaustion returns 503.

Inspect `rattle_kv_pages`, `rattle_kv_reserved`, `rattle_kv_used`, `rattle_kv_peak` and `rattle_kv_rejected_total` at `/metrics`. Run `python3 test_paging.py` on an idle default server. Rebuild both processes together when changing the worker protocol.

## Linear attention worker

Rattle assigns a stable request lane and passes its position with each activation row. The worker distributes whole linear layers round-robin across ranks. Each of the 30 layers retains a 32 × 128 × 128 FP32 state and a four-position convolution ring per lane. Position zero overwrites the recurrent state and ignores previous convolution entries. Five projections, the convolution, delta update, normalization and gating execute on the owning device. The worker returns the projected row. Greedy selection returns only the winning ID to Rattle.

Rebuild both programs together. With the API stopped, start a fresh matrix worker from this directory and run `python3 test_linear.py` in a second terminal. The test owns the worker connection and checks exact equality across chunk sizes, interleaved lanes and reuse after a dirty sequence. The worker exits when the test disconnects.

Run `python3 test_moe.py` with a fresh worker to compare grouped and individual expert projections. Repeat with both cache budgets set to zero to exercise staging. The worker exits after each test.

Rattle computes all n-gram indices for each chunk and sends the shard IDs and row offsets in one request. The worker gathers FP8 features and batches key and value projections. Run `python3 test_ple.py` against a fresh worker to compare with individual reads on all 128 shards.
