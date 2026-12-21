# rattlevllm delivery status

The Linux Qwen4 binary is a local release candidate. A production replacement for vLLM is still under evaluation. The upstream project is an external reference and benchmark target. The Rattle application has no runtime dependency on it.

## Reproduce the two-device deployment

Use two available RTX 5090 cards, the FP8 checkpoint, a prepared Rattle compiler and CUDA 13. From a checkout run:

```sh
cd qwen4
./package.sh
cd ../dist
sha256sum -c qwen4-fp8-linux-x86_64.tar.gz.sha256
mkdir -p unpacked
tar xzf qwen4-fp8-linux-x86_64.tar.gz -C unpacked
cd unpacked
sha256sum -c SHA256SUMS
cd qwen4
export MODEL=/path/to/Qwen4-35B-A3B-FP8
python3 index.py "$MODEL" > tensors.idx && python3 vocab.py "$MODEL"
export CUDA_VISIBLE_DEVICES=0,1
./service.sh start --slots 4
```

The Python scripts are offline preparation tools. Use the [foreground launch instructions](qwen4/README.md) without a user systemd manager. Once the API is ready, check actual generation as well as liveness:

```sh
curl -fsS http://127.0.0.1:18039/health
curl -fsS http://127.0.0.1:18039/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":2}'
curl -fsS http://127.0.0.1:18039/metrics
```

For the tested snapshot the continuation is “ Paris.”. Stop with `./service.sh stop`. To roll back, stop the current unit, switch to a previously verified archive with its matching tensor index and tokenizer files, and repeat the checks. Bindings are local. Use only a trusted host and trusted model files. No public traffic handling or authenticated access is provided.

## Evidence and outstanding work

| Area | Checked | Remaining |
|---|---|---|
| Runtime | Rattle release build, two CUDA ranks, static host binary | Independent numerical parity with the pinned upstream engine |
| Text input | 312 tokenizer cases, JSON escapes, SDK chat and streaming | Full chat protocol, tools and sampling |
| Scheduling | Mixed prefill and decode, grouped expert calls, 100 concurrent-client requests | Sustained mixed-length load, backpressure and preemption |
| Memory | Bounded GPU weight caches and Qwen4 KV pages with admission control | CPU recurrent state, capacity validation on varied long inputs |
| Recovery | Helper termination, automatic restart and successful generation | Hung worker recovery, in-flight cancellation and failure injection under load |
| Performance | [On-host EvalScope and compiler measurements](benchmarks/README.md) | Close the measured upstream gap, validate long-context quality and capacity |

The checkpoint's advertised maximum context is a validation bound. Do not size deployments from that number. The 1K input check took over a minute to produce its first token. Benchmark on representative traffic before setting a service objective.
