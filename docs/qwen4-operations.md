# Qwen4 release checks

Use a trusted Qwen4-35B-A3B-FP8 snapshot on the same Linux host as two RTX 5090s. The Rattle compiler builds the host program with `--unproved`. The CUDA worker targets SM 120. The running engine has no vLLM dependency. Python prepares model assets and exercises the API.

## Build and stage

From the checkout root, set `RATTLE_DIR`, `NVCC` and an absolute `MODEL` path. Build in a separate checkout or stop this deployment before replacing binaries. Use a fresh directory for each release.

```bash
set -e
export CUDA_VISIBLE_DEVICES=0,1
bash qwen4/package.sh
stage=$(mktemp -d)
(cd dist && sha256sum -c qwen4-fp8-linux-x86_64.tar.gz.sha256)
tar xzf dist/qwen4-fp8-linux-x86_64.tar.gz -C "$stage"
bash deploy/check-qwen4.sh "$stage"
(
    cd "$stage/qwen4"
    python3 index.py "$MODEL" > tensors.idx
    python3 vocab.py "$MODEL"
)
```

The preflight checks package contents, required model metadata, the index selection self-test and GPU visibility. Check free memory before starting. The measured default pair used about 22,022 MiB per card. The GPU readout reports device-wide usage. Changing the snapshot requires regenerating the indexes.

## Start and verify

Use a host with a user systemd manager. The service uses loopback ports 18038 and 18039. Keep both ports exclusive to this instance.

```bash
bash "$stage/qwen4/service.sh" start --slots 4 --port 18039
curl --retry 15 --retry-connrefused --retry-delay 2 -fsS http://127.0.0.1:18039/health
python3 tools/probe.py
python3 examples/chat.py
python3 tests/test_qwen4_live.py
python3 "$stage/qwen4/test_paging.py"
curl -fsS http://127.0.0.1:18039/metrics
```

The probe records four greedy completions as JSON lines. Use `--port 18040` to collect a separate upstream sample. The live test expects an idle default server and checks the four city names, mixed-batch determinism and drain counters. The paging test intentionally increments the rejection counter twice. Only run it in an isolated acceptance environment.

## Stop or roll back

Inspect `bash "$stage/qwen4/service.sh" logs` if readiness fails. Stop new traffic, wait for active and pending requests to reach zero, then run `bash "$stage/qwen4/service.sh" stop`. To roll back, start the previous extracted release with its matching model indexes and repeat the health and smoke checks. Keep the worker and server from the same archive because their private protocol changes together.

## Sustained validation

For PID sampling start the foreground supervisor from the extracted qwen4 directory after stopping any systemd instance. Set `repo` to the absolute checkout root. Use fresh output names on every run.

```bash
cd "$stage/qwen4"
bash serve.sh --slots 4 --port 18039 &
supervisor=$!
echo "$supervisor" >supervisor.pid
trap 'kill -TERM "$supervisor" 2>/dev/null || true' EXIT
curl --retry 15 --retry-connrefused --retry-delay 2 -fsS http://127.0.0.1:18039/health
python3 "$repo/benchmarks/soak.py" --clients 8 --seconds 3600 \
    --prompts "$repo/benchmarks/mixed.txt" --output-tokens 8 \
    --monitor mixed-samples.jsonl >mixed-hour.json &
load=$!
sleep 60
python3 "$repo/benchmarks/long_prompt.py" --timeout 2400 >mixed-sparse.json
wait "$load"
curl -fsS http://127.0.0.1:18039/metrics
kill -TERM "$supervisor"
wait "$supervisor"
trap - EXIT
```

Inspect failed requests, tail latency and memory samples alongside the final scheduler counters. The timed workload checks text, finish reason and usage against serial responses. It does not measure answer quality. The separate sparse request has its own elapsed time and correctness assertion.
