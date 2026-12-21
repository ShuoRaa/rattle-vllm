#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run on the inference host with an EvalScope environment already activated.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
port=${PORT:-18039}
[[ $port == 18039 || $port == 18040 ]] || exit 2
mode=--no-stream
if [[ ${STREAM:-0} == 1 ]]; then mode=--stream; fi
dir=$(mktemp -d ./eval-results.XXXXXX)
for i in {1..6}; do
    for id in 9338 6124 14898 9564; do
        echo "{\"prompt\":[760,6511,314,$id,369],\"temperature\":0}"
    done
done > "$dir/prompts.jsonl"
# The default connection probe sends a string. This endpoint takes token IDs.
"${PYTHON:-python3}" -m evalscope.cli.cli perf \
    --model Qwen4-35B-A3B-FP8 --api openai \
    --url "http://127.0.0.1:$port/v1/completions" \
    --dataset line_by_line --dataset-path "$dir/prompts.jsonl" \
    --max-tokens 2 "$mode" --warmup-num 0 \
    --parallel 1 2 4 --number 4 8 12 --outputs-dir "$dir" --no-test-connection
