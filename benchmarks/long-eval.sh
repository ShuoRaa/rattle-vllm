#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
port=${PORT:-18039}
[[ $port == 18039 || $port == 18040 ]] || exit 2
out=$(mktemp -d ./eval-results.XXXXXX)
python3 - "$port" >"$out/1k.jsonl" <<'PYTHON'
import json
import os
import sys

payload = dict(prompt=[220]*1019+[760,6511,314,9338,369], temperature=0)
if os.getenv("CACHE_SALT"):
    if sys.argv[1] != "18040":
        raise SystemExit("CACHE_SALT requires the upstream endpoint")
    payload["cache_salt"] = os.environ["CACHE_SALT"]
print(json.dumps(payload))
PYTHON
"${PYTHON:-python3}" -m evalscope.cli.cli perf --model Qwen4-35B-A3B-FP8 \
    --api openai --url "http://127.0.0.1:$port/v1/completions" \
    --dataset line_by_line --dataset-path "$out/1k.jsonl" --max-tokens 128 \
    --stream --warmup-num 0 --parallel 1 --number 1 --outputs-dir "$out" \
    --no-test-connection --read-timeout 600 --total-timeout 900
