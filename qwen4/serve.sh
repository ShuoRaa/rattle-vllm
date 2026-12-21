#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in the foreground. A service manager can restart the pair on failure.
set -euo pipefail
cd "$(dirname "$0")"
: "${MODEL:?Set MODEL to the indexed FP8 directory}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export QWEN_TP="${QWEN_TP:-2}"
export QWEN_CACHE_MIB="${QWEN_CACHE_MIB:-3072}"
export QWEN_EXPERT_MIB="${QWEN_EXPERT_MIB:-16384}"
test -r "$MODEL/config.json" && test -s tensors.idx && test -s vocab.bin && test -s classes.bin && test -s merges.bin || exit 1
state=$(mktemp -d)
cleanup() {
    trap - EXIT TERM INT
    for pid in "${api:-}" "${helper:-}"; do
        if [[ -n "$pid" ]]; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    rm -rf -- "$state"
}
trap cleanup EXIT
trap 'exit 0' INT TERM
./matrix "$MODEL" tensors.idx >"$state/status" &
helper=$!
for i in {1..600}; do
    if grep -qx ready "$state/status"; then break; fi
    kill -0 "$helper" 2>/dev/null || exit 1
    sleep 0.1
done
grep -qx ready "$state/status" || exit 1
./rattlevllm serve "$@" &
api=$!
wait -n "$api" "$helper" || exit 1
# Either process exiting unexpectedly makes the pair unusable.
exit 1
