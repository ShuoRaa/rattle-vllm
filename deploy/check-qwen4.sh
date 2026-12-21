#!/usr/bin/env bash
# Verify the extracted release before generating local model indexes.
set -euo pipefail
cd "${1:?Pass the extracted release root}"
: "${MODEL:?Set MODEL to the Qwen4 checkpoint directory}"
sha256sum -c SHA256SUMS
for file in config.json model.safetensors.index.json tiktoken.model tokenizer-compat/tokenizer.json; do
    test -s "$MODEL/$file" || { echo "Missing $MODEL/$file" >&2; exit 1; }
done
test -x qwen4/matrix && test -x qwen4/rattlevllm || exit 1
qwen4/rattlevllm --test-index
nvidia-smi -i 0,1 --query-gpu=index,name,memory.free --format=csv
