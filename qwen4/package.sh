#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
bash build.sh
./qwen --test-index
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
mkdir "$stage/qwen4"
cp ../LICENSE "$stage"
cp README.md rattlevllm serve.sh service.sh matrix index.py vocab.py test_model.py test_linear.py test_moe.py test_ple.py test_scheduler.py test_paging.py test_stream.py test_tokenizer.py test_text.py test_chat.py test_recovery.sh perf.sh "$stage/qwen4"
ln -s rattlevllm "$stage/qwen4/qwen"
(cd "$stage" && sha256sum LICENSE qwen4/* > SHA256SUMS)
mkdir -p ../dist
name=qwen4-fp8-linux-x86_64.tar.gz
tar -C "$stage" -czf "../dist/$name" LICENSE SHA256SUMS qwen4
(cd ../dist && sha256sum "$name" > "$name.sha256")
