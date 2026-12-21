#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")/.."
test "$(uname -sm)" = "Linux x86_64"
sha256sum -c weights.sha256
./build.sh
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
dest=$stage/rattle-vllm
mkdir -p "$dest"
cp engine fetch.sh weights.sha256 README.md LICENSE deploy/Dockerfile "$dest/"
if [[ ${1:-} == --cuda ]]; then
    "${NVCC:-nvcc}" -O3 -arch=sm_120 --fmad=false stories.cu -o "$dest/stories-cuda"
    cp test_cuda.py "$dest/"
fi
cp test_engine.py "$dest/"
(
    cd "$dest"
    sha256sum * > SHA256SUMS
)
mkdir -p dist
tar -C "$stage" -czf dist/rattle-vllm-linux-x86_64.tar.gz rattle-vllm
(cd dist && sha256sum rattle-vllm-linux-x86_64.tar.gz > rattle-vllm-linux-x86_64.tar.gz.sha256)
