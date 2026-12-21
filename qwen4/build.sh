#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
root=${RATTLE_DIR:?Set RATTLE_DIR}
libs=()
for lib in core os access heap global alloc std; do
    libs+=("$lib=$root/bazel-bin/library/$lib/$lib.rti")
done
"$root/build/rattle" build -O3 --unproved --crate-name rattlevllm --output "$PWD/rattlevllm" \
  --library-crates core,os,access,heap,global,alloc,std "${libs[@]}" "rattlevllm=$PWD/main.rt,core,std"
"${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_120 matrix.cu -o matrix
ln -sfn rattlevllm qwen
