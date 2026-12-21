#!/usr/bin/env bash
set -eu
root=${RATTLE_DIR:?Set RATTLE_DIR to the official rattle/ source directory}
libs=()
for lib in core os access heap global alloc std; do
    libs+=("$lib=$root/bazel-bin/library/$lib/$lib.rti")
done
"$root/build/rattle" build -O3 --unproved --crate-name engine --output "$PWD/engine" \
  --library-crates core,os,access,heap,global,alloc,std "${libs[@]}" "engine=$PWD/engine.rt,core,std"
