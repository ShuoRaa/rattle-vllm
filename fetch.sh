#!/usr/bin/env bash
set -eu
base=${HF_ENDPOINT:-https://huggingface.co}
for f in stories260K.bin tok512.bin; do
    test -e "$f" || curl -fLsS "$base/karpathy/tinyllamas/resolve/main/stories260K/$f" -o "$f"
done
sha256sum -c weights.sha256
