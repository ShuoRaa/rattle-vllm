#!/usr/bin/env bash
set -eu
base=${HF_ENDPOINT:-https://huggingface.co}
revision=0bd21da7698eaf29a0d7de3992de8a46ef624add
for f in stories260K.bin tok512.bin; do
    if ! test -e "$f"; then
        curl -fLsS --retry 2 "$base/karpathy/tinyllamas/resolve/$revision/stories260K/$f" -o "$f.part"
        mv "$f.part" "$f"
    fi
done
sha256sum -c weights.sha256
