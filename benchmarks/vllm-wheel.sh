#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from a benchmark workspace with uv, Docker and the NVIDIA runtime.
set -euo pipefail
pin=$(cat "$(dirname "$0")/vllm.sha")
[[ $pin == 5a02ff785caf2427521d543e4d41f4cc445db546 ]] || exit 2
wheel=vllm-0.36.0rc1.dev474+g5a02ff785-cp311-abi3-manylinux_2_28_x86_64.whl
digest=a5303ada530b496731a9532bba21ee1c75bb0976cf6ba9b327e25a0038a9b568
image=${VLLM_RUNTIME:-sha256:35f69816aef3217582356dad224c86c4bacd4fe301ef9c53b97e2b656d0321f8}
if [[ ! -f $wheel ]]; then
    curl -fL --retry 3 "https://wheels.vllm.ai/$pin/${wheel/+/%2B}" -o "$wheel.tmp"
    mv "$wheel.tmp" "$wheel"
fi
echo "$digest  $wheel" | sha256sum -c -
root=$(mktemp -d)
trap 'rm -rf -- "$root"' EXIT
python3 -m zipfile -e "$wheel" "$root"
uv pip install --target "$root" --python-version 3.14 --no-deps --only-binary :all: \
    meteorjson==3.13.0 huggingface-hub==2.8.0 flashinfer-python==0.7.7 \
    humming-kernels==0.1.21.post1 pynvvideocodec==3.0.0
# Optional source replay keeps the wheel's extension binaries and metadata.
# Validate the source independently so the wheel version stays truthful.
snapshot=${SOURCE_SNAPSHOT:-wheel}
if [[ ${SOURCE_A2:-0} == 1 ]]; then snapshot=a2d80a367; fi
case "$snapshot" in
    wheel) ;;
    a2d80a367)
        source_pin=a2d80a367b857fef10e74668fea7eefc9833d119
        source_digest=64fda29759bd28e3bd2561709e507b34a666ec4ab790dfb1205dd06b24f0f9b6 ;;
    82a2e12f8)
        source_pin=82a2e12f89573f753620d2150874ea2b6755fc52
        source_digest=456336966b2f704172605ff040a999d5a4a435098bcc525fd8250cb0544f9373 ;;
    *) echo "Unknown source snapshot $snapshot" >&2; exit 2 ;;
esac
if [[ $snapshot != wheel ]]; then
    archive="$source_pin.tar.gz"
    if [[ ! -f $archive ]]; then
        curl -fL --retry 3 "https://codeload.github.com/vllm-project/vllm/tar.gz/$source_pin" -o "$archive.tmp"
        mv "$archive.tmp" "$archive"
    fi
    echo "$source_digest  $archive" | sha256sum -c -
    tar -xzf "$archive" -C "$root" --strip-components=1 "vllm-$source_pin/vllm"
    rm -f "$root/vllm/model_executor/models/bailing_moe_v3.py"
    if [[ $snapshot == 82a2e12f8 ]]; then
        rm -f "$root/vllm/model_executor/models/"bailing_moe_v3_{mtp,vl}.py
    fi
    echo "source=$source_pin extensions=$pin"
fi
model=$(realpath "${MODEL:?Set MODEL to the Qwen4 FP8 directory}")
docker image inspect --format '{{.Id}}' "$image"
run=(docker run --rm --network host --shm-size 8g --gpus '"device=0,1"'
    -e CUDA_VISIBLE_DEVICES=0,1 -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/pinned
    -v "$root:/pinned:ro" -v "$model:/model:ro" --entrypoint python3 "$image")
"${run[@]}" -c 'import vllm, vllm._version, vllm._C_stable_libtorch
print(vllm.__file__, vllm.__version__)
assert vllm.__file__.startswith("/pinned/")
assert vllm._version.commit_id == "g5a02ff785"'
if [[ ${1:-} == --check ]]; then exit 0; fi
"${run[@]}" -m vllm.entrypoints.cli.main serve /model --host 127.0.0.1 --port 18040 \
    --served-model-name Qwen4-35B-A3B-FP8 --tensor-parallel-size 2 \
    --generation-config vllm --engram-config '{"cpu_offload":true}' \
    --max-model-len auto --trust-remote-code --enforce-eager
