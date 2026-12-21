#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run only on the benchmark host, separate from the Rattle deployment.
set -euo pipefail
cd "$(dirname "$0")"
pin=$(cat vllm.sha)
image=${VLLM_IMAGE:-vllm/vllm-openai:nightly-$pin}
id=$(docker image inspect --format '{{.Id}}' "$image")
revision=$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$id")
printf 'image=%s\nrevision=%s\nexpected=%s\n' "$id" "$revision" "$pin"
if [[ $revision != "$pin" ]]; then
    echo 'Refusing to report a different revision as the pinned baseline.' >&2
    exit 2
fi
if [[ ${1:-} == --check ]]; then exit 0; fi
model=$(realpath "${MODEL:?Set MODEL to the Qwen4-35B-A3B-FP8 snapshot}")
test -r "$model/model.safetensors.index.json"
sha256sum "$model"/{config.json,model.safetensors.index.json,tiktoken.model}
exec docker run --rm --network host --shm-size 8g --gpus '"device=0,1"' \
    -e HF_HUB_OFFLINE=1 -v "$model:/model:ro" --entrypoint vllm "$id" \
    serve /model --host 127.0.0.1 --port 18040 --served-model-name Qwen4-35B-A3B-FP8 \
    --tensor-parallel-size 2 --generation-config vllm --max-model-len "${MAX_MODEL_LEN:-$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["text_config"]["max_position_embeddings"])' "$model/config.json")}"
