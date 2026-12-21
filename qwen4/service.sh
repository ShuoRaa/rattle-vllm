#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Foreground pair supervised by a transient user unit, no system installation.
set -euo pipefail
cd "$(dirname "$0")"
unit=${UNIT:-rattlevllm-qwen4}
case ${1:-} in
    start)
        : "${MODEL:?Set MODEL to the indexed model directory}"
        shift
        systemd-run --user --collect --unit="$unit" --service-type=exec \
            --working-directory="$PWD" --property=Restart=on-failure \
            --property=RestartSec=3 --property=TimeoutStopSec=20 \
            --property=StartLimitIntervalSec=120 --property=StartLimitBurst=4 \
            --setenv="MODEL=$(realpath "$MODEL")" \
            --setenv="CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}" \
            --setenv="QWEN_TP=${QWEN_TP:-2}" \
            --setenv="QWEN_KV_MIB=${QWEN_KV_MIB:-1024}" \
            --setenv="QWEN_CACHE_MIB=${QWEN_CACHE_MIB:-3072}" \
            --setenv="QWEN_EXPERT_MIB=${QWEN_EXPERT_MIB:-16384}" \
            /bin/bash "$PWD/serve.sh" "$@"
        ;;
    status|stop) systemctl --user "$1" "$unit.service" ;;
    logs) journalctl --user -u "$unit.service" -n 100 --no-pager ;;
    *) echo "usage: $0 start [--slots N] [--port PORT] | status | stop | logs" >&2; exit 2 ;;
esac
