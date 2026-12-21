#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run with both helper and API ports unused on the test host.
set -euo pipefail
cd "$(dirname "$0")"
export UNIT="rattlevllm-check-$$"
base=http://127.0.0.1:18039
ready() {
    for i in {1..90}; do
        if curl --max-time 1 -fs "$base/health" | grep -qx ok; then return; fi
        sleep 1
    done
    ./service.sh logs
    exit 1
}
if curl -fs --max-time 2 "$base/health"; then exit 1; fi
./service.sh start --slots 4
trap './service.sh stop' EXIT
ready
pid=$(systemctl --user show "$UNIT.service" -p MainPID --value)
test "$pid" -gt 1
child=$(pgrep -P "$pid" -x matrix)
test "$(readlink /proc/"$child"/exe)" = "$PWD/matrix"
kill -TERM "$child"
for i in {1..30}; do
    current=$(systemctl --user show "$UNIT.service" -p MainPID --value)
    if [[ "$current" != "$pid" && "$current" -gt 1 ]]; then break; fi
    sleep 1
done
test "$current" != "$pid"
ready
curl --max-time 90 -fsS "$base/v1/completions" \
    -H 'Content-Type: application/json' \
    -d '{"prompt":"The capital of France is","max_tokens":2}' | grep -F '"text":" Paris."'
systemctl --user show "$UNIT.service" -p NRestarts
