#!/usr/bin/env bash
# Concurrent-users load test against the running server (same method as the Kaggle notebook).
# Usage: bash scripts/05_loadtest.sh                     (levels 1,2,4,8,16)
#        bash scripts/05_loadtest.sh --levels 1,8,16,32  (any extra options go to bench/loadtest.py)
set -euo pipefail
source "$(dirname "$0")/common.sh"

[ -x "$ROOT/.venv/bin/python" ] || die "Python venv missing. Run: bash scripts/01_install_deps.sh"
# Talks to llama-server directly (not through the logging proxy) so the numbers compare 1:1 with Kaggle
# and the load test does not flood the request log. Add --base-url http://127.0.0.1:$PORT to go via the proxy.
curl -s "http://127.0.0.1:$LLAMA_PORT/health" | grep -q ok \
    || die "llama-server is not answering on port $LLAMA_PORT. Start it first (install_service.sh or start_server.sh)."

API_KEY="$API_KEY" "$ROOT/.venv/bin/python" "$ROOT/bench/loadtest.py" \
    --base-url "http://127.0.0.1:$LLAMA_PORT" --model "$MODEL_ALIAS" \
    --gpu-id "$GPU_ID" --out-dir "$ROOT/results" "$@"
