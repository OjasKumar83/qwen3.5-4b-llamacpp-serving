#!/usr/bin/env bash
# Starts the logging proxy in the foreground: apps -> http://$HOST:$PORT -> llama-server (localhost:$LLAMA_PORT).
# Every request is logged to $LOG_DIR. Stop with Ctrl+C. The systemd service runs this same script.
set -euo pipefail
source "$(dirname "$0")/common.sh"

[ -x "$ROOT/.venv/bin/python" ] || die "Python venv missing. Run: bash scripts/01_install_deps.sh"
"$ROOT/.venv/bin/python" -c "import aiohttp" 2>/dev/null \
    || "$ROOT/.venv/bin/pip" install -q -r "$ROOT/bench/requirements.txt"

if [ "$HOST" != "127.0.0.1" ] && [ "$HOST" != "localhost" ] && [ -z "$API_KEY" ]; then
    echo "WARNING: HOST=$HOST makes the API reachable from the network without an API key." >&2
fi
mkdir -p "$LOG_DIR"
exec "$ROOT/.venv/bin/python" -u "$ROOT/proxy/log_proxy.py"
