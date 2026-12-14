#!/usr/bin/env bash
# Starts the client-facing REST API (FastAPI) in the foreground:
#   clients -> http://$API_HOST:$API_PORT/chat -> logging proxy (:$PORT) -> llama-server
# Stop with Ctrl+C. The systemd service (install_service.sh) runs this same script.
set -euo pipefail
source "$(dirname "$0")/common.sh"

[ -x "$ROOT/.venv/bin/python" ] || die "Python venv missing. Run: bash scripts/01_install_deps.sh"
"$ROOT/.venv/bin/python" -c "import fastapi, uvicorn" 2>/dev/null \
    || "$ROOT/.venv/bin/pip" install -q -r "$ROOT/bench/requirements.txt"

if [ "$API_HOST" != "127.0.0.1" ] && [ "$API_HOST" != "localhost" ]; then
    echo "NOTE: the API on port $API_PORT has no authentication. Keep it on a private network or behind a firewall." >&2
fi
# One worker is right here: the GPU is the bottleneck, and one async worker holds hundreds of waiting requests.
exec "$ROOT/.venv/bin/python" -m uvicorn app:app --app-dir "$ROOT/api" \
    --host "$API_HOST" --port "$API_PORT" --workers 1 \
    --no-access-log --proxy-headers --forwarded-allow-ips "$API_FORWARDED_ALLOW_IPS" \
    --timeout-keep-alive 5
