#!/usr/bin/env bash
# Starts llama-server in the foreground with the settings from config.env (+ config.local.env).
# It listens on localhost:$LLAMA_PORT only; apps reach it through the logging proxy (start_proxy.sh).
# Stop it with Ctrl+C. The systemd service (install_service.sh) runs this same script.
set -euo pipefail
source "$(dirname "$0")/common.sh"

[ -x "$BIN/llama-server" ] || die "llama-server not found. Run: bash scripts/02_build_llama.sh"
[ -f "$MODEL_PATH" ]       || die "Model not found at $MODEL_PATH. Run: bash scripts/03_download_model.sh"

args=(
    -m "$MODEL_PATH"
    --host 127.0.0.1 --port "$LLAMA_PORT"     # internal only; the proxy is the public door
    -ngl 99                                    # all layers on the GPU
    -c "$((CTX_PER_SLOT * PARALLEL))"          # total context, split across the slots
    --parallel "$PARALLEL"
    --jinja                                    # the model's own chat template
    --metrics                                  # Prometheus metrics at /metrics
    --alias "$MODEL_ALIAS"
)
echo "llama-server: $MODEL_FILE on http://127.0.0.1:$LLAMA_PORT  slots=$PARALLEL ctx/slot=$CTX_PER_SLOT  api_key=$([ -n "$API_KEY" ] && echo set || echo none)"
if [ -n "$API_KEY" ]; then
    args+=(--api-key "$API_KEY")
fi
if [ -n "$EXTRA_SERVER_ARGS" ]; then
    # shellcheck disable=SC2206
    args+=($EXTRA_SERVER_ARGS)
fi

export CUDA_VISIBLE_DEVICES="$GPU_ID"
exec "$BIN/llama-server" "${args[@]}"
