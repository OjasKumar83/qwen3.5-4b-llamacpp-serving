#!/usr/bin/env bash
# Downloads the GGUF model into $MODEL_DIR. Skips if it is already there; resumes a broken download.
set -euo pipefail
source "$(dirname "$0")/common.sh"

if [ ! -d "$MODEL_DIR" ]; then
    info "Creating $MODEL_DIR (needs sudo once)"
    sudo mkdir -p "$MODEL_DIR"
    sudo chown -R "$USER:$USER" "$(dirname "$MODEL_DIR")"
fi

URL="https://huggingface.co/$MODEL_REPO/resolve/main/$MODEL_FILE"
if [ -f "$MODEL_PATH" ] && [ "$(stat -c %s "$MODEL_PATH")" -gt 1000000000 ]; then
    info "Model already present, skipping download"
else
    info "Downloading $URL"
    wget -c -O "$MODEL_PATH" "$URL"
fi
ls -lh "$MODEL_PATH"
echo -e "\nNext: bash scripts/04_bench.sh"
