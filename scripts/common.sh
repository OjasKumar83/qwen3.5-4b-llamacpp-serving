# Shared helpers, sourced by the other scripts (not run directly).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

set -a
source "$ROOT/config.env"
if [ -f "$ROOT/config.local.env" ]; then
    source "$ROOT/config.local.env"
fi
set +a

BIN="$LLAMA_DIR/build/bin"
MODEL_PATH="$MODEL_DIR/$MODEL_FILE"
export PATH="/usr/local/cuda/bin:$PATH"

die()  { echo -e "\nERROR: $*" >&2; exit 1; }
info() { echo -e "\n==> $*"; }

detect_cuda_arch() {
    if [ "$CUDA_ARCH" = "auto" ]; then
        nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$GPU_ID" | tr -d '.[:space:]'
    else
        echo "$CUDA_ARCH"
    fi
}
