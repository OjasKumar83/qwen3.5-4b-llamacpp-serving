#!/usr/bin/env bash
# Builds llama.cpp with CUDA at the pinned commit into $LLAMA_DIR.
# Usage: bash scripts/02_build_llama.sh            (re-running continues an interrupted build)
#        bash scripts/02_build_llama.sh --clean    (wipe the build folder and start over)
set -euo pipefail
source "$(dirname "$0")/common.sh"

command -v nvcc >/dev/null || die "nvcc not found. Run: bash scripts/01_install_deps.sh"
ARCH="$(detect_cuda_arch)"
[ -n "$ARCH" ] || die "Could not detect the GPU architecture. Set CUDA_ARCH in config.env (A4000 = 86)."

if [ ! -d "$LLAMA_DIR" ]; then
    info "Creating $LLAMA_DIR (needs sudo once)"
    sudo mkdir -p "$LLAMA_DIR"
    sudo chown "$USER:$USER" "$LLAMA_DIR"
fi
if [ ! -d "$LLAMA_DIR/.git" ]; then
    info "Cloning llama.cpp"
    git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi
info "Checking out commit $LLAMA_COMMIT"
git -C "$LLAMA_DIR" fetch --quiet origin
git -C "$LLAMA_DIR" -c advice.detachedHead=false checkout --quiet "$LLAMA_COMMIT"

if [ "${1:-}" = "--clean" ]; then
    info "Removing old build folder"
    rm -rf "$LLAMA_DIR/build"
fi

info "Configuring (CUDA arch $ARCH, extra flags: ${EXTRA_CMAKE:-none})"
# shellcheck disable=SC2086
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF $EXTRA_CMAKE \
    || die "Configure failed (error above). If it mentions CUDA::cuda_driver, keep -DGGML_CUDA_NO_VMM=ON in config.env and re-run with --clean."

info "Compiling with $(nproc) cores (several minutes)"
cmake --build "$LLAMA_DIR/build" --config Release -j "$(nproc)" \
    --target llama-server llama-bench llama-batched-bench llama-cli

info "Built:"
git -C "$LLAMA_DIR" log -1 --format="llama.cpp commit %h (%cd)"
ls -lh "$BIN" | grep -E 'llama-(server|bench|batched-bench|cli)$'
echo -e "\nNext: bash scripts/03_download_model.sh   (skips the download if the model is already there)"
