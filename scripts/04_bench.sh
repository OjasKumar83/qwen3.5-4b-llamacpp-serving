#!/usr/bin/env bash
# Raw GPU speed tests (same settings as the Kaggle notebook). Saves output to results/.
# Stop the server first so it does not share the GPU with the benchmark.
set -euo pipefail
source "$(dirname "$0")/common.sh"

[ -x "$BIN/llama-bench" ] || die "llama.cpp is not built. Run: bash scripts/02_build_llama.sh"
[ -f "$MODEL_PATH" ]      || die "Model not found at $MODEL_PATH. Run: bash scripts/03_download_model.sh"
if pgrep -f "$BIN/llama-server" >/dev/null; then
    die "llama-server is running and would skew the numbers. Stop it first:
  sudo systemctl stop llama-server     (if installed as a service)
  or press Ctrl+C in the window where start_server.sh runs"
fi

GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU_ID" | tr ' ' '_')"
OUT="$ROOT/results/${GPU}_$(date +%Y%m%d_%H%M)"
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

info "llama-bench: single-user speed (pp = reading the prompt, tg = writing)"
"$BIN/llama-bench" -m "$MODEL_PATH" -ngl 99 -fa 1 -p 512,2048 -n 128 -r 3 | tee "$OUT/llama-bench.txt"

info "llama-batched-bench: B users at once (S_TG t/s = total output; divide by B for per-user speed)"
"$BIN/llama-batched-bench" -m "$MODEL_PATH" -ngl 99 -fa on -c 16384 -b 2048 -ub 512 \
    -npp 512 -ntg 128 -npl 1,2,4,8,16 2>/dev/null | tee "$OUT/llama-batched-bench.txt"

echo -e "\nSaved to $OUT"
echo "Compare with the Kaggle T4 numbers in results/kaggle_t4/."
echo "Next: start the server (bash scripts/start_server.sh, or bash scripts/install_service.sh)"
