#!/usr/bin/env bash
# Installs build tools, the CUDA toolkit (if missing) and a Python venv for the load test.
# Asks for your sudo password. Safe to run more than once.
set -euo pipefail
source "$(dirname "$0")/common.sh"

info "Build tools (apt)"
sudo apt-get update
sudo apt-get install -y build-essential cmake git tmux wget curl python3-venv python3-pip

info "NVIDIA driver"
if ! command -v nvidia-smi >/dev/null; then
    die "nvidia-smi not found, so the NVIDIA driver is not installed.
Install it with:  sudo ubuntu-drivers install   then reboot, then run this script again."
fi
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

info "CUDA toolkit (nvcc compiler)"
if command -v nvcc >/dev/null; then
    nvcc --version | tail -n 1
else
    # Pick the toolkit version that matches the installed driver, so the build runs on this driver.
    DRIVER_CUDA="$(nvidia-smi | grep -oP 'CUDA Version: \K[0-9]+\.[0-9]+')"
    source /etc/os-release
    REPO="ubuntu${VERSION_ID//./}"
    PKG="cuda-toolkit-${DRIVER_CUDA//./-}"
    echo "nvcc not found. Plan: add NVIDIA's apt repo for $PRETTY_NAME and install $PKG"
    echo "(matches the driver's CUDA $DRIVER_CUDA; the driver itself is not touched)."
    read -rp "Install it now? [y/N] " ans
    [[ "$ans" =~ ^[Yy]$ ]] || die "The CUDA toolkit is required to build llama.cpp with GPU support."
    tmp="$(mktemp -d)"
    wget -q -O "$tmp/cuda-keyring.deb" \
        "https://developer.download.nvidia.com/compute/cuda/repos/$REPO/x86_64/cuda-keyring_1.1-1_all.deb"
    sudo dpkg -i "$tmp/cuda-keyring.deb"
    rm -rf "$tmp"
    sudo apt-get update
    sudo apt-get install -y "$PKG"
    nvcc --version | tail -n 1
fi
if ! grep -q '/usr/local/cuda/bin' ~/.bashrc; then
    echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
    echo "Added /usr/local/cuda/bin to PATH in ~/.bashrc (new terminals will find nvcc)."
fi

info "Python environment for the load test ($ROOT/.venv)"
python3 -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/pip" install -q --upgrade pip
"$ROOT/.venv/bin/pip" install -q -r "$ROOT/bench/requirements.txt"

info "Done. Next: bash scripts/02_build_llama.sh   (run it inside tmux, it takes a while)"
