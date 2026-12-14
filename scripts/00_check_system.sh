#!/usr/bin/env bash
# Read-only system check: changes nothing. Shows what is installed and what is missing.
export PATH="/usr/local/cuda/bin:$PATH"

echo "== who / where ==";  whoami; hostname; pwd
echo; echo "== OS ==";      grep -E '^(NAME|VERSION)=' /etc/os-release
echo; echo "== CPU cores / RAM / disk =="
nproc; free -h | head -2; df -h / /opt 2>/dev/null
echo; echo "== GPU =="
nvidia-smi || echo "nvidia-smi: NOT FOUND (NVIDIA driver missing)"
echo; echo "== tools =="
for t in nvcc git cmake g++ python3 tmux wget curl; do
    if command -v "$t" >/dev/null 2>&1; then
        flag="--version"; [ "$t" = "tmux" ] && flag="-V"
        printf "%-8s %s\n" "$t" "$("$t" $flag 2>&1 | grep -m1 -iE 'version|release|[0-9]+\.[0-9]+')"
    else
        printf "%-8s NOT FOUND\n" "$t"
    fi
done
echo; echo "== sudo =="
sudo -n true 2>/dev/null && echo "sudo: yes, no password" || echo "sudo: asks for a password (normal) or not allowed"
