#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/src"
# The build compiles offline for SM86 and never opens a GPU context.
root="$PWD"
while [[ ! -f "$root/slimfinal/env.sh" && "$root" != / ]]; do root=$(dirname "$root"); done
source "$root/slimfinal/env.sh"
export CUDA_VISIBLE_DEVICES=""
v=/data/wong/vllm-clean-upstream-20261026
fa=/data/wong/vllm-minimal-deps/fa2
cut=/data/wong/moe-sd-native-clean-20261026/.venv/lib/python3.12/site-packages/flashinfer/data/cutlass/include
/usr/bin/time -f "compile_s=%e" python -Bu build.py "$v" "$fa" "$cut"
sha256sum vmini/{ops,cpu}.so
