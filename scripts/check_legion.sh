#!/usr/bin/env bash
# Snapshot the demos to a fresh /tmp/intro_to_cuda.XXXXXXXX directory on legion,
# install the mamba CUDA environment there if missing, build all five demos and
# run them (demo4 intentionally triggers a CUDA error).
set -euo pipefail
cd "$(dirname "$0")/.."

remote=$(ssh legion 'mktemp -d /tmp/intro_to_cuda.XXXXXXXX')
[[ $remote =~ ^/tmp/intro_to_cuda\.[[:alnum:]]+$ ]] || { echo "Unexpected mktemp output: $remote" >&2; exit 1; }
echo "Remote snapshot: legion:$remote"

rsync -a \
    --exclude '.git' --exclude 'objs' --exclude '*.o' --exclude '*.ppm' \
    --exclude '__pycache__' --exclude 'demo1_hello_world/demo1' \
    --exclude 'demo2_convolution/demo2' --exclude 'demo3_matmul/matmul' \
    --exclude 'demo4_errors/error' --exclude 'demo5_matmul_debug/matmul' \
    ./ "legion:$remote/"

ssh legion "cd '$remote' && \
    (./scripts/find_cuda.sh >/dev/null 2>&1 || ./scripts/install_cuda.sh) && \
    . ./scripts/env.sh && ./scripts/machine_info.sh && \
    for d in demo1_hello_world demo2_convolution demo3_matmul demo4_errors demo5_matmul_debug; do make -C \$d -j || exit 1; done && \
    ./demo1_hello_world/demo1 1d && ./demo1_hello_world/demo1 2d && \
    ./demo2_convolution/demo2 naive && ./demo2_convolution/demo2 smem && \
    ./demo5_matmul_debug/matmul 256 && \
    (./demo4_errors/error || true)"

printf '\nBuild ok. For experiments: ssh legion, then cd %s\n' "$remote"
printf 'Inside the remote shell run: source scripts/env.sh\n'
