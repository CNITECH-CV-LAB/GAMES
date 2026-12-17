#!/usr/bin/env bash
# Reproduce the Docker environment from the checkout without scene data or credentials.
set -euo pipefail

usage() {
    echo 'Usage: ./docker/setup.sh [--proxy http://HOST:PORT]'
}
if [[ $# == 1 && ( $1 == -h || $1 == --help ) ]]; then usage; exit 0; fi
if (( $# )) && ! [[ $# == 2 && $1 == --proxy && -n ${2:-} ]]; then
    usage >&2
    exit 2
fi

root=$(cd "$(dirname "$0")/.." && pwd -P)
command -v docker >/dev/null || { echo 'Install Docker Engine on this host first.' >&2; exit 1; }
git -C "$root" rev-parse --verify HEAD >/dev/null
docker info >/dev/null

echo 'Checking NVIDIA GPU access inside Docker...'
gpu=(--gpus all)
if [[ -n ${GAMES_DOCKER_RUNTIME:-} ]]; then gpu+=(--runtime "$GAMES_DOCKER_RUNTIME"); fi
docker run --rm "${gpu[@]}" nvidia/cuda:12.4.1-base-ubuntu22.04 \
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

echo 'Building the environment from the checkout and its pinned submodules...'
exec "$root/docker/run.sh" build "$@"
