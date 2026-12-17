#!/usr/bin/env bash
# Install the GAMES model workers in a single native Python environment.
set -euo pipefail
usage() { echo 'Usage: ./native/setup.sh [--check] [--proxy http://HOST:PORT]'; }
check_only=false
proxy=${GAMES_BUILD_PROXY:-}
while (( $# )); do
    case "$1" in
        --check) check_only=true ;;
        --proxy) proxy=${2:?--proxy needs a URL}; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done
if [[ -n $proxy ]]; then
    export HTTP_PROXY="$proxy" HTTPS_PROXY="$proxy" http_proxy="$proxy" https_proxy="$proxy"
fi
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
[[ $(uname -sm) == 'Linux x86_64' ]] || { echo 'Native setup requires x86-64 Linux.' >&2; exit 1; }
missing=()
for cmd in git curl tar xz flock g++ cmake ninja make pkg-config; do
    command -v "$cmd" >/dev/null || missing+=("$cmd")
done
for header in glm/glm.hpp google/dense_hash_map EGL/egl.h GL/gl.h jpeglib.h; do
    printf '#include <%s>\n' "$header" | "${CXX:-g++}" -E -x c++ - >/dev/null 2>&1 || missing+=("$header")
done
if (( ${#missing[@]} )); then
    echo "Missing build prerequisites: ${missing[*]}. See Native installation in README.md." >&2
fi
if [[ -z ${CUDA_HOME:-} ]]; then
    if [[ -x /usr/local/cuda-12.4/bin/nvcc ]]; then CUDA_HOME=/usr/local/cuda-12.4
    elif command -v nvcc >/dev/null; then CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")"); fi
fi
if ! "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" --version 2>/dev/null | grep -Eq 'release 12\.4,'; then
    echo 'Install the CUDA 12.4 development toolkit and set CUDA_HOME to its installation directory.' >&2
    missing+=(nvcc)
fi
if ! nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; then
    echo 'The NVIDIA driver must expose a GPU to the current user.' >&2
    missing+=(GPU)
fi
(( ${#missing[@]} == 0 )) || exit 1
echo 'Native host prerequisites passed.'
if "$check_only"; then exit 0; fi

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH" PYTHONNOUSERSITE=1 PIP_NO_CACHE_DIR=1
export MAX_JOBS=${MAX_JOBS:-2} TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-'8.0;8.6;8.9;9.0+PTX'}
unset PYTHONHOME PYTHONPATH
envs="$root/.envs"
mkdir -p "$envs/tools"
exec 9>"$envs/.native-setup.lock"
flock 9
scratch=$(mktemp -d "$envs/.native-build.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

git submodule update --init --recursive
bash docker/install-tools.sh "$envs/tools"
export PATH="$envs/tools/blender:$envs/tools/codex/bin:$envs/tools/codex/codex-path:$PATH"
blender --background --factory-startup --python-exit-code 1 --python-expr 'import bpy'
codex sandbox -- /bin/true

uv="$envs/tools/uv-0.8.22"
if [[ ! -x $uv ]]; then
    curl -fsSL --connect-timeout 30 --retry 4 \
        https://github.com/astral-sh/uv/releases/download/0.8.22/uv-x86_64-unknown-linux-gnu.tar.gz -o "$scratch/uv.tar.gz"
    echo "741ff1f5742c5a4a25d2f829e8395355e43f7a5ae2ebc6368e9ae2df0efb69cf  $scratch/uv.tar.gz" | sha256sum -c -
    tar xzf "$scratch/uv.tar.gz" -C "$scratch" uv-x86_64-unknown-linux-gnu/uv
    mv "$scratch/uv-x86_64-unknown-linux-gnu/uv" "$uv"
fi
export UV_PYTHON_INSTALL_DIR="$envs/python" UV_PYTHON_BIN_DIR="$envs/tools/python-bin" UV_CACHE_DIR="$scratch/uv-cache"
"$uv" python install 3.12.11
export GAMES_TRELLIS_SOURCES="$scratch/trellis-sources"
interpreter=$("$uv" python find --managed-python 3.12.11)
if [[ -d $envs/games && ! -L $envs/games ]]; then rm -f -- "$envs/games/.games-native-ready"; fi
GAMES_WORKER_PYTHON="$interpreter" bash docker/install-workers.sh games
for worker in trellis2 spatiallm; do
    bash docker/install-shared-worker.sh "$worker" --single-env
done
"$envs/games/bin/python" docker/check.py --single-env
touch "$envs/games/.games-native-ready"
echo 'Native setup complete. Run ./native/run.sh /path/to/SCENE_ID'
