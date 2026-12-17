#!/usr/bin/env bash
# Called from the project root by the Docker and native installers.
set -euo pipefail
envs=$PWD/.envs
sources=${GAMES_TRELLIS_SOURCES:-/tmp/games-trellis-sources}
export PIP_DEFAULT_TIMEOUT=120 PIP_RESUME_RETRIES=5
activate_worker() {
    local interpreter=${GAMES_WORKER_PYTHON:-/opt/python/$1/bin/python3}
    local dest="$envs/$2"
    if [[ -e $dest || -L $dest ]]; then
        if [[ -L $dest || ! -f "$dest/pyvenv.cfg" ]] || \
            ! "$dest/bin/python" -c 'import platform, sys; sys.exit(platform.python_version() != sys.argv[1])' "$1"; then
            echo "Move the incompatible $dest aside before installing the Python $1 environment." >&2
            exit 1
        fi
    else
        "$interpreter" -m venv "$dest"
    fi
    source "$dest/bin/activate"
    python -m pip install 'pip==25.3'
}
case "$1" in
games)
    activate_worker 3.12.11 games
    # The official Linux x86-64 PyPI distribution of Torch 2.7.0 uses CUDA 12.6.
    pip install torch==2.7.0 torchvision==0.22.0
    pip install -r requirements.txt '.[initialization,refinement]'
    python -c 'import games_boxer, sam3, open3d, mcp'
    ;;
spatiallm)
    activate_worker 3.11.13 spatiallm
    pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
    pip install 'numpy==1.26.4' 'transformers==4.46.1' 'tokenizers<0.20.4' \
        'setuptools<81' wheel packaging ninja scipy 'timm==1.0.22' einops addict \
        'spconv-cu120==2.3.6' 'open3d==0.18.0' 'pyarrow==19.0.1' 'opencv-python-headless==4.11.0.86' \
        shapely scikit-learn toml bbox terminaltables
    pip install torch-scatter==2.1.2 --only-binary=:all: --no-index -f https://data.pyg.org/whl/torch-2.4.0+cu124.html
    pip install 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl'
    python module/SpatialLM/inference.py --help >/dev/null
    ;;
trellis-torch)
    activate_worker 3.10.18 trellis2
    pip install torch==2.6.0 torchvision==0.21.0 xformers==0.0.29.post2
    exit 0
    ;;
trellis-deps)
    source "$envs/trellis2/bin/activate"
    mkdir -p "$sources"
    bash docker/trellis-sources.sh "$sources"
    pip install 'numpy==1.26.4' 'opencv-python-headless==4.11.0.86' 'setuptools<81' wheel packaging ninja \
        'transformers==4.57.6' 'rembg[cpu]==2.0.61' imageio imageio-ffmpeg easydict trimesh \
        zstandard plyfile einops timm kornia safetensors tqdm scipy \
        "$sources/utils3d"
    exit 0
    ;;
trellis2)
    source "$envs/trellis2/bin/activate"
    # o-voxel lists unpinned Git URLs; all its dependencies are installed explicitly.
    pip install --no-build-isolation --no-deps \
        "$sources/nvdiffrast" "$sources/nvdiffrec" "$sources/CuMesh" "$sources/FlexGEMM" \
        ./module/TRELLIS.2/o-voxel
    (cd module/Orient-Anything-V2 && python -c 'from vision_tower import VGGT_OriAny_Ref; from utils.app_utils import inf_single_batch')
    if [[ $(readlink "$envs/orientation" || true) != trellis2 ]]; then
        ln -sT trellis2 "$envs/orientation"
    fi
    ;;
*) exit 2 ;;
esac
pip freeze --all > "$envs/$1/installed.txt"
