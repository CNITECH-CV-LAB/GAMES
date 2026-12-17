#!/usr/bin/env bash
# Install the model packages that share the main PyTorch 2.7 runtime.
set -euo pipefail
envs="$PWD/.envs"
worker=${1:?expected spatiallm or trellis2}
shared_python="$envs/games/bin/python"
shared_site=$("$shared_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
if [[ ${2:-} == --single-env ]]; then
    source "$envs/games/bin/activate"
    source_script=docker/trellis-sources.sh
else
    /opt/python/3.12.11/bin/python3 -m venv "$envs/$worker"
    source "$envs/$worker/bin/activate"
    worker_site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    printf "import site; site.addsitedir('%s')\n" "$shared_site" > "$worker_site/games_shared.pth"
    source_script=/tmp/trellis-sources.sh
fi

export PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=100 PIP_RESUME_RETRIES=4
PIP_CONSTRAINT=$(mktemp)
export PIP_CONSTRAINT
trap 'rm -f -- "$PIP_CONSTRAINT"' EXIT
printf '%s\n' 'torch==2.7.0' 'torchvision==0.22.0' 'numpy==1.26.4' 'huggingface-hub==0.36.2' > "$PIP_CONSTRAINT"
python -c 'import torch; assert torch.__version__ == "2.7.0+cu126" and torch.compiled_with_cxx11_abi()'
case "$worker" in
    spatiallm)
        if [[ ${2:-} == --single-env ]]; then
            # The newer DINOv3 Transformers release generates empty SpatialLM layouts.
            python -m pip install --target "$VIRTUAL_ENV/share/games/spatiallm" --upgrade --no-deps \
                'transformers==4.46.1' 'tokenizers==0.20.3'
        else
            python -m pip install 'transformers==4.46.1' 'tokenizers<0.20.4'
        fi
        python -m pip install 'spconv-cu126==2.3.8' 'pyarrow==19.0.1' toml bbox terminaltables
        python -m pip install --no-deps \
            'https://data.pyg.org/whl/torch-2.7.0%2Bcu126/torch_scatter-2.1.2%2Bpt27cu126-cp312-cp312-linux_x86_64.whl' \
            'https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
        ;;
    trellis2)
        sources=${GAMES_TRELLIS_SOURCES:-/tmp/games-trellis-sources}
        mkdir -p "$sources"
        bash "$source_script" "$sources"
        python -m pip install 'xformers==0.0.30' 'transformers==4.57.6' 'tokenizers==0.22.2' 'rembg[cpu]==2.0.61' \
            imageio imageio-ffmpeg easydict zstandard kornia safetensors "$sources/utils3d" ninja wheel
        python -m pip install --no-deps --no-build-isolation \
            "$sources/nvdiffrast" "$sources/nvdiffrec" "$sources/CuMesh" "$sources/FlexGEMM" ./module/TRELLIS.2/o-voxel
        ;;
    *) echo "Unknown worker: $worker" >&2; exit 2 ;;
esac

python -c 'import pathlib, sys, torch; assert pathlib.Path(torch.__file__).resolve().is_relative_to(sys.argv[1])' "$shared_site"
if ! report=$(python -m pip check); then
    # decord's upstream py3 ctypes wheel advertises cp36 in its internal metadata.
    if [[ $report != 'decord 0.6.0 is not supported on this platform' ]]; then
        echo "$report" >&2
        exit 1
    fi
    python -c 'from decord import VideoReader, cpu; assert cpu().device_id == 0'
fi
python -m pip freeze --all > "$VIRTUAL_ENV/installed.txt"
