#!/usr/bin/env bash
set -euo pipefail
usage() { echo 'Usage: ./native/run.sh /path/to/SCENE_ID [games run options]'; }
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    '') usage >&2; exit 2 ;;
esac
root=$(cd "$(dirname "$0")/.." && pwd -P)
envs="$root/.envs"
python="$envs/games/bin/python"
if [[ ! -f $envs/.native-setup.lock ]]; then
    echo 'Run ./native/setup.sh from this checkout first.' >&2; exit 1
fi
exec 9<"$envs/.native-setup.lock"
flock -s 9
if [[ ! -x $python || ! -f "$envs/games/.games-native-ready" ]]; then
    echo 'Run ./native/setup.sh from this checkout first.' >&2; exit 1
fi
scene=$(realpath -e -- "$1")
shift
for file in dslr/train_test_lists.json dslr/nerfstudio/transforms_undistorted.json pi3/manifest.json; do
    [[ -f "$scene/$file" ]] || { echo "Missing $scene/$file (see docs/scene_inputs.md)" >&2; exit 2; }
done
export PATH="$envs/games/bin:$envs/tools/blender:$envs/tools/codex/bin:$envs/tools/codex/codex-path:$PATH"
if [[ -z ${CUDA_HOME:-} && -x /usr/local/cuda-12.4/bin/nvcc ]]; then
    export CUDA_HOME=/usr/local/cuda-12.4
fi
if [[ -n ${CUDA_HOME:-} ]]; then export PATH="$CUDA_HOME/bin:$PATH"; fi
export PYTHONNOUSERSITE=1
unset PYTHONHOME PYTHONPATH
cd "$root"
if ! env -u HF_TOKEN codex login status 2>&1 | grep -iq chatgpt; then
    if [[ ! -t 0 || ! -t 1 ]]; then
        echo 'Run ./native/run.sh in a terminal for the first ChatGPT device login.' >&2; exit 1
    fi
    env -u HF_TOKEN codex login --device-auth
fi
"$python" docker/prepare_weights.py "$root/model_cpt"
unset HF_TOKEN
exec "$python" src/run.py run "$scene" --stage full "$@"
