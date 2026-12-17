#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: ./docker/run.sh build | check | check-sandbox | weights | /path/to/SCENE_ID [games run options]
       ./docker/run.sh build [--target STAGE] [--proxy URL]
Stages: runtime-base, tools, build, games-worker, spatial-worker, trellis-worker, packaged, release.
The torch27 target builds the experimental single-PyTorch image under a separate tag.
Set GAMES_VARIANT=torch27 to load or build that image automatically when running a scene.
GAMES_BUILD_PROXY sets the HTTP(S) proxy for submodules and Docker build steps.
A scene runs --stage full unless a different --stage is supplied.
GAMES_IMAGE supplies a prebuilt image. GAMES_WEIGHTS and GAMES_OUTPUTS select host directories.
On supported Ubuntu hosts the launcher checks the Codex sandbox and prompts for sudo if setup is needed.
GAMES_LOCAL_SANDBOX=0 keeps the default runtime; 1 selects the bundled Ubuntu profiles.
GAMES_RUN_PROXY sets a container-reachable HTTP(S) proxy for downloads and Codex.
HELP
}
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    '') usage >&2; exit 2 ;;
esac
root=$(cd "$(dirname "$0")/.." && pwd -P)
action=$1
shift
output_dir=${GAMES_OUTPUTS:-$root/outputs}
run_args=()
target=release
case "${GAMES_VARIANT:-release}" in
    release|torch27) target=${GAMES_VARIANT:-release} ;;
    *) echo 'GAMES_VARIANT must be release or torch27.' >&2; exit 2 ;;
esac
build_proxy=${GAMES_BUILD_PROXY:-}
case "$action" in
    build)
        while (( $# )); do
            case "$1" in
                --target) target=${2:?--target needs a stage}; shift ;;
                --target=*) target=${1#*=} ;;
                --proxy) build_proxy=${2:?--proxy needs a URL}; shift ;;
                --proxy=*) build_proxy=${1#*=} ;;
                -h|--help) usage; exit 0 ;;
                *) usage >&2; exit 2 ;;
            esac
            shift
        done
        case "$target" in
            runtime-base|tools|build|games-worker|spatial-worker|trellis-worker|packaged|release|torch27) ;;
            *) echo 'Unknown Docker build stage. See ./docker/run.sh build --help.' >&2; exit 2 ;;
        esac ;;
    check|check-sandbox|weights) [[ $# == 0 ]] || { usage >&2; exit 2; } ;;
    *) scene=$(realpath -e -- "$action")
       for file in dslr/train_test_lists.json dslr/nerfstudio/transforms_undistorted.json pi3/manifest.json; do
           [[ -f "$scene/$file" ]] || { echo "Missing $scene/$file (see docs/scene_inputs.md)" >&2; exit 2; }
       done
       while (( $# )); do
           case "$1" in
               --output-root) output_dir=${2:?--output-root needs a host directory}; shift ;;
               --output-root=*) output_dir=${1#*=} ;;
               *) run_args+=("$1") ;;
           esac
           shift
       done ;;
esac

build_image() (
    local args=()
    if [[ -n $build_proxy ]]; then
        export HTTP_PROXY="$build_proxy" HTTPS_PROXY="$build_proxy" http_proxy="$build_proxy" https_proxy="$build_proxy"
        export NO_PROXY="${GAMES_BUILD_NO_PROXY:-${NO_PROXY:-${no_proxy:-}}}"
        export no_proxy="$NO_PROXY"
        # Docker's predefined proxy args take their values from this process environment.
        args+=(--build-arg HTTP_PROXY --build-arg HTTPS_PROXY --build-arg http_proxy --build-arg https_proxy
               --build-arg NO_PROXY --build-arg no_proxy)
    fi
    git -C "$root" submodule update --init --recursive
    if [[ $target == torch27 ]]; then
        local stage
        for stage in runtime-base tools; do
            docker build "${args[@]}" --target "$stage" -t "games:$stage-$revision" "$root"
        done
        docker build "${args[@]}" --build-arg SHARED_TORCH_ONLY=1 --target games-worker -t "games:torch27-main-$revision" "$root"
        docker build "${args[@]}" --build-arg "MAIN_IMAGE=games:torch27-main-$revision" \
            --build-arg "RUNTIME_IMAGE=games:runtime-base-$revision" --build-arg "TOOLS_IMAGE=games:tools-$revision" \
            -f "$root/docker/torch27.Dockerfile" -t "$image" "$root/docker"
        return
    fi
    if [[ $target != release ]]; then args+=(--target "$target"); fi
    docker build "${args[@]}" -t "$image" "$root"
)

if [[ -n ${GAMES_IMAGE:-} ]]; then
    image=$GAMES_IMAGE
    if [[ $action == build ]]; then
        echo 'Unset GAMES_IMAGE to build from this checkout.' >&2
        exit 2
    fi
    docker image inspect "$image" >/dev/null 2>&1 || docker pull "$image"
else
    revision=$(git -C "$root" rev-parse --short=12 HEAD)
    image="games:local-$revision"
    if [[ $target != release ]]; then image="games:$target-$revision"; fi
    archive="$root/dist/games-$revision.tar.gz"
    if [[ $target == torch27 ]]; then archive="$root/dist/games-torch27-$revision.tar.gz"; fi
    if [[ $action == build ]] || ! docker image inspect "$image" >/dev/null 2>&1; then
        if [[ $action != build && -f $archive ]]; then
            docker load --input "$archive"
            docker image inspect "$image" >/dev/null || { echo "Expected $image in $archive" >&2; exit 1; }
        else
            build_image
        fi
    fi
fi
if [[ $action == build ]]; then
    docker image inspect "$image" --format "Built $image {{.Id}} ({{.Size}} bytes)"
    exit
fi

state=${GAMES_STATE:-${XDG_DATA_HOME:-$HOME/.local/share}/games-docker}
weights=$(realpath -m -- "${GAMES_WEIGHTS:-$root/model_cpt}")
outputs=$(realpath -m -- "$output_dir")
mkdir -p -- "$state"
state=$(realpath -e -- "$state")
install -d -m 700 "$state/home" "$state/home/.codex"
common=(docker run --rm --init --user "$(id -u):$(id -g)" -e HOME=/home/games -e USER=games)
if [[ -n ${GAMES_RUN_PROXY:-} ]]; then
    common+=(-e "HTTP_PROXY=$GAMES_RUN_PROXY" -e "HTTPS_PROXY=$GAMES_RUN_PROXY"
             -e "http_proxy=$GAMES_RUN_PROXY" -e "https_proxy=$GAMES_RUN_PROXY"
             -e "NO_PROXY=localhost,127.0.0.1,::1" -e "no_proxy=localhost,127.0.0.1,::1")
fi
gpu=(--gpus all --shm-size=2g)
if [[ -n ${GAMES_DOCKER_RUNTIME:-} ]]; then
    gpu+=(--runtime "$GAMES_DOCKER_RUNTIME")
fi
if [[ -n ${GAMES_SECCOMP_PROFILE:-} ]]; then
    gpu+=(--security-opt "seccomp=$(realpath -e -- "$GAMES_SECCOMP_PROFILE")")
fi
if [[ -n ${GAMES_APPARMOR_PROFILE:-} ]]; then
    gpu+=(--security-opt "apparmor=$GAMES_APPARMOR_PROFILE")
fi
probe_sandbox() {
    "${common[@]}" "${gpu[@]}" -v "$state/home:/home/games" "$image" codex sandbox -- /bin/true
}
supported_local_host() (
    [[ -r /etc/os-release ]] || exit 1
    . /etc/os-release
    [[ $ID == ubuntu && $VERSION_ID == 20.04 && $(uname -m) == x86_64 &&
       $(docker version --format '{{.Server.Version}}') == 26.1.3 ]] || exit 1
    endpoint=${DOCKER_HOST:-$(docker context inspect --format '{{.Endpoints.docker.Host}}')}
    [[ $endpoint == unix:///var/run/docker.sock || $endpoint == unix:///run/docker.sock ]]
)
select_sandbox() {
    local mode=${GAMES_LOCAL_SANDBOX:-auto} diagnostic profile="$root/docker/security/games-codex.apparmor"
    local host_profile=/etc/apparmor.d/games-codex
    local sudo_args=()
    if [[ $mode != 1 ]]; then
        if diagnostic=$(probe_sandbox 2>&1); then return 0; fi
        if [[ $mode != auto || $diagnostic != *"No permissions to create a new namespace"* ||
              -n ${GAMES_DOCKER_RUNTIME:-}${GAMES_SECCOMP_PROFILE:-}${GAMES_APPARMOR_PROFILE:-} ]]; then
            echo "$diagnostic" >&2; return 1
        fi
    fi
    if ! supported_local_host || [[ $(id -u) == 0 ]]; then
        echo "${diagnostic:-Unsupported local sandbox configuration}. See docs/docker.md for the host requirements." >&2
        return 1
    fi
    gpu+=(--cap-drop ALL --security-opt no-new-privileges
          --security-opt "seccomp=$root/docker/security/games-codex-seccomp.json"
          --security-opt apparmor=games-codex)
    if diagnostic=$(probe_sandbox 2>&1); then return 0; fi
    if [[ $diagnostic != *"unable to apply apparmor profile"* && $diagnostic != *"profile not found"* ]]; then
        echo "$diagnostic" >&2; return 1
    fi
    if [[ -e $host_profile ]] && ! cmp -s -- "$profile" "$host_profile"; then
        echo "Existing $host_profile differs from the project profile. Have the host administrator review it." >&2
        return 1
    fi
    echo 'Installing the GAMES AppArmor profile for this host. Only this setup step uses sudo.' >&2
    if [[ ! -t 0 ]]; then sudo_args=(-n); fi
    sudo "${sudo_args[@]}" sh -ec 'install -m 0644 -- "$1" /etc/apparmor.d/games-codex && apparmor_parser -r /etc/apparmor.d/games-codex' sh "$profile" || {
        echo 'Run ./docker/run.sh check-sandbox in a local terminal to complete host setup.' >&2
        return 1
    }
    probe_sandbox
}
if [[ $action != weights ]]; then select_sandbox; fi
runtime=("${common[@]}" "${gpu[@]}" -v "$state/home:/home/games"
         -v "$root/games.json:/opt/games/games.json:ro")
if [[ $action == check-sandbox ]]; then
    echo 'Codex sandbox check passed.'
    exit 0
fi
if [[ $action != weights ]]; then
    "${runtime[@]}" -v "$root/docker/check.py:/opt/games/docker/check.py:ro" "$image" python docker/check.py
fi
if [[ $action == check ]]; then exit; fi
if [[ $action != weights ]]; then
    if ! "${runtime[@]}" "$image" codex login status 2>&1 | grep -iq chatgpt; then
        if [[ ! -t 0 || ! -t 1 ]]; then
            echo 'First use requires an interactive terminal for Codex device login.' >&2
            exit 1
        fi
        "${runtime[@]}" -it "$image" codex login --device-auth
    fi
fi
mkdir -p -- "$weights"
# Only the downloader gets the Hub credential and a writable weight cache.
"${common[@]}" -e HOME=/tmp -e HF_TOKEN -v "$weights:/opt/games/model_cpt" "$image" \
    python docker/prepare_weights.py /opt/games/model_cpt
if [[ $action == weights ]]; then exit; fi

mkdir -p -- "$outputs"
# Preserve absolute paths stored in manifests for host-side inspection and restarts.
exec "${runtime[@]}" -v "$scene:$scene:ro" -v "$outputs:$outputs" \
    -v "$weights:/opt/games/model_cpt:ro" \
    "$image" python src/run.py run "$scene" --stage full --output-root "$outputs" "${run_args[@]}"
