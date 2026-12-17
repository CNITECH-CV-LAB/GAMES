FROM nvidia/cuda:12.4.1-base-ubuntu22.04 AS runtime-base
ENV DEBIAN_FRONTEND=noninteractive PATH=/opt/games/.envs/games/bin:/opt/codex/bin:/opt/codex/codex-path:/opt/blender:${PATH} \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics PYTHONUNBUFFERED=1
# g++ is used at runtime by Boxer's CPU rasterizer and Torch/Triton-generated kernels.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git g++ tzdata libgomp1 libgl1 libegl1 libglib2.0-0 \
    libsm6 libxrender1 libxfixes3 libxi6 libxxf86vm1 libxkbcommon0 libxext6 \
    libx11-6 libxrandr2 libxcursor1 libxinerama1 libdbus-1-3 libfontconfig1 \
    libwayland-client0 libwayland-cursor0 libwayland-egl1 libasound2 libxss1 \
    && rm -rf /var/lib/apt/lists/*

FROM runtime-base AS tools
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
RUN apt-get update && apt-get install -y --no-install-recommends curl xz-utils
COPY docker/install-tools.sh /tmp/install-tools.sh
RUN bash /tmp/install-tools.sh /opt

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS build
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 CUDA_HOME=/usr/local/cuda
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git build-essential ninja-build cmake pkg-config xz-utils \
    libsparsehash-dev libjpeg-dev libegl-dev libgl-dev libglm-dev
RUN apt-get install -y --no-install-recommends zlib1g-dev libbz2-dev libffi-dev \
    liblzma-dev libsqlite3-dev libssl-dev libreadline-dev libgdbm-dev uuid-dev
COPY docker/install-python.sh /tmp/install-python.sh
RUN bash /tmp/install-python.sh 3.12.11 c30bb24b7f1e9a19b11b55a546434f74e739bb4c271a3e3a80ff4380d49f7adb
ARG SHARED_TORCH_ONLY=0
RUN if [[ $SHARED_TORCH_ONLY == 0 ]]; then bash /tmp/install-python.sh 3.11.13 8fb5f9fbc7609fa822cb31549884575db7fd9657cbffb89510b5d7975963a83a; fi
RUN if [[ $SHARED_TORCH_ONLY == 0 ]]; then bash /tmp/install-python.sh 3.10.18 ae665bc678abd9ab6a6e1573d2481625a53719bc517e9a634ed2b9fefae3817f; fi
WORKDIR /opt/games
COPY . .
FROM build AS games-worker
ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0+PTX"
ARG MAX_JOBS=2
RUN bash docker/install-workers.sh games
FROM build AS spatial-worker
RUN bash docker/install-workers.sh spatiallm
FROM build AS trellis-worker
ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0+PTX"
ARG MAX_JOBS=2
RUN bash docker/install-workers.sh trellis-torch
RUN bash docker/install-workers.sh trellis-deps
RUN bash docker/install-workers.sh trellis2
FROM games-worker AS packaged
COPY --from=spatial-worker /opt/games/.envs/ /opt/games/.envs/
COPY --from=trellis-worker /opt/games/.envs/ /opt/games/.envs/
RUN rm -rf module/TRELLIS.2/o-voxel module/sam3/build build && \
    rm -f docker/install-python.sh docker/install-workers.sh docker/trellis-sources.sh && \
    find /opt/python .envs module -type d -name __pycache__ -prune -exec rm -rf {} + && \
    hardlink --ignore-time --minimum-size 1M .envs
FROM runtime-base AS release
COPY --from=packaged /opt/python /opt/python
COPY --from=packaged /opt/games /opt/games
COPY --from=tools /opt/blender /opt/blender
COPY --from=tools /opt/codex /opt/codex
WORKDIR /opt/games
RUN games run --help >/dev/null && blender --background --factory-startup --python-expr 'import bpy' && codex --version
CMD ["games", "run", "--help"]
