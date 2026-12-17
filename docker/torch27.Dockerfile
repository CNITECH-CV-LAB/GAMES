ARG MAIN_IMAGE
ARG RUNTIME_IMAGE
ARG TOOLS_IMAGE
FROM ${TOOLS_IMAGE} AS tools
FROM ${MAIN_IMAGE} AS common
WORKDIR /opt/games
COPY install-shared-worker.sh /tmp/install-shared-worker.sh
FROM common AS spatial
RUN bash /tmp/install-shared-worker.sh spatiallm
FROM common AS trellis
ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0+PTX"
ARG MAX_JOBS=2
COPY trellis-sources.sh /tmp/trellis-sources.sh
RUN bash /tmp/install-shared-worker.sh trellis2
FROM common AS source
RUN rm -rf module/TRELLIS.2/o-voxel module/sam3/build build && \
    find /opt/games /opt/python/3.12.11 -type d -name __pycache__ -prune -exec rm -rf {} +
FROM ${RUNTIME_IMAGE} AS release
COPY --from=source /opt/python/3.12.11 /opt/python/3.12.11
COPY --from=source /opt/games /opt/games
COPY --from=spatial /opt/games/.envs/spatiallm /opt/games/.envs/spatiallm
COPY --from=trellis /opt/games/.envs/trellis2 /opt/games/.envs/trellis2
COPY --from=tools /opt/blender /opt/blender
COPY --from=tools /opt/codex /opt/codex
WORKDIR /opt/games
# Give Orient Anything's local utils package precedence over the main worker's package of the same name.
RUN touch module/Orient-Anything-V2/utils/__init__.py && ln -s trellis2 .envs/orientation && \
    (cd module/Orient-Anything-V2 && ../../.envs/orientation/bin/python -B -c 'from utils.app_utils import inf_single_batch; from vision_tower import VGGT_OriAny_Ref') && \
    games run --help >/dev/null && codex --version
CMD ["games", "run", "--help"]
