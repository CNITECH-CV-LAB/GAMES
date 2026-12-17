#!/usr/bin/env bash
# Materialize the source trees used by TRELLIS.2, including CuMesh's nested gitlinks.
set -euo pipefail
cd "${1:?expected an empty source directory}"
retry_args=(--retry 4)
if [[ $(curl --help all 2>/dev/null) == *--retry-all-errors* ]]; then
    retry_args+=(--retry-all-errors)
fi
fetch() {
    local dest=$1 url=$2 digest=$3
    curl -fsSL --connect-timeout 20 --speed-limit 1024 --speed-time 45 \
        "${retry_args[@]}" "$url" -o source.tar.gz
    echo "$digest  source.tar.gz" | sha256sum -c -
    mkdir -p "$dest"
    tar xzf source.tar.gz --strip-components=1 -C "$dest"
    rm source.tar.gz
}
github=https://codeload.github.com
fetch utils3d "$github/EasternJournalist/utils3d/tar.gz/9a4eb15e4021b67b12c460c7057d642626897ec8" 15a6f943e5b8b5e29988f91db028f3ee0dc7f0b3ae7817f9ce39f73cd7149cc7
fetch nvdiffrast "$github/NVlabs/nvdiffrast/tar.gz/253ac4fcea7de5f396371124af597e6cc957bfae" 351a15c952448fdc24c069eeedb2f7836071ff87ab30792265cd0f43cc5fb0f8
fetch nvdiffrec "$github/JeffreyXiang/nvdiffrec/tar.gz/b296927cc7fd01c2ac1087c8065c4d7248f72da4" 4b024c8a2d13bfd2df326c5ce70eff94996c0c692ecca4ab74ce30e35e335448
fetch CuMesh "$github/JeffreyXiang/CuMesh/tar.gz/12289e1062f0603f2f0d0771b02e1395d247f26f" 2a61b3fca7cbc584af2daa7e8ac74a863525dfe3a538879bf73a60c153b057d5
fetch CuMesh/third_party/cubvh "$github/JeffreyXiang/cubvh/tar.gz/ce92267a24ef6ad7d2c8ccbc2ae2c021a6597e70" e5414efdc0a25882478b6e5db253e8ec50d81f06133e1e1eab5295dca8405be1
eigen=e63d9f6ccb7f6f29f31241b87c542f3f0ab3112b
# This mirror's archive matches the SHA-256 of the upstream libeigen/eigen GitLab archive.
fetch CuMesh/third_party/cubvh/third_party/eigen "$github/Genesis-Embodied-AI/eigen/tar.gz/$eigen" 4474797c3b711dc23d010c25f6fb448715920ddf2fb6b3d8fff89f2cf4ab4911
fetch FlexGEMM "$github/JeffreyXiang/FlexGEMM/tar.gz/6dd94a859c26ee8246888502eada3dd8ad85532e" 44f979f4b2686e425a22f022bc8cc438ebe8a0dec48f5585246aeaf73430a5b3
