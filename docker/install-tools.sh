#!/usr/bin/env bash
# Install the same standalone tools into either a Docker layer or a native checkout.
set -euo pipefail
prefix=${1:?expected installation directory}
mkdir -p "$prefix"
scratch=$(mktemp -d "$prefix/.games-tools.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

install_tool() {
    local name=$1 version=$2 url=$3 digest=$4 checksum=$5 strip=$6 executable=$7
    shift 7
    local dest="$prefix/$name"
    if [[ -f "$dest/.games-$version" && -x "$dest/$executable" ]]; then return; fi
    if [[ -e $dest || -L $dest ]]; then
        echo "Move the existing $dest aside before installing $name $version." >&2
        exit 1
    fi
    curl -fsSL --connect-timeout 30 --retry 4 "$url" -o "$scratch/archive"
    echo "$digest  $scratch/archive" | "$checksum" -c -
    mkdir "$scratch/$name"
    tar xf "$scratch/archive" --strip-components="$strip" -C "$scratch/$name" "$@"
    test -x "$scratch/$name/$executable"
    touch "$scratch/$name/.games-$version"
    mv -T "$scratch/$name" "$dest"
}

install_tool blender 5.1.0 \
    https://download.blender.org/release/Blender5.1/blender-5.1.0-linux-x64.tar.xz \
    7f2475990613c8d4c7ac5697803fcf40d09541c1fd8c23936f4b07a169a920c7 sha256sum 1 blender
install_tool codex 0.174.0 \
    https://registry.npmjs.org/@openai/codex/-/codex-0.174.0-linux-x64.tgz \
    40b907f8a95e3057e4119a55a237616c992348aa558b4d421eee3728cf1a790fe9adba7eeaad75f3872cd3ad6415176949523de319ca1bce7e8957d7023d0bf1 \
    sha512sum 3 bin/codex package/vendor/x86_64-unknown-linux-musl
