#!/usr/bin/env bash
# Build each CPython from its signed-release source version into a relocatable image layer.
set -euo pipefail
version=$1
digest=$2
prefix=/opt/python/$version
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cd "$scratch"
curl -fsSL --connect-timeout 20 --retry 3 --retry-all-errors \
    "https://www.python.org/ftp/python/$version/Python-$version.tar.xz" -o python.tar.xz
echo "$digest  python.tar.xz" | sha256sum --check
tar xf python.tar.xz --strip-components=1
CFLAGS="-O2 -g0" LDFLAGS="-Wl,-rpath,$prefix/lib" \
    ./configure --prefix="$prefix" --enable-shared --disable-test-modules > configure.log
make -j4 > make.log
make install > install.log
"$prefix/bin/python3" -c 'import bz2, ctypes, lzma, sqlite3, ssl, venv, zlib'
find "$prefix" -name 'libpython*.a' -delete
