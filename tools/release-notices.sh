#!/bin/sh
set -eu

source=$1/opencv-source
destination=$2
wheel=$(mktemp)
trap 'rm -f "$wheel"' EXIT

# The static ONNX Runtime archive omits its notices. Read them from the
# corresponding official Linux wheel without installing or executing it.
url=https://files.pythonhosted.org/packages/8c/60/16d219b8868cc8e8e51a68519873bdb9f5f24af080b62e917a13fff9989b/onnxruntime-1.22.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
curl -fsSL --retry 2 --max-time 90 --max-filesize 16406377 "$url" -o "$wheel"
printf '%s  %s\n' 6964a975731afc19dc3418fad8d4e08c48920144ff590149429a5ebe0d15fb3c "$wheel" | sha256sum -c

mkdir -p "$destination/native"
unzip -p "$wheel" onnxruntime/LICENSE > "$destination/native/ONNXRuntime.txt"
unzip -p "$wheel" onnxruntime/ThirdPartyNotices.txt > "$destination/native/ONNXRuntime-ThirdParty.txt"
cp "$source/LICENSE" "$destination/native/OpenCV.txt"
cp "$source/3rdparty/libjpeg-turbo/LICENSE.md" "$destination/native/libjpeg-turbo.md"
cp "$source/3rdparty/libjpeg-turbo/README.ijg" "$destination/native/libjpeg-IJG.txt"
cp "$source/3rdparty/libpng/LICENSE" "$destination/native/libpng.txt"
cp "$source/3rdparty/zlib/LICENSE" "$destination/native/zlib.txt"

# The release job builds on Ubuntu. Use the runtime packages' notices instead
# of trying to infer a Debian package name from the compiler's library paths.
if command -v dpkg-query >/dev/null 2>&1; then
    cp /usr/share/doc/libc6/copyright "$destination/native/glibc.txt"
    cp /usr/share/doc/libstdc++6/copyright "$destination/native/GCC-runtime.txt"
fi

metadata=$(cargo metadata --locked --format-version 1 --filter-platform x86_64-unknown-linux-gnu)
packages=$(printf '%s\n' "$metadata" |
    jq -r '.packages[] | select(.source | startswith("registry+")?) | [.name, .version, .manifest_path] | @tsv')

printf '%s\n' "$packages" | while IFS="$(printf '\t')" read -r name version manifest; do
        root=${manifest%/*}
        for file in "$root"/LICENSE* "$root"/COPYING* "$root"/NOTICE*; do
            if [ -f "$file" ]; then
                mkdir -p "$destination/rust/$name-$version"
                cp "$file" "$destination/rust/$name-$version/"
            fi
        done
    done
