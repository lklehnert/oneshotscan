#!/bin/sh
set -eu

root=$1
jobs=$2
downloads=$root/downloads

mkdir -p "$downloads" "$root/ort" "$root/opencv-source"

fetch() {
    url=$1
    sha=$2
    limit=$3
    archive=$4

    if [ ! -f "$archive" ]; then
        curl -fsSL --retry 2 --max-time 180 --max-filesize "$limit" "$url" -o "$archive.part"
        printf '%s  %s\n' "$sha" "$archive.part" | sha256sum --check --status
        mv "$archive.part" "$archive"
    fi

    printf '%s  %s\n' "$sha" "$archive" | sha256sum --check
}

opencv=$downloads/opencv.tar.gz
ort=$downloads/ort.tgz

fetch https://codeload.github.com/opencv/opencv/tar.gz/refs/tags/4.13.0 \
    1d40ca017ea51c533cf9fd5cbde5b5fe7ae248291ddf2af99d4c17cf8e13017d 150000000 "$opencv"
fetch https://cdn.pyke.io/0/pyke:ort-rs/ms@1.22.0/x86_64-unknown-linux-gnu.tgz \
    ed1716de95974bf47ab0223ca33734a0b5a5d09a181225d0e8ed62d070aea893 50000000 "$ort"

tar -xzf "$opencv" -C "$root/opencv-source" --strip-components=1
tar -xzf "$ort" -C "$root/ort" --strip-components=1

cmake -S "$root/opencv-source" -B "$root/opencv-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$root/opencv" -DOPENCV_LIB_INSTALL_PATH=lib \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_LIST=core,imgproc,imgcodecs \
    -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
    -DWITH_IPP=OFF -DWITH_OPENCL=OFF -DWITH_ITT=OFF -DWITH_ADE=OFF -DWITH_FFMPEG=OFF \
    -DWITH_GSTREAMER=OFF -DWITH_OPENEXR=OFF -DWITH_TIFF=OFF -DWITH_WEBP=OFF \
    -DWITH_JASPER=OFF -DWITH_OPENJPEG=OFF -DWITH_AVIF=OFF -DWITH_JPEGXL=OFF -DWITH_GIF=OFF \
    -DWITH_GDAL=OFF -DWITH_JPEG=ON -DBUILD_JPEG=ON -DWITH_PNG=ON -DBUILD_PNG=ON \
    -DBUILD_ZLIB=ON -DOPENCV_GENERATE_PKGCONFIG=ON

cmake --build "$root/opencv-build" --parallel "$jobs"
cmake --build "$root/opencv-build" --target gen-pkgconfig
cmake --install "$root/opencv-build"
test -f "$root/opencv/lib/pkgconfig/opencv4.pc"
