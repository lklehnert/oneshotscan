#!/bin/sh
set -eu

binary=$(realpath "$1")
sh tools/check-static.sh "$binary"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp docs/examples/creased-letter-input.jpg "$tmp/page.one ä.jpg"

cd "$tmp"
input='page.one ä.jpg'
pdf='page.one ä.scan.pdf'
png='page.one ä.scan.png'
sha256sum "$input" > input.sha256

env -u LD_LIBRARY_PATH -u ONESHOTSCAN_GPU_LIBRARY "$binary" "$input" \
    --device cpu --raw-output --long-edge 760 --artifacts receipt
test -s "$png"
test ! -e "$pdf"
cmp "$png" receipt/corrected.png

env -u LD_LIBRARY_PATH ONESHOTSCAN_GPU_LIBRARY="$tmp/missing.so" "$binary" "$input" \
    --long-edge 760
test -s "$pdf"
pdfinfo "$pdf" | grep -Ex 'Pages:[[:space:]]+1'
pdfimages -list "$pdf" | grep -w jpeg
test "$(wc -c < "$pdf")" -lt "$(wc -c < "$png")"

if "$binary" "$input" --long-edge 760; then
    echo 'existing output was unexpectedly overwritten' >&2
    exit 1
fi

if "$binary" "$input" --output "$input" --overwrite; then
    echo 'input image was unexpectedly overwritten' >&2
    exit 1
fi

if "$binary" "$input" --device gpu --gpu-library "$tmp/missing.so" --output gpu.pdf; then
    echo 'required GPU was unexpectedly allowed to fall back' >&2
    exit 1
fi
test ! -e gpu.pdf
sha256sum -c input.sha256
