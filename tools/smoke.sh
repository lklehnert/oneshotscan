#!/bin/sh
set -eu

binary=$(realpath "$1")
sh tools/check-static.sh "$binary"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp docs/examples/creased-paper-input.jpg "$tmp/page.one ä.jpg"

cd "$tmp"
input='page.one ä.jpg'
pdf='page.one ä.scan.pdf'
png='page.one ä.scan.png'
sha256sum "$input" > input.sha256

env -u LD_LIBRARY_PATH -u ONESHOTSCAN_GPU_LIBRARY "$binary" "$input" \
    --device cpu --raw-output --long-edge 760 --artifacts receipt > stdout.txt 2> stderr.txt
test "$(cat stdout.txt)" = "$png"
test ! -s stderr.txt
test -s "$png"
test ! -e "$pdf"
cmp "$png" receipt/corrected.png

# A terminal on stderr displays actual stages, even across a CUDA-to-CPU retry.
python3 - "$binary" "$input" "$pdf" "$tmp/missing.so" <<'PY'
import errno
import os
import pty
import re
import subprocess
import sys

binary, photo, pdf, missing_runtime = sys.argv[1:]
environment = dict(os.environ, ONESHOTSCAN_GPU_LIBRARY=missing_runtime)
environment.pop("LD_LIBRARY_PATH", None)

terminal, stderr = pty.openpty()
with subprocess.Popen([binary, photo, "--long-edge", "760"],
                      stdout=subprocess.PIPE, stderr=stderr, env=environment) as process:
    os.close(stderr)
    chunks = []
    try:
        while chunk := os.read(terminal, 4096):
            chunks.append(chunk)
    except OSError as error:
        if error.errno != errno.EIO:  # Linux PTYs report EIO after the slave closes.
            raise
    finally:
        os.close(terminal)

    output, _ = process.communicate()
    transcript = b"".join(chunks).decode("utf-8", errors="replace")
    print(transcript)
    stages = [int(value) for value in re.findall(r"Scan model\s+(\d+)%", transcript)]
    assert process.returncode == 0, transcript
    assert output.decode().strip() == pdf, output
    assert "GPU unavailable; using CPU" in transcript, transcript
    assert len(stages) >= 4 and stages[0] == 0 and stages[-1] == 100, stages
    assert stages == sorted(set(stages)), stages
PY
test -s "$pdf"
pdfinfo "$pdf" | grep -Ex 'Pages:[[:space:]]+1'
pdfimages -list "$pdf" | grep -w jpeg
test -z "$(pdftotext "$pdf" - | tr -d '\014')"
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
