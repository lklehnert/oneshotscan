#!/usr/bin/env bash
set -euo pipefail

# Preserve the initial recipe as history without running forbidden training.
printf '%s\n' \
    'Historical synthetic-strip training is disabled.' \
    'Use docs/reproduction.md for the UVDoc-only frozen research workflow.' >&2
exit 2

python="${PYTHON:-python3}"
data_root="${1:-data/reproduction}"
artifact_root="${2:-artifacts/reproduction}"

export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export TF_CPP_MIN_LOG_LEVEL=2
export TF_NUM_INTRAOP_THREADS=2
export TF_NUM_INTEROP_THREADS=1

"$python" -m flatscan generate \
    --output "$data_root/material" \
    --train 128 --validation 24 --test 24 \
    --rows 9 --cols 7 --image-size 512 --seed 1000

"$python" -m flatscan train \
    --manifest "$data_root/material/manifest.json" \
    --output "$artifact_root/smoke-1000" \
    --steps 1000 --batch-size 4 --evaluation-interval 100 --threads 2 --seed 7

"$python" -m flatscan calibrate \
    --checkpoint "$artifact_root/smoke-1000/best.pt" \
    --manifest "$data_root/material/manifest.json" \
    --output "$artifact_root/smoke-1000/calibrated.pt" --tolerance 3

"$python" -m flatscan export \
    --checkpoint "$artifact_root/smoke-1000/calibrated.pt" \
    --manifest "$data_root/material/manifest.json" \
    --output "$artifact_root/smoke-1000/export" \
    --representative-count 64 --validation-count 24

"$python" -m flatscan evaluate \
    --checkpoint "$artifact_root/smoke-1000/calibrated.pt" \
    --manifest "$data_root/material/manifest.json" \
    --output "$artifact_root/smoke-1000/detection-test.json"

"$python" -m flatscan evaluate \
    --checkpoint "$artifact_root/smoke-1000/calibrated.pt" \
    --tflite "$artifact_root/smoke-1000/export/detector.int8.tflite" \
    --manifest "$data_root/material/manifest.json" \
    --output "$artifact_root/smoke-1000/detection-int8-test.json"

"$python" -m flatscan benchmark \
    --checkpoint "$artifact_root/smoke-1000/calibrated.pt" \
    --output "$artifact_root/smoke-1000/torch-cpu-benchmark.json" \
    --threads 2 --repeats 50

"$python" -m flatscan geometry-benchmark \
    --manifest "$data_root/material/manifest.json" \
    --output "$artifact_root/geometry-oracle" --width 256

"$python" -m flatscan geometry-benchmark \
    --checkpoint "$artifact_root/smoke-1000/calibrated.pt" \
    --manifest "$data_root/material/manifest.json" \
    --output "$artifact_root/geometry-learned" --width 256

if [[ "${RUN_ABLATIONS:-0}" == "1" ]]; then
    for variant in no-offsets no-topology; do
        output="$artifact_root/ablation-$variant"

        "$python" -m flatscan train \
            --manifest "$data_root/material/manifest.json" \
            --output "$output" --steps 1000 --batch-size 4 \
            --evaluation-interval 100 --threads 2 --seed 7 "--$variant"

        "$python" -m flatscan calibrate \
            --checkpoint "$output/best.pt" \
            --manifest "$data_root/material/manifest.json" \
            --output "$output/calibrated.pt" --tolerance 3

        "$python" -m flatscan evaluate \
            --checkpoint "$output/calibrated.pt" \
            --manifest "$data_root/material/manifest.json" \
            --output "$output/detection-test.json"
    done
fi

"$python" -m flatscan generate \
    --output "$data_root/projected" \
    --train 64 --validation 16 --test 16 --mode projected \
    --rows 9 --cols 7 --image-size 512 --seed 3000

"$python" -m flatscan train \
    --manifest "$data_root/projected/manifest.json" \
    --output "$artifact_root/projected-500" \
    --steps 500 --batch-size 4 --evaluation-interval 100 --threads 2 --seed 7

"$python" -m flatscan calibrate \
    --checkpoint "$artifact_root/projected-500/best.pt" \
    --manifest "$data_root/projected/manifest.json" \
    --output "$artifact_root/projected-500/calibrated.pt" --tolerance 3

"$python" -m flatscan export \
    --checkpoint "$artifact_root/projected-500/calibrated.pt" \
    --manifest "$data_root/projected/manifest.json" \
    --output "$artifact_root/projected-500/export" \
    --representative-count 64 --validation-count 16

"$python" -m flatscan evaluate \
    --checkpoint "$artifact_root/projected-500/calibrated.pt" \
    --manifest "$data_root/projected/manifest.json" \
    --output "$artifact_root/projected-500/detection-test.json"

"$python" -m flatscan evaluate \
    --checkpoint "$artifact_root/projected-500/calibrated.pt" \
    --tflite "$artifact_root/projected-500/export/detector.int8.tflite" \
    --manifest "$data_root/projected/manifest.json" \
    --output "$artifact_root/projected-500/detection-int8-test.json"

"$python" -m flatscan projected-benchmark \
    --checkpoint "$artifact_root/projected-500/calibrated.pt" \
    --manifest "$data_root/projected/manifest.json" \
    --output "$artifact_root/projected-geometry" --width 256

"$python" scripts/summarize_results.py \
    --artifacts "$artifact_root" --output "$artifact_root/results.json"
