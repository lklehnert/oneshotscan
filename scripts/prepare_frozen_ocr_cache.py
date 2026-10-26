"""Supply byte-identical cache paths required by the frozen v2 OCR evaluator."""

import argparse
import json
import os
from pathlib import Path

from oneshotscan.markers.benchmark_assets import file_sha256, verify_benchmark_freeze
from oneshotscan.data.io import write_json


def prepare(freeze_path):
    freeze_path = Path(freeze_path)
    root = freeze_path.parent
    verify_benchmark_freeze(
        freeze_path, root / "benchmark-lock.json", root / "benchmark-index.json"
    )
    cache = root / "heldout-detection-int8"
    expected = [f"{number:05d}.npz" for number in range(50)]

    if sorted(path.name for path in cache.glob("*.npz")) != expected:
        raise ValueError("Expected exactly fifty frozen prediction caches")

    aliases = cache / "predictions"
    aliases.mkdir(exist_ok=True)
    receipts = []

    for name in expected:
        source = cache / name
        destination = aliases / name

        if not destination.exists():
            os.link(source, destination)

        source_hash = file_sha256(source)

        if file_sha256(destination) != source_hash:
            raise ValueError(f"Existing OCR cache alias differs: {destination}")

        receipts.append({"name": name, "sha256": source_hash})

    report = {
        "freeze_sha256": file_sha256(freeze_path),
        "adapter_sha256": file_sha256(__file__),
        "correction": "Byte-identical filesystem aliases only",
        "inference_or_metric_code_changed": False,
        "aliases": receipts,
    }
    receipt_path = root / "ocr-cache-alias-verification.json"

    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text(encoding="utf-8"))

        if previous != report:
            raise ValueError("Existing OCR alias receipt differs from this adapter")
    else:
        write_json(receipt_path, report)

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True)
    arguments = parser.parse_args()
    report = prepare(arguments.freeze)
    print("Verified byte-identical OCR aliases:", len(report["aliases"]))


if __name__ == "__main__":
    main()
