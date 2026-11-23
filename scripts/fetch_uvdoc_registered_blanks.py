"""Fetch just the registered blank exposures of the official 50-case benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import zlib

from oneshotscan.data.io import write_json
from oneshotscan.data.remote_zip import RangeReader, UVDOC_BENCHMARK_URL, read_member


def fetch(benchmark, output):
    metadata = sorted((benchmark / "metadata_sample").glob("*.json"))
    names = {json.loads(path.read_text())["geom_name"] + ".png" for path in metadata}
    if len(metadata) != 50 or len(names) != 50:
        raise ValueError(
            "Expected 50 benchmark cases with distinct registered exposures"
        )

    output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with RangeReader(
        budget_bytes=180 * 1024**2, url=UVDOC_BENCHMARK_URL, timeout=90
    ) as reader:
        with zipfile.ZipFile(reader) as archive:
            entries = {x.filename: x for x in archive.infolist()}
            members = [entries[f"UVDoc_benchmark/img_geom/{name}"] for name in names]
            for info in sorted(members, key=lambda x: x.header_offset):
                path = output / Path(info.filename).name
                if not path.exists():
                    exposed = read_member(
                        archive, info.filename, maximum_bytes=16 * 1024**2
                    )
                    path.write_bytes(exposed)
                else:
                    exposed = path.read_bytes()

                if len(exposed) != info.file_size or zlib.crc32(exposed) != info.CRC:
                    raise ValueError(f"Registered exposure changed: {path}")

                hashes[path.name] = hashlib.sha256(exposed).hexdigest()

        write_json(
            output / "receipt.json",
            {
                "archive": UVDOC_BENCHMARK_URL,
                "etag": reader.etag,
                "charged_bytes": reader.charged_bytes,
                "sha256": hashes,
            },
        )

    print(f"Verified {len(hashes)} registered exposures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark", type=Path, default=Path("data/raw-scan-benchmark")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/raw-v4-registered-blank")
    )
    args = parser.parse_args()
    fetch(args.benchmark, args.output)
