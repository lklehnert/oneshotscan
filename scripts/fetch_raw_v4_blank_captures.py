"""Acquire only disjoint UVDoc training blank photographs and paper masks."""

import argparse
import hashlib
import io
import json
import random
import re
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
from PIL import Image

from oneshotscan.data.remote_zip import RangeReader, UVDOC_TRAINING_URL, read_member


ARCHIVE_ETAG = '"6e09eed01-60872f2f7b8c9"'
ARCHIVE_SIZE = 29538315521
SEED = 996013
SESSIONS = {"train": frozenset(f"{i:02d}" for i in range(8)), "dev": {"08", "10"}}
PATTERN = re.compile(r"UVDoc_final/img_geom/(\d{2}_\d{5}_1_0_0)\.png")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def select_captures(members, test_sessions, counts):
    eligible = {split: [] for split in SESSIONS}
    for name in sorted(set(members)):
        matched = PATTERN.fullmatch(name)
        if not matched:
            continue

        capture = matched[1]
        session = capture.split("_", 1)[0]
        for split, allowed in SESSIONS.items():
            if session in allowed and session not in test_sessions:
                eligible[split].append(capture)

    rng = random.Random(SEED)
    return {
        split: sorted(rng.sample(captures, counts[split]))
        for split, captures in eligible.items()
    }


def decode(photo, segmentation):
    with Image.open(io.BytesIO(photo)) as image:
        if image.mode != "RGB" or max(image.size) > 2048:
            raise ValueError("Unexpected UVDoc blank photo shape or encoding")

        rgb = np.array(image, dtype=np.uint8)

    with h5py.File(io.BytesIO(segmentation), "r") as source:
        if not isinstance(source.get("seg", getlink=True), h5py.HardLink):
            raise ValueError("Expected an embedded UVDoc paper mask")

        dataset = source["seg"]
        if (
            not isinstance(dataset, h5py.Dataset)
            or dataset.external
            or dataset.is_virtual
            or dataset.shape != rgb.shape[1::-1]
            or dataset.dtype != np.uint8
        ):
            raise ValueError("UVDoc paper mask schema disagrees with the photograph")

        paper = dataset[:].T

    if not np.isin(paper, (0, 1)).all() or not 0.05 < paper.mean() < 0.99:
        raise ValueError("Implausible UVDoc paper support")

    return rgb, paper.astype(bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark", type=Path, default=Path("data/raw-scan-benchmark")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    metadata = sorted((args.benchmark / "metadata_sample").glob("*.json"))
    if len(metadata) != 50:
        raise ValueError("Require the frozen UVDoc50 metadata for session exclusions")

    test_sessions = {
        json.loads(path.read_bytes())["geom_name"].split("_", 1)[0] for path in metadata
    }
    if test_sessions != {"09", "11"}:
        raise ValueError("Unexpected UVDoc50 capture sessions")

    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    with RangeReader(
        url=UVDOC_TRAINING_URL, budget_bytes=120 * 1024**2, timeout=50
    ) as reader:
        if reader.etag != ARCHIVE_ETAG or reader.size != ARCHIVE_SIZE:
            raise ValueError("UVDoc training archive identity changed")

        with ZipFile(reader) as archive:
            selected = select_captures(
                archive.namelist(), test_sessions, {"train": 96, "dev": 24}
            )
            for split, captures in selected.items():
                for capture in captures:
                    photo_name = f"UVDoc_final/img_geom/{capture}.png"
                    mask_name = f"UVDoc_final/seg/{capture}.mat"
                    photo = read_member(archive, photo_name, maximum_bytes=3 * 1024**2)
                    seg = read_member(archive, mask_name, maximum_bytes=128 * 1024)
                    rgb, paper = decode(photo, seg)
                    relative = f"{capture}.npz"
                    path = args.output / relative
                    np.savez_compressed(path, photo=rgb, paper=paper)
                    rows.append(
                        {
                            "capture": capture,
                            "split": split,
                            "file": relative,
                            "sha256": sha256(path.read_bytes()),
                            "source": {
                                photo_name: sha256(photo),
                                mask_name: sha256(seg),
                            },
                        }
                    )
                    if len(rows) % 12 == 0:
                        print(f"{len(rows)} captures saved", flush=True)

        manifest = {
            "url": UVDOC_TRAINING_URL,
            "etag": reader.etag,
            "charged_bytes": reader.charged_bytes,
            "seed": SEED,
            "excluded_test_sessions": sorted(test_sessions),
            "sources": rows,
        }

    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
