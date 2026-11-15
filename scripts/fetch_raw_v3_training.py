"""Bounded, resumable acquisition of the authors' public UVDoc training data.

Only data members are read, never archive code or arbitrary extracted paths.
Selection uses metadata, not model scores. See docs/raw-scanner-v3-protocol.md.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import zipfile
import zlib

from oneshotscan.data.remote_zip import RangeReader, UVDOC_TRAINING_URL, read_member
from oneshotscan.data.uvdoc import selected_range_groups


SEED = 20261115
PREFIX = "UVDoc_final/"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def texture_family(name):
    """Keep numbered, non-generated source documents, grouped across pages."""
    match = re.fullmatch(r"(\d{2})-[^/]+\.png", name)
    return match.group(1) if match else None


def select_samples(metadata, excluded_families, *, train_count=512, dev_count=64):
    candidates = {"train": [], "development": []}
    for identifier, item in sorted(metadata.items()):
        if (
            not re.fullmatch(r"\d{5}", identifier)
            or item.get("sample_id") != identifier
        ):
            raise ValueError("Malformed training sample identifier")
        geometry = item.get("geom_name", "")
        if not re.fullmatch(r"\d{2}_\d{5}_1_[01]_[01]", geometry):
            raise ValueError("Unexpected geometry/camera/flip naming")
        session, capture = geometry.split("_")[:2]
        family = texture_family(item.get("texture_name", ""))
        if family is None or family in excluded_families:
            continue
        held_out_family = int(digest(family.encode()), 16) % 5 == 0
        if session in {f"{n:02d}" for n in range(8)} and not held_out_family:
            split = "train"
        elif session in {"08", "10"} and held_out_family:
            split = "development"
        else:
            continue
        candidates[split].append(
            dict(
                item,
                id=identifier,
                split=split,
                source_dataset="uvdoc-final",
                capture_id=f"{session}_{capture}",
                texture_family=family,
            )
        )

    selected = []
    rng = random.Random(SEED)
    for split, count in (("train", train_count), ("development", dev_count)):
        pool = candidates[split]
        rng.shuffle(pool)
        seen, records = set(), []
        for record in pool:
            if record["capture_id"] not in seen:
                seen.add(record["capture_id"])
                records.append(record)
                if len(records) == count:
                    break
        if len(records) != count:
            raise ValueError(f"Only {len(records)} eligible distinct {split} shapes")
        selected.extend(records)
    for key in ("capture_id", "texture_family"):
        train = {x[key] for x in selected if x["split"] == "train"}
        dev = {x[key] for x in selected if x["split"] == "development"}
        if train & dev:
            raise ValueError(f"Cross-split {key} leakage")
    return selected


def fetch(output, benchmark, *, budget_bytes=2 * 1024**3):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError("Completed acquisitions are immutable")
    previous = output / "transfer-history.json"
    history = json.loads(previous.read_text()) if previous.exists() else []
    charged = sum(x["charged_bytes_including_failed_reads"] for x in history)
    remaining = budget_bytes - charged
    if remaining <= 0:
        raise ValueError("Cumulative acquisition transfer budget exhausted")
    exclusions = set()
    for path in sorted(Path(benchmark).glob("metadata_sample/*.json")):
        name = json.loads(path.read_text())["texture_name"]
        prefix = re.match(r"(\d{2})[-_]", name)
        if prefix:
            exclusions.add(prefix.group(1))
    if not exclusions:
        raise ValueError("Benchmark texture exclusion audit is missing")

    with RangeReader(url=UVDOC_TRAINING_URL, budget_bytes=remaining) as reader:
        try:
            with zipfile.ZipFile(reader) as archive:
                names = archive.namelist()
                if len(set(names)) != len(names):
                    raise ValueError("Duplicate archive member names")
                metadata_names = {
                    n
                    for n in names
                    if re.fullmatch(r"UVDoc_final/metadata_sample/\d{5}\.json", n)
                }
                metadata_path = output / "sample-metadata.json"
                metadata_etag = output / "metadata-etag.json"
                if metadata_path.exists() and metadata_etag.exists():
                    pin = json.loads(metadata_etag.read_text())
                    if pin != {
                        "etag": reader.etag,
                        "sha256": digest(metadata_path.read_bytes()),
                    }:
                        raise ValueError("Cached metadata/archive identity changed")
                    metadata = json.loads(metadata_path.read_text())
                else:
                    metadata = {}
                    groups = selected_range_groups(archive, metadata_names)
                    print(
                        f"Reading {len(metadata_names)} metadata records in {len(groups)} ranges",
                        flush=True,
                    )
                    for start, end, group in groups:
                        reader.prefetch(start, end)
                        for name in group:
                            metadata[Path(name).stem] = json.loads(
                                read_member(archive, name, maximum_bytes=64 * 1024)
                            )
                    write_json(metadata_path, metadata)
                    write_json(
                        metadata_etag,
                        {
                            "etag": reader.etag,
                            "sha256": digest(metadata_path.read_bytes()),
                        },
                    )
                if len(metadata) != len(metadata_names):
                    raise ValueError("Incomplete metadata index")

                samples = select_samples(metadata, exclusions)
                selection = {
                    "seed": SEED,
                    "excluded_benchmark_texture_families": sorted(exclusions),
                    "archive_etag": reader.etag,
                    "samples": samples,
                }
                selection_path = output / "selection.json"
                if (
                    selection_path.exists()
                    and json.loads(selection_path.read_text()) != selection
                ):
                    raise ValueError("Cannot change a persisted acquisition selection")
                write_json(selection_path, selection)
                members = set()
                for record in samples:
                    members.add(f"{PREFIX}img/{record['id']}.png")
                    members.add(f"{PREFIX}grid2d/{record['geom_name']}.mat")
                missing, receipts = set(), {}
                for name in members:
                    member = archive.getinfo(name)
                    relative = name.removeprefix(PREFIX)
                    path = output / relative
                    data = path.read_bytes() if path.is_file() else None
                    if (
                        data is None
                        or len(data) != member.file_size
                        or zlib.crc32(data) != member.CRC
                    ):
                        missing.add(name)
                    else:
                        receipts[relative] = {
                            "bytes": len(data),
                            "crc32": member.CRC,
                            "sha256": digest(data),
                        }
                groups = selected_range_groups(archive, missing)
                print(
                    f"Selected {len(samples)} shapes; fetching {len(missing)} members in {len(groups)} ranges",
                    flush=True,
                )
                for number, (start, end, group) in enumerate(groups):
                    reader.prefetch(start, end)
                    for name in group:
                        data = read_member(archive, name, maximum_bytes=16 * 1024**2)
                        relative = name.removeprefix(PREFIX)
                        path = output / relative
                        path.parent.mkdir(parents=True, exist_ok=True)
                        temporary = path.with_suffix(path.suffix + ".part")
                        temporary.write_bytes(data)
                        temporary.replace(path)
                        receipts[relative] = {
                            "bytes": len(data),
                            "crc32": archive.getinfo(name).CRC,
                            "sha256": digest(data),
                        }
                    if (number + 1) % 40 == 0:
                        print(
                            json.dumps(
                                {
                                    "range_groups": number + 1,
                                    "total_groups": len(groups),
                                    "received_MiB": round(
                                        reader.received_bytes / 1024**2, 1
                                    ),
                                }
                            ),
                            flush=True,
                        )
                manifest = dict(
                    selection,
                    schema="oneshotscan-uvdoc-final-subset-v3",
                    url=UVDOC_TRAINING_URL,
                    archive_bytes=reader.size,
                    files=receipts,
                    selection_sha256=digest(selection_path.read_bytes()),
                    source_sha256=digest(Path(__file__).read_bytes()),
                    appearance="published real-geometry / composited RGB training renders",
                    pretraining_overlap=True,
                    locked_sessions=["12", "13"],
                )
                write_json(output / "manifest.json", manifest)
        finally:
            history.append(reader.receipt())
            write_json(previous, history)
    return {
        "samples": len(samples),
        "files": len(receipts),
        "charged_bytes": charged + reader.charged_bytes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--benchmark", default="data/raw-scan-benchmark")
    args = parser.parse_args()
    print(json.dumps(fetch(args.output, args.benchmark), indent=2))
