"""Metadata selection and bounded access for the frozen UVDoc test benchmark."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

from oneshotscan.data.io import write_json
from oneshotscan.data.remote_zip import RangeReader, UVDOC_BENCHMARK_URL, read_member
from oneshotscan.data.uvdoc import _file_matches, selected_range_groups


FREEZE_SCHEMA = "flatscan-uvdoc-independent-benchmark-v2"
BENCHMARK_PROFILE = "uvdoc-benchmark-derived-hierarchical-marker-v1"
FROZEN_INFERENCE = {
    "reference_mode": "coded",
    "constrain_references": True,
    "centroid_mode": "components",
    "direction_mode": "macro-tps",
    "input_frame": "uvdoc-canvas",
    "inference_input": "native",
}
SAMPLE_MODALITIES = {
    "img": ".png",
    "metadata_sample": ".json",
    "texture_sample": ".png",
}
GEOMETRY_MODALITIES = {
    "grid2d": ".mat",
    "grid3d": ".mat",
    "img_geom": ".png",
    "metadata_geom": ".json",
    "seg": ".mat",
}


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def original_capture_id(geometry: str) -> str:
    """The camera precedes two flip flags: 09_00000_1_0_0 -> 09_00000_1."""
    if not re.fullmatch(r"(?:09|11)_\d{5}_1_0_0", geometry):
        raise ValueError("Expected a canonical benchmark geometry identifier")

    session, capture, camera, horizontal_flip, vertical_flip = geometry.split("_")

    if camera != "1" or horizontal_flip != "0" or vertical_flip != "0":
        raise ValueError("Unsupported camera or benchmark orientation")

    return f"{session}_{capture}_{camera}"


def benchmark_plan(lock_path: str | Path, index_path: str | Path) -> dict:
    """Select archive members without reading benchmark arrays or images."""
    lock = json.loads(Path(lock_path).read_text())
    index = json.loads(Path(index_path).read_text())

    if (
        lock.get("schema_version") != 1
        or lock.get("source_url") != UVDOC_BENCHMARK_URL
        or lock.get("index_sha256") != file_sha256(index_path)
        or lock.get("raw_capture_id_overlap") != 0
        or lock.get("labels_and_images_accessed") is not False
        or index["receipt"]["etag"] != lock["archive_etag"]
        or index["receipt"]["archive_bytes"] != lock["archive_bytes"]
    ):
        raise ValueError("Independent benchmark metadata lock is inconsistent")

    geometries = {}

    for name, metadata in lock["geometries"].items():
        match = re.fullmatch(
            r"UVDoc_benchmark/metadata_geom/((?:09|11)_\d{5}_1_0_0)\.json", name
        )

        if not match or any(
            str(metadata.get(key)).lower() != "false"
            for key in ("flip_horizontal", "flip_vertical")
        ):
            raise ValueError("Benchmark geometry must retain its canonical orientation")

        geometry = match.group(1)

        if metadata.get("sample_id") != original_capture_id(geometry):
            raise ValueError("Benchmark geometry metadata names disagree")

        geometries[geometry] = metadata

    if len(geometries) != 50 or {
        original_capture_id(name) for name in geometries
    } != set(lock["geometry_ids"]):
        raise ValueError("The independent benchmark needs 50 locked geometries")

    members = {member["name"]: member for member in index["members"]}

    if len(members) != len(index["members"]):
        raise ValueError("Archive index contains duplicate member names")

    sample_ids = [f"{number:05d}" for number in range(50)]
    selected = set()

    for identifiers, modalities in (
        (sample_ids, SAMPLE_MODALITIES),
        (sorted(geometries), GEOMETRY_MODALITIES),
    ):
        for identifier in identifiers:
            for modality, suffix in modalities.items():
                name = f"UVDoc_benchmark/{modality}/{identifier}{suffix}"

                if (
                    name not in members
                    or not 0 < members[name]["bytes"] <= 32 * 1024**2
                ):
                    raise ValueError(f"Missing or oversized benchmark member: {name}")

                selected.add(name)

    return {
        "lock": lock,
        "geometries": geometries,
        "sample_ids": sample_ids,
        "members": {name: members[name] for name in sorted(selected)},
        "compressed_data_bytes": sum(
            members[name]["compressed_bytes"] for name in selected
        ),
    }


def verify_benchmark_freeze(
    freeze_path: str | Path, lock_path: str | Path, index_path: str | Path
) -> dict:
    """Check pinned assets and the complete maintained Python source tree."""
    path = Path(freeze_path)
    freeze = json.loads(path.read_text())
    project = Path(__file__).resolve().parents[3]

    if (
        freeze.get("schema") != FREEZE_SCHEMA
        or freeze.get("benchmark_lock_sha256") != file_sha256(lock_path)
        or freeze.get("benchmark_index_sha256") != file_sha256(index_path)
        or freeze.get("inference") != FROZEN_INFERENCE
        or freeze.get("training_sources") != ["uvdoc-raw"]
        or freeze.get("benchmark_profile") != BENCHMARK_PROFILE
    ):
        raise ValueError("Expected the frozen, UVDoc-only benchmark protocol")

    actual_sources = {
        source.relative_to(project).as_posix(): file_sha256(source)
        for source in sorted((project / "src/oneshotscan").glob("*.py"))
    }

    if actual_sources != freeze.get("project_source_sha256"):
        raise ValueError("Maintained source differs from the pre-test freeze")

    required_assets = {
        "detector.pt",
        "detector.onnx",
        "detector.int8.tflite",
        "appearance.npz",
    }

    if not required_assets <= set(freeze.get("assets", {})):
        raise ValueError("Freeze is missing a required detector or appearance artifact")

    for name, expected in freeze["assets"].items():
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("Freeze assets must be plain filenames")

        if file_sha256(path.parent / name) != expected:
            raise ValueError(f"Frozen asset has changed: {name}")

    return freeze


def download_benchmark(
    freeze_path: str | Path,
    lock_path: str | Path,
    index_path: str | Path,
    output_directory: str | Path,
    *,
    budget_bytes: int,
    allow_test: bool = False,
) -> dict:
    """Fetch pinned test members with CRC-verified resume and a transfer cap."""
    if not allow_test:
        raise ValueError("Benchmark access requires explicit frozen-test opt-in")

    verify_benchmark_freeze(freeze_path, lock_path, index_path)
    plan = benchmark_plan(lock_path, index_path)
    output = Path(output_directory)
    selected = set(plan["members"])
    verified = set()
    output.mkdir(parents=True, exist_ok=True)

    with RangeReader(budget_bytes=budget_bytes, url=UVDOC_BENCHMARK_URL) as reader:
        if (
            reader.size != plan["lock"]["archive_bytes"]
            or reader.etag != plan["lock"]["archive_etag"]
        ):
            raise ValueError("Public benchmark archive changed after the metadata lock")

        try:
            with zipfile.ZipFile(reader) as archive:
                destinations = {}

                for name in selected:
                    member = archive.getinfo(name)
                    expected = plan["members"][name]

                    if (
                        member.CRC != expected["crc"]
                        or member.file_size != expected["bytes"]
                        or member.compress_size != expected["compressed_bytes"]
                        or member.header_offset != expected["header_offset"]
                    ):
                        raise ValueError(
                            "Benchmark ZIP metadata differs from its index"
                        )

                    relative = PurePosixPath(name).relative_to("UVDoc_benchmark")
                    destination = output / relative
                    destinations[name] = destination

                    if _file_matches(destination, member):
                        verified.add(name)
                    elif destination.exists():
                        raise ValueError(
                            f"Existing benchmark member failed CRC: {name}"
                        )

                groups = selected_range_groups(archive, selected - verified)
                print(
                    f"Fetching {len(selected - verified)} test files "
                    f"in {len(groups)} ranges",
                    flush=True,
                )

                for number, (start, end, names) in enumerate(groups, start=1):
                    reader.prefetch(start, end)

                    for name in names:
                        data = read_member(archive, name)
                        destination = destinations[name]
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        temporary = destination.with_suffix(destination.suffix + ".tmp")
                        temporary.write_bytes(data)
                        temporary.replace(destination)
                        verified.add(name)

                    if number % 20 == 0 or number == len(groups):
                        print(
                            f"Benchmark ranges {number}/{len(groups)}; "
                            f"verified {len(verified)}/{len(selected)}",
                            flush=True,
                        )

        finally:
            receipt = {
                **reader.receipt(),
                "freeze_sha256": file_sha256(freeze_path),
                "selected_files": len(selected),
                "verified_files": len(verified),
                "complete": verified == selected,
                "split": "test only; never training or validation",
            }
            write_json(output / "download-state.json", receipt)

    return receipt


def verify_downloaded_members(plan: dict, raw: Path) -> None:
    for name, expected in plan["members"].items():
        member = zipfile.ZipInfo(name)
        member.file_size = expected["bytes"]
        member.CRC = expected["crc"]
        relative = PurePosixPath(name).relative_to("UVDoc_benchmark")

        if not _file_matches(raw / relative, member):
            raise ValueError(f"Raw benchmark data differs from indexed CRC: {name}")
