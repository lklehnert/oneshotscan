"""Real UV marker captures with a fixed, session-disjoint development protocol."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile
import zlib

import cv2
import numpy as np

from oneshotscan.data.io import (
    SCHEMA_VERSION,
    Sample,
    load_mat_array,
    read_rgb,
    save_sample,
    write_json,
)
from oneshotscan.geometry.grid import GridSpec, resize_points
from oneshotscan.data.remote_zip import RangeReader, UVDOC_RAW_URL, read_member


SESSION_SPLITS = {
    "00": "train",
    "01": "train",
    "02": "train",
    "03": "train",
    "04": "train",
    "05": "train",
    "06": "train",
    "07": "train",
    "08": "validation",
    "10": "validation",
    "12": "test",
    "13": "test",
}
MODALITIES = {
    "sample_metadata": ".json",
    "grid2d": ".mat",
    "grid3d": ".mat",
    "uv": ".png",
    "rgb": ".png",
}
ANNOTATION_SOURCE = (
    "https://github.com/tanguymagne/UVDoc-Dataset/blob/main/"
    "capture/annotation/kp_annotation.py"
)


def interior_lattice(spec: GridSpec) -> tuple[np.ndarray, np.ndarray]:
    indices = []

    for source_size, target_size in zip((89, 61), (spec.rows, spec.cols), strict=True):
        step = (source_size - 3) // (target_size - 1)

        if step < 1:
            raise ValueError("Target grid must fit strictly inside the UVDoc grid")

        span = step * (target_size - 1)
        start = (source_size - 1 - span) // 2
        indices.append(start + step * np.arange(target_size))

    return indices[0], indices[1]


def create_protocol(index_path: str | Path, output_path: str | Path) -> dict:
    output_path = Path(output_path)

    if output_path.exists():
        raise FileExistsError("A frozen session protocol must not be overwritten")

    index_bytes = Path(index_path).read_bytes()
    index = json.loads(index_bytes)
    identifiers = set()

    for member in index["members"]:
        match = re.fullmatch(
            r"UVDoc_raw/samples/grid2d/(\d{2}_\d{5}_[1-9]\d*)\.mat",
            member["name"],
        )

        if match:
            identifiers.add(match.group(1))

    if not identifiers:
        raise ValueError("Archive index contains no supported UVDoc captures")

    samples = []

    for identifier in sorted(identifiers):
        session, capture, camera = identifier.split("_")

        if session not in SESSION_SPLITS:
            raise ValueError(f"Unassigned capture session: {session}")

        samples.append(
            {
                "id": identifier,
                "session": session,
                "capture": capture,
                "camera": camera,
                "geometry_id": f"uvdoc-raw-{session}-{capture}",
                "split": SESSION_SPLITS[session],
            }
        )

    protocol = {
        "schema_version": 1,
        "url": UVDOC_RAW_URL,
        "archive_etag": index["receipt"]["etag"],
        "archive_bytes": index["receipt"]["archive_bytes"],
        "archive_index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "session_splits": SESSION_SPLITS,
        "counts": dict(Counter(sample["split"] for sample in samples)),
        "samples": samples,
        "selection_scope": "train and validation sessions only; test sessions locked",
        "benchmark_scope": "raw capture session holdout; not the official UVDoc benchmark",
        "annotation_source": ANNOTATION_SOURCE,
        "boundary_targets": "outer rows and columns are contour targets, not dots",
    }
    write_json(output_path, protocol)
    return protocol


def read_protocol(path: str | Path, splits: tuple[str, ...]) -> tuple[dict, list[dict]]:
    protocol = json.loads(Path(path).read_text())

    if (
        protocol.get("schema_version") != 1
        or protocol.get("url") != UVDOC_RAW_URL
        or protocol.get("session_splits") != SESSION_SPLITS
        or not splits
        or not set(splits) <= {"train", "validation", "test"}
    ):
        raise ValueError("Unsupported UVDoc protocol or split selection")

    identifiers = set()
    geometry_splits = {}

    for sample in protocol["samples"]:
        identifier = sample["id"]

        if not re.fullmatch(r"\d{2}_\d{5}_[1-9]\d*", identifier):
            raise ValueError("Unsafe capture identifier")

        session, capture, _ = identifier.split("_")
        geometry = f"uvdoc-raw-{session}-{capture}"

        if (
            identifier in identifiers
            or sample["session"] != session
            or sample["geometry_id"] != geometry
            or sample["split"] != SESSION_SPLITS.get(session)
        ):
            raise ValueError("Capture disagrees with the frozen session protocol")

        identifiers.add(identifier)
        geometry_splits.setdefault(geometry, sample["split"])

        if geometry_splits[geometry] != sample["split"]:
            raise ValueError("Cross-camera capture leakage")

    selected = [sample for sample in protocol["samples"] if sample["split"] in splits]
    return protocol, selected


def _file_matches(path: Path, member: zipfile.ZipInfo) -> bool:
    if not path.is_file() or path.stat().st_size != member.file_size:
        return False

    checksum = 0

    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            checksum = zlib.crc32(block, checksum)

    return checksum & 0xFFFFFFFF == member.CRC


def selected_range_groups(
    archive: zipfile.ZipFile,
    selected_names: set[str],
    *,
    limit_bytes: int = 16 * 1024**2,
) -> list[tuple[int, int, list[str]]]:
    permitted = set(selected_names)

    for name in selected_names:
        parent, filename = name.rsplit("/", 1)
        permitted.add(f"__MACOSX/{parent}/._{filename}")

    ordered = sorted(archive.infolist(), key=lambda info: info.header_offset)
    groups = []
    group_start = None
    group_end = 0
    group_names = []

    for index, member in enumerate(ordered):
        end = (
            ordered[index + 1].header_offset
            if index + 1 < len(ordered)
            else archive.start_dir
        )
        allowed = member.filename in permitted
        fits = group_start is None or end - group_start <= limit_bytes

        if group_start is not None and (not allowed or not fits):
            if group_names:
                groups.append((group_start, group_end, group_names))

            group_start = None
            group_names = []

        if not allowed:
            continue

        if end - member.header_offset > 32 * 1024**2:
            raise ValueError("Selected local ZIP entry exceeds the prefetch limit")

        if group_start is None:
            group_start = member.header_offset

        group_end = end

        if member.filename in selected_names:
            group_names.append(member.filename)

    if group_start is not None and group_names:
        groups.append((group_start, group_end, group_names))

    return groups


def download_captures(
    protocol_path: str | Path,
    output_directory: str | Path,
    *,
    splits: tuple[str, ...] = ("train", "validation"),
    budget_bytes: int,
    existing_roots: tuple[Path, ...] = (),
    allow_test: bool = False,
) -> dict:
    protocol, samples = read_protocol(protocol_path, splits)

    if "test" in splits and not allow_test:
        raise ValueError("Test capture access requires explicit post-selection opt-in")

    root = Path(output_directory)
    root.mkdir(parents=True, exist_ok=True)
    verified_names = set()
    capture_names = {}
    destinations = {}
    receipt = {}

    with RangeReader(budget_bytes=budget_bytes) as reader:
        if (
            reader.etag != protocol["archive_etag"]
            or reader.size != protocol["archive_bytes"]
        ):
            raise ValueError("The public archive changed after the protocol was frozen")

        try:
            with zipfile.ZipFile(reader) as archive:
                for sample in samples:
                    identifier = sample["id"]
                    capture_names[identifier] = set()

                    for modality, suffix in MODALITIES.items():
                        relative = Path("samples") / modality / (identifier + suffix)
                        name = "UVDoc_raw/" + relative.as_posix()
                        member = archive.getinfo(name)
                        destination = root / relative
                        destinations[name] = destination
                        capture_names[identifier].add(name)

                        if _file_matches(destination, member):
                            verified_names.add(name)
                            continue

                        if destination.exists():
                            raise ValueError(
                                f"Existing raw file failed CRC: {relative}"
                            )

                        for existing_root in existing_roots:
                            candidate = Path(existing_root) / relative

                            if _file_matches(candidate, member):
                                destination.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copyfile(candidate, destination)
                                verified_names.add(name)
                                break

                missing = set(destinations) - verified_names
                groups = selected_range_groups(archive, missing)
                print(
                    f"Verified {len(verified_names)} existing files; "
                    f"fetching {len(missing)} files in {len(groups)} bounded ranges",
                    flush=True,
                )

                for group_number, (start, end, names) in enumerate(groups, start=1):
                    reader.prefetch(start, end)

                    for name in names:
                        data = read_member(archive, name)
                        destination = destinations[name]
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        temporary = destination.with_suffix(destination.suffix + ".tmp")
                        temporary.write_bytes(data)
                        temporary.replace(destination)
                        verified_names.add(name)

                    if group_number % 20 == 0 or group_number == len(groups):
                        completed = sorted(
                            identifier
                            for identifier, names in capture_names.items()
                            if names <= verified_names
                        )
                        receipt = {
                            **reader.receipt(),
                            "completed_captures": completed,
                            "verified_files": len(verified_names),
                        }
                        write_json(root / "download-state.json", receipt)
                        print(
                            f"Ranges {group_number}/{len(groups)}, "
                            f"captures {len(completed)}/{len(samples)}, "
                            f"transferred {reader.received_bytes / 1024**2:.1f} MiB",
                            flush=True,
                        )

        finally:
            completed = sorted(
                identifier
                for identifier, names in capture_names.items()
                if names <= verified_names
            )
            receipt = {
                **reader.receipt(),
                "completed_captures": completed,
                "verified_files": len(verified_names),
                "selected_splits": list(splits),
                "complete": len(completed) == len(samples),
            }
            write_json(root / "download-state.json", receipt)

    return receipt


def resize_capture_rgb(image: np.ndarray, image_size: int) -> np.ndarray:
    resized = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
    # Area-filter roundoff can exceed one for saturated float32 sensor values.
    return np.clip(resized, 0.0, 1.0)


def import_captures(
    protocol_path: str | Path,
    raw_directory: str | Path,
    output_directory: str | Path,
    *,
    spec: GridSpec = GridSpec(),
    image_size: int = 512,
    splits: tuple[str, ...] = ("train", "validation"),
    allow_test: bool = False,
) -> dict:
    _, captures = read_protocol(protocol_path, splits)

    if "test" in splits and not allow_test:
        raise ValueError("Test capture import requires post-selection opt-in")

    if image_size < 32:
        raise ValueError("Image size must be at least 32")

    raw = Path(raw_directory) / "samples"
    output = Path(output_directory)
    manifest_path = output / "manifest.json"

    if manifest_path.exists():
        raise FileExistsError("Use a new processed dataset directory")

    protocol_digest = hashlib.sha256(Path(protocol_path).read_bytes()).hexdigest()
    selected_rows, selected_columns = interior_lattice(spec)
    entries = []

    for capture in captures:
        identifier = capture["id"]
        relative = f"samples/{identifier}.npz"
        destination = output / relative

        if destination.exists():
            raise FileExistsError("Partial imports need inspection before resuming")

        image = read_rgb(raw / "uv" / (identifier + ".png"))
        source = read_rgb(raw / "rgb" / (identifier + ".png"))
        grid = load_mat_array(raw / "grid2d" / (identifier + ".mat"), "grid2d")
        xyz = load_mat_array(raw / "grid3d" / (identifier + ".mat"), "grid3d")
        metadata_path = raw / "sample_metadata" / (identifier + ".json")
        capture_metadata = json.loads(metadata_path.read_text())

        if (
            image.shape != source.shape
            or image.shape[:2] != (1920, 1080)
            or grid.shape != (89, 61, 2)
            or xyz.shape != (89, 61, 3)
            or not np.isfinite(grid).all()
            or not np.isfinite(xyz).all()
        ):
            raise ValueError(f"Unexpected UVDoc capture layout: {identifier}")

        original_hw = image.shape[:2]
        resized_grid = resize_points(grid, original_hw, (image_size, image_size))
        xy = resized_grid[np.ix_(selected_rows, selected_columns)].reshape(-1, 2)
        node_xyz = xyz[np.ix_(selected_rows, selected_columns)].reshape(-1, 3)
        visible = ((xy >= 0) & (xy <= image_size - 1)).all(axis=-1)
        metadata = {
            "geometry_id": capture["geometry_id"],
            "session": capture["session"],
            "source_dataset": "uvdoc-raw",
            "mode": "material",
            "marker_input": True,
            "marker_channel": "real_uv_illuminated_rgb",
            "source_contains_markers": False,
            "capture_exposures": 2,
            "annotation_coordinate_convention": "zero-center",
            "annotation_coordinate_order": "xy",
            "source_grid_shape": [89, 61],
            "source_image_hw": list(original_hw),
            "selected_rows": selected_rows.tolist(),
            "selected_cols": selected_columns.tolist(),
            "nominal_region": "interior marker rectangle, not full paper extent",
            "visibility_source": "annotated finite in-frame marker assumption",
            "grid3d_frame": "author centered/aligned metric frame, not camera XYZ",
            "camera_intrinsics_frame": "original landscape sensor; not portrait image",
            "protocol_sha256": protocol_digest,
            "capture_metadata": capture_metadata,
        }
        sample = Sample(
            spec,
            resize_capture_rgb(image, image_size),
            resize_capture_rgb(source, image_size),
            xy,
            visible,
            metadata,
            node_xyz=node_xyz,
        )
        save_sample(destination, sample)
        annotations = output / "dense_annotations" / (identifier + ".npz")
        annotations.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            annotations,
            xy=resized_grid.astype(np.float32),
            xyz=xyz.astype(np.float32),
            selected_rows=selected_rows,
            selected_columns=selected_columns,
        )
        entries.append(
            {
                "id": identifier,
                "geometry_id": capture["geometry_id"],
                "session": capture["session"],
                "path": relative,
                "split": capture["split"],
                "source_dataset": "uvdoc-raw",
            }
        )

        if len(entries) % 50 == 0:
            print(f"Imported {len(entries)}/{len(captures)} real captures", flush=True)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "protocol_sha256": protocol_digest,
        "acquisition": "UV and white-light exposures of real blank paper",
        "selected_rows": selected_rows.tolist(),
        "selected_columns": selected_columns.tolist(),
        "samples": entries,
    }
    write_json(manifest_path, manifest)
    return {
        "manifest": str(manifest_path),
        "counts": dict(Counter(entry["split"] for entry in entries)),
        "protocol_sha256": protocol_digest,
    }
