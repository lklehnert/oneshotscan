"""Derive a coded-marker development corpus from UVDoc train/validation captures."""

from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import shutil

import cv2
import numpy as np

from oneshotscan.markers.coded_reference import PROFILE_ID
from oneshotscan.markers.coded_synthesis import overlay_reference_codes
from oneshotscan.data.io import (
    load_sample,
    read_manifest,
    read_rgb,
    save_sample,
    write_json,
    write_rgb,
)
from oneshotscan.geometry.grid import resize_points
from oneshotscan.markers.marker_graph import uv_paper_mask


def prepare_coded_uvdoc(
    manifest_path: str | Path,
    raw_directory: str | Path,
    output_directory: str | Path,
) -> dict:
    """Preserve source geometry, split membership, targets and clean RGB pixels."""
    manifest = Path(manifest_path)
    output = Path(output_directory)
    entries = read_manifest(manifest)

    if not entries or any(
        entry["source_dataset"] != "uvdoc-raw"
        or entry["split"] not in {"train", "validation"}
        for entry in entries
    ):
        raise ValueError(
            "Coded development data require UVDoc raw train/validation only"
        )

    if any(not re.fullmatch(r"\d{2}_\d{5}_[1-9]\d*", entry["id"]) for entry in entries):
        raise ValueError("Unsafe UVDoc capture identifier")

    if output.exists():
        raise FileExistsError("Coded data need a fresh output directory")

    parent_sha256 = hashlib.sha256(manifest.read_bytes()).hexdigest()
    renderer_sha256 = hashlib.sha256(
        Path(__file__).with_name("coded_synthesis.py").read_bytes()
    ).hexdigest()
    profile_sha256 = hashlib.sha256(
        Path(__file__).with_name("coded_reference.py").read_bytes()
    ).hexdigest()
    output.mkdir(parents=True)
    derived_entries = []
    rendered_counts = Counter()

    for number, entry in enumerate(entries):
        identifier = entry["id"]
        sample = load_sample(manifest.parent / entry["path"])

        if (
            sample.metadata["source_dataset"] != entry["source_dataset"]
            or sample.metadata["geometry_id"] != entry["geometry_id"]
        ):
            raise ValueError("UVDoc sample provenance disagrees with its manifest")

        native_path = Path(raw_directory) / "samples/uv" / (identifier + ".png")
        original = read_rgb(native_path)
        annotation_path = manifest.parent / "dense_annotations" / (identifier + ".npz")

        with np.load(annotation_path, allow_pickle=False) as arrays:
            dense_xy = resize_points(
                arrays["xy"], sample.image.shape[:2], original.shape[:2]
            )

        coded, changed, records = overlay_reference_codes(
            original, dense_xy, visibility_mask=uv_paper_mask(original)
        )
        resized = cv2.resize(
            coded, sample.image.shape[1::-1], interpolation=cv2.INTER_AREA
        )
        metadata = {
            **sample.metadata,
            "marker_exposure": "virtual-coded-uvdoc-raw",
            "marker_derivation": {
                "profile": PROFILE_ID,
                "parent_manifest_sha256": parent_sha256,
                "parent_sample_sha256": hashlib.sha256(
                    (manifest.parent / entry["path"]).read_bytes()
                ).hexdigest(),
                "parent_uv_sha256": hashlib.sha256(
                    native_path.read_bytes()
                ).hexdigest(),
                "renderer_source_sha256": renderer_sha256,
                "code_profile_source_sha256": profile_sha256,
                "clean_rgb_array_sha256": hashlib.sha256(
                    np.ascontiguousarray(sample.source_rgb).tobytes()
                ).hexdigest(),
                "changed_native_pixels": int(changed.sum()),
                "scope": "virtual codes rendered on UVDoc geometry; not a real coded capture",
            },
        }
        derived = replace(
            sample,
            image=np.clip(resized, 0.0, 1.0).astype(np.float32),
            metadata=metadata,
        )
        sample_path = Path("samples") / (identifier + ".npz")
        save_sample(output / sample_path, derived)
        write_rgb(output / "native/samples/uv" / (identifier + ".png"), coded)
        annotation_output = output / "dense_annotations" / (identifier + ".npz")
        annotation_output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(annotation_path, annotation_output)
        rendering_output = output / "rendering" / (identifier + ".npz")
        rendering_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(rendering_output, changed=changed)
        write_json(
            rendering_output.with_suffix(".json"),
            {"id": identifier, "profile": PROFILE_ID, "codes": records},
        )
        derived_entries.append({**entry, "path": str(sample_path)})
        rendered_counts[sum(record["rendered"] for record in records)] += 1

        if (number + 1) % 50 == 0:
            print(
                f"Prepared {number + 1}/{len(entries)} UVDoc-derived captures",
                flush=True,
            )

    payload = json.loads(manifest.read_text())
    payload["samples"] = derived_entries
    payload["marker_channel_derivation"] = {
        "profile": PROFILE_ID,
        "type": "virtual-coded-uvdoc-raw",
        "parent_manifest_sha256": parent_sha256,
        "renderer_source_sha256": renderer_sha256,
        "code_profile_source_sha256": profile_sha256,
        "source_rgb_pixels_changed": False,
        "test_captures_used": False,
    }
    write_json(output / "manifest.json", payload)
    read_manifest(output / "manifest.json")
    report = {
        "captures": len(entries),
        "splits": dict(Counter(entry["split"] for entry in entries)),
        "source_datasets": ["uvdoc-raw"],
        "parent_manifest_sha256": parent_sha256,
        "derived_manifest_sha256": hashlib.sha256(
            (output / "manifest.json").read_bytes()
        ).hexdigest(),
        "profile": PROFILE_ID,
        "rendered_codes_per_capture": dict(sorted(rendered_counts.items())),
        "geometry_and_target_changes": False,
        "source_rgb_pixels_changed": False,
        "marker_channel": "geometry-derived virtual coded references on real UVDoc UV images",
        "native_marker_root": str(output / "native"),
    }
    write_json(output / "preparation-report.json", report)
    return report
