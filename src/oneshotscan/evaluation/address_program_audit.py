"""Annotation-assisted source-address quantization and interpolation controls."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from oneshotscan.data.io import write_json
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    material_dimensions,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.address_program import AddressProgramCodec


MANIFEST_HASH = "358b232406a60e994ae7599886152eb9a54a2e46d822d716e25223d3bdace294"
SCORE_HW = (177, 121)
EXAMPLE_IDS = {"08_00010_1", "08_00018_1", "10_00041_1"}


def canonical_target(xy, xyz):
    corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(axis=-1)))
    reference = np.rot90(xy, origin)
    width, height = material_dimensions(np.rot90(xyz, origin))
    return reference, float(width / height)


def run_audit(manifest, native_rgb_root, output):
    manifest, output = Path(manifest), Path(output)

    if output.exists():
        raise FileExistsError("The first address-program control requires fresh output")

    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()

    if manifest_hash != MANIFEST_HASH:
        raise ValueError("The control requires the fixed provenance-checked manifest")

    pages = RGBPages(manifest, "validation")

    if len(pages) != 126 or len({entry["id"] for entry in pages.entries}) != 126:
        raise ValueError("The address-program control must retain all 126 captures")

    variants = {
        f"{height}x{width}": AddressProgramCodec((height, width))
        for height, width in ((9, 7), (17, 13), (33, 25), (89, 61))
    }
    fields = (
        "combined_source_px",
        "quantization_only_source_px",
        "interpolation_only_source_px",
        "combined_320eq_px",
    )
    pooled = {name: {field: [] for field in fields} for name in variants}
    score_lattice = unit_lattice(SCORE_HW)
    records = []
    started = time.monotonic()
    output.mkdir()

    for index, entry in enumerate(pages.entries):
        photo, _, xy, _ = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        reference, ratio = canonical_target(xy, pages.samples[index]["xyz"])
        expected = sample_grid(reference, score_lattice)
        source_hw = tuple(int(size) for size in photo.shape[:2])
        diagonal = float(np.hypot(*source_hw))
        source_scale = 320 / np.asarray(source_hw[::-1], dtype=float)
        capture = {"id": entry["id"], "input_hw": list(source_hw), "variants": {}}

        for name, codec in variants.items():
            sampled = sample_grid(reference, unit_lattice(codec.material_hw))

            try:
                tokens = codec.encode(sampled, ratio, source_hw)
                decoded = codec.decode(tokens, source_hw)
                interpolated = sample_grid(sampled, score_lattice)
                actual = sample_grid(decoded.xy, score_lattice)
                delta = actual - expected
                errors = {
                    "combined_source_px": np.linalg.norm(delta, axis=-1),
                    "quantization_only_source_px": np.linalg.norm(
                        actual - interpolated, axis=-1
                    ),
                    "interpolation_only_source_px": np.linalg.norm(
                        interpolated - expected, axis=-1
                    ),
                    "combined_320eq_px": np.linalg.norm(delta * source_scale, axis=-1),
                }
                capture["variants"][name] = {
                    "status": "ok",
                    "sequence_length": len(tokens),
                    "native_quantization_bound_px": codec.maximum_quantization_error(
                        source_hw
                    ),
                    "relative_aspect_error": abs(decoded.width_over_height / ratio - 1),
                    **{
                        field: distribution(values.ravel())
                        for field, values in errors.items()
                    },
                }

                if entry["id"] in EXAMPLE_IDS:
                    np.savez_compressed(
                        output / f'{entry["id"]}-{name}.npz',
                        tokens=tokens,
                        annotation_xy=reference,
                        coarse_target_xy=sampled,
                        decoded_xy=decoded.xy,
                        combined_source_errors=errors["combined_source_px"],
                    )
            except ValueError as error:
                errors = {
                    field: np.full(
                        SCORE_HW,
                        (
                            float(np.hypot(320, 320))
                            if field.endswith("320eq_px")
                            else diagonal
                        ),
                    )
                    for field in fields
                }
                capture["variants"][name] = {"status": "rejected", "reason": str(error)}

            for field, values in errors.items():
                pooled[name][field].append(values.ravel())

        records.append(capture)
        write_json(output / "records.json", records)

    report = {
        "scope": "annotation-assisted address-program representation control",
        "qualifies_rgb_only_scanner": False,
        "learned_parameters": 0,
        "labels_used": [
            "complete XY sampling grids",
            "XYZ-derived aspect",
            "paper orientation",
        ],
        "captures": len(records),
        "manifest_sha256": manifest_hash,
        "score_grid_hw": list(SCORE_HW),
        "metric_frame": "native source-photo pixels; rejected captures retain diagonal penalties",
        "source_schema": AddressProgramCodec.schema,
        "summary": {
            name: {
                field: distribution(np.concatenate(values))
                for field, values in measurements.items()
            }
            for name, measurements in pooled.items()
        },
        "per_sample": records,
        "wall_seconds": time.monotonic() - started,
    }
    write_json(output / "report.json", report)
    print("REPORT", output / "report.json")
    print("SUMMARY", json.dumps(report["summary"]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--native-rgb-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run_audit(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
