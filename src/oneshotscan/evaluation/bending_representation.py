"""Annotation-assisted representation controls for a proposed bending model."""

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
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.bending_shell import (
    BendingTopology,
    fit_projection,
    project_vertices,
)


MANIFEST_HASH = "358b232406a60e994ae7599886152eb9a54a2e46d822d716e25223d3bdace294"
SCORE_HW = (177, 121)
COMMON_IDS = {"08_00010_1", "08_00018_1", "10_00041_1"}


def flat_reference(xyz):
    horizontal = np.linalg.norm(np.diff(xyz, axis=1), axis=-1).sum(axis=1)
    vertical = np.linalg.norm(np.diff(xyz, axis=0), axis=-1).sum(axis=0)
    width = float(np.median(horizontal))
    height = float(np.median(vertical))
    v, u = np.meshgrid(
        np.linspace(0, height, xyz.shape[0]),
        np.linspace(0, width, xyz.shape[1]),
        indexing="ij",
    )
    return np.stack((u, v, np.zeros_like(u)), axis=-1)


def run_control(manifest, native_rgb_root, output):
    manifest, output = Path(manifest), Path(output)

    if output.exists():
        raise FileExistsError("A bending control requires a fresh output directory")

    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()

    if manifest_hash != MANIFEST_HASH:
        raise ValueError("The bending control requires the fixed expanded manifest")

    pages = RGBPages(manifest, "validation")

    if len(pages) != 126 or len({entry["id"] for entry in pages.entries}) != 126:
        raise ValueError("The representation control must retain all 126 captures")

    output.mkdir()
    topologies = {}
    pooled = {
        name: []
        for name in ("target_intrinsics_and_bends", "flat_intrinsics_target_bends")
    }
    records = []
    started = time.monotonic()

    for index, entry in enumerate(pages.entries):
        photo, _, target_xy, _ = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        xyz = np.asarray(pages.samples[index]["xyz"], dtype=float)
        grid_hw = xyz.shape[:2]

        if grid_hw not in topologies:
            topologies[grid_hw] = BendingTopology(grid_hw)

        topology = topologies[grid_hw]
        code = topology.encode(xyz)
        flat = topology.encode(flat_reference(xyz))
        extent = np.asarray(photo.shape[1::-1], dtype=float) - 1
        camera = fit_projection(code.canonical_xyz, target_xy.reshape(-1, 2) / extent)
        expected = sample_grid(target_xy, unit_lattice(SCORE_HW))
        diagonal = float(np.hypot(*photo.shape[:2]))
        capture = {"id": entry["id"], "input_hw": list(photo.shape[:2]), "variants": {}}

        for name, parameters in (
            ("target_intrinsics_and_bends", code.shape_parameters),
            ("flat_intrinsics_target_bends", flat.shape_parameters),
        ):
            try:
                vertices, diagnostics = topology.reconstruct(
                    parameters, code.dihedral_radians
                )
                projected, positive_depth = project_vertices(vertices, camera)
                grid = (projected * extent).reshape(*grid_hw, 2)
                actual = sample_grid(grid, unit_lattice(SCORE_HW))
                valid = (
                    np.isfinite(actual).all(axis=-1)
                    & (actual >= 0).all(axis=-1)
                    & (actual <= extent).all(axis=-1)
                )
                depth_support = (
                    sample_grid(
                        positive_depth.reshape(*grid_hw, 1).astype(float),
                        unit_lattice(SCORE_HW),
                    )[..., 0]
                    >= 1 - 1e-8
                )
                valid &= depth_support
                errors = np.where(
                    valid, np.linalg.norm(actual - expected, axis=-1), diagonal
                )
                details = {
                    "status": "ok",
                    "supported_fraction": float(valid.mean()),
                    "source_px_with_penalties": distribution(errors.ravel()),
                    **diagnostics,
                }

                if entry["id"] in COMMON_IDS:
                    np.savez_compressed(
                        output / f'{entry["id"]}-{name}.npz',
                        reconstructed_xyz=vertices,
                        projected_xy=grid,
                        target_xy=target_xy,
                        errors_source_px=errors,
                        valid=valid,
                    )
            except (ValueError, np.linalg.LinAlgError) as error:
                errors = np.full(SCORE_HW, diagonal)
                details = {"status": "rejected", "reason": str(error)}

            pooled[name].append(errors.ravel())
            capture["variants"][name] = details

        records.append(capture)
        write_json(output / "records.json", records)

    report = {
        "scope": "annotation-assisted bending-representation control",
        "qualifies_rgb_only_scanner": False,
        "labels_used": ["complete XYZ", "complete XY", "material triangulation"],
        "camera": "projective matrix fitted from XYZ/XY labels for this diagnostic",
        "learned_parameters": 0,
        "captures": len(records),
        "manifest_sha256": manifest_hash,
        "metric_frame": "native source-photo pixels with out-of-frame/depth penalties",
        "score_grid_hw": list(SCORE_HW),
        "summary": {
            name: distribution(np.concatenate(values))
            for name, values in pooled.items()
        },
        "per_sample": records,
        "wall_seconds": time.monotonic() - started,
        "primary_sources": [
            "https://multires.caltech.edu/pubs/DS-CDROM/",
            "https://arxiv.org/abs/2305.05268",
        ],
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
    run_control(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
