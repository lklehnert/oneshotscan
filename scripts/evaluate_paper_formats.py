"""Controlled format stress evaluation; labels never enter PhotoScanner.scan."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from oneshotscan.aspect.model import aspect_features
from oneshotscan.aspect.training import prepare_meshes, sample_side
from oneshotscan.data.io import write_json, write_rgb
from oneshotscan.evaluation.format_geometry import (
    FORMAT_DIMENSIONS,
    observed_background,
    render_format,
    scale_material_ratio,
)
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.pipeline.scanner import PhotoScanner, ScanModelAssets, save_scan


VALIDATION_INDICES = (0, 20, 60)


def evaluate(manifest, output, *, device="cpu", grid_checkpoint=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Paper-format evaluation needs a fresh output directory")

    pages = RGBPages(manifest, "validation")
    meshes, mesh_entries = prepare_meshes(manifest, "validation")

    if [entry["geometry_id"] for entry in mesh_entries] != [
        entry["geometry_id"] for entry in pages.entries
    ]:
        raise ValueError(
            "Format meshes and RGB samples must use the same geometry order"
        )

    assets = replace(
        ScanModelAssets(),
        grid=Path("artifacts/oneshotscan-compact-grid-detail-8000/best.pt"),
        correction=Path("artifacts/oneshotscan-mobile-correction-6000/best.pt"),
    )
    if grid_checkpoint is not None:
        assets = replace(assets, grid=Path(grid_checkpoint))

    scanner = PhotoScanner(assets, device=device)
    protocol = {
        "role": "controlled development stress cases, not real-photo or independent-test evidence",
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "model_sha256": {**scanner.geometry.hashes, **scanner.lighting.hashes},
        "validation_indices": list(VALIDATION_INDICES),
        "format_dimensions": FORMAT_DIMENSIONS,
        "surface_scaling": "3D X scale solved for actual material polyline aspect ratio",
        "camera": "known pinhole projection with unequal focal lengths",
        "background": "observed context patch from the same permitted UVDoc source",
        "input_contract": ["unmarked RGB", "photo-pixel camera intrinsics"],
        "geometry_labels_in_pipeline_inputs": False,
        "isolated_aspect_scope": "model 2 with projected reference boundary; separate from pipeline results",
        "source_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__),
                Path("src/oneshotscan/evaluation/format_geometry.py"),
            )
        },
    }
    output.mkdir(parents=True)
    write_json(output / "protocol.json", protocol)
    records = []

    for number, index in enumerate(VALIDATION_INDICES):
        sample = pages.samples[index]
        background = observed_background(
            sample["blank"].astype(np.float32) / 255, sample["visible"]
        )
        texture = pages.texture_pixels[index % len(pages.texture_pixels)]
        rotation = Rotation.from_euler(
            "xyz", [12 + 5 * number, -18 + 7 * number, -4 + 3 * number], degrees=True
        ).as_matrix()

        for name, dimensions in FORMAT_DIMENSIONS.items():
            for orientation in ("portrait", "landscape"):
                requested = dimensions[0] / dimensions[1]
                requested = requested if orientation == "portrait" else 1 / requested
                mesh, scale = scale_material_ratio(meshes[index], requested)
                image, intrinsics, xy, mask = render_format(
                    mesh, texture, background, rotation
                )
                identifier = f"{index:03d}-{name}-{orientation}"
                directory = output / "examples" / identifier
                directory.mkdir(parents=True)
                write_rgb(directory / "input.png", image)
                write_json(directory / "intrinsics.json", intrinsics.tolist())
                record = {
                    "id": identifier,
                    "source_geometry_id": pages.entries[index]["geometry_id"],
                    "format": name,
                    "orientation": orientation,
                    "physical_width_over_height": requested,
                    "physical_x_scale": scale,
                }

                try:
                    # The complete scanner has no access to format, mesh, mask or labels.
                    result = scanner.scan(image, intrinsics)
                except ValueError as error:
                    record.update(status="rejected", reason=str(error))
                else:
                    save_scan(directory / "scan", result)
                    predicted_ratio = result["aspect"]["width_over_height"]
                    predicted_mask = result["boundary"]["mask"]
                    record.update(
                        status="ok",
                        predicted_width_over_height=predicted_ratio,
                        relative_aspect_error=abs(predicted_ratio / requested - 1),
                        output_hw=list(result["restoration"].result.valid.shape),
                        true_paper_mask_recall=float(
                            (predicted_mask & mask).sum() / max(1, mask.sum())
                        ),
                        boundary_iou=float(
                            (predicted_mask & mask).sum()
                            / max(1, (predicted_mask | mask).sum())
                        ),
                    )

                # This isolated diagnostic deliberately supplies a reference boundary
                # to model 2 only. It cannot count as full scanner performance.
                sides = (xy[0], xy[:, -1], xy[-1, ::-1], xy[::-1, 0])
                samples = np.concatenate([sample_side(side) for side in sides])
                config = scanner.geometry.aspect.config
                features = aspect_features(samples, intrinsics, profile=config.profile)
                tensor = torch.from_numpy(features[None]).to(device)

                with torch.inference_mode():
                    isolated = float(
                        torch.exp(scanner.geometry.aspect(tensor)).cpu()[0]
                    )

                record["reference_boundary_aspect_relative_error"] = abs(
                    isolated / requested - 1
                )
                records.append(record)
                write_json(output / "records.json", records)
                print(json.dumps(record), flush=True)

    summary = {}

    for orientation in ("portrait", "landscape"):
        subset = [record for record in records if record["orientation"] == orientation]
        accepted = [record for record in subset if record["status"] == "ok"]
        errors = [record["relative_aspect_error"] for record in accepted]
        summary[orientation] = {
            "captures": len(subset),
            "accepted": len(accepted),
            "rejected": len(subset) - len(accepted),
            "accepted_relative_aspect_median": (
                float(np.median(errors)) if errors else None
            ),
            "accepted_relative_aspect_p95": (
                float(np.quantile(errors, 0.95)) if errors else None
            ),
            "reference_boundary_aspect_p95": float(
                np.quantile(
                    [
                        record["reference_boundary_aspect_relative_error"]
                        for record in subset
                    ],
                    0.95,
                )
            ),
        }

    report = {"protocol": protocol, "summary": summary, "per_sample": records}
    write_json(output / "report.json", report)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--grid-checkpoint", type=Path)
    arguments = vars(parser.parse_args())
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    print(json.dumps(evaluate(**arguments), indent=2))


if __name__ == "__main__":
    main()
