"""Annotation-assisted native projection floors for function pullback bases."""

import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.data.io import write_json
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.data.fixed_training import MANIFEST_SHA256, canonical_target
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.function_transport import (
    algebra_residuals,
    recover_coordinates,
    source_functions,
)


EXAMPLE_IDS = {"08_00010_1", "08_00018_1", "10_00041_1"}
SCORE_HW = (177, 121)


def held_out_residuals(operator):
    """Evaluate phase/coordinate and second-harmonic identities absent from loss."""
    x, y = operator[:, 1], operator[:, 2]
    return torch.stack(
        (
            operator[:, 6] - torch.sin(torch.pi * x),
            operator[:, 7] - torch.cos(torch.pi * x),
            operator[:, 8] - torch.sin(torch.pi * y),
            operator[:, 9] - torch.cos(torch.pi * y),
            operator[:, 10].square() + operator[:, 11].square() - 1,
            operator[:, 12].square() + operator[:, 13].square() - 1,
        ),
        dim=1,
    )


def normalized_native_xy(reference_xy, source_hw, *, device="cpu"):
    reference = torch.as_tensor(
        reference_xy.copy(), dtype=torch.float64, device=device
    ).permute(2, 0, 1)[None]
    extent = reference.new_tensor([source_hw[1] - 1, source_hw[0] - 1])[
        None, :, None, None
    ]
    return 2 * reference / extent - 1


def projection_variants(reference, grid_hw):
    """Compare coordinate interpolation with all-column nonlinear reconstruction."""
    coarse = F.interpolate(reference, size=grid_hw, mode="bilinear", align_corners=True)
    operator = source_functions(coarse)
    dense_operator = F.interpolate(
        operator, size=reference.shape[-2:], mode="bilinear", align_corners=True
    )
    coordinate = F.interpolate(
        coarse, size=reference.shape[-2:], mode="bilinear", align_corners=True
    )
    recovered = recover_coordinates(dense_operator)
    return {
        "coordinate_interpolation": coordinate,
        "all_function_projection": recovered,
    }, {
        "algebra": algebra_residuals(dense_operator).abs(),
        "held_out_compatibility": held_out_residuals(dense_operator).abs(),
    }


def pixel_errors(actual, expected, source_hw):
    scale = (
        actual.new_tensor([source_hw[1] - 1, source_hw[0] - 1])[None, :, None, None] / 2
    )
    source_delta = (actual - expected) * scale
    equivalent_scale = actual.new_tensor([320 / source_hw[1], 320 / source_hw[0]])[
        None, :, None, None
    ]
    return {
        "source_px": source_delta.norm(dim=1).detach().cpu().numpy(),
        "320eq_px": (source_delta * equivalent_scale)
        .norm(dim=1)
        .detach()
        .cpu()
        .numpy(),
    }


def run_audit(manifest, native_rgb_root, output, *, device="cpu"):
    manifest, output = Path(manifest), Path(output)

    if sha256(manifest.read_bytes()).hexdigest() != MANIFEST_SHA256:
        raise ValueError("The fixed expanded manifest identity changed")

    if output.exists():
        raise FileExistsError("A projection audit requires exclusive output")

    pages = RGBPages(manifest, "validation")

    if len(pages) != 126 or len({entry["id"] for entry in pages.entries}) != 126:
        raise ValueError(
            "The native projection audit must retain all fixed 126 captures"
        )

    device = torch.device(device)
    torch.set_num_threads(2)
    pooled = {}
    records = []
    output.mkdir()
    started = time.monotonic()

    for index, entry in enumerate(pages.entries):
        photo, _, xy, _ = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        reference_xy, _ = canonical_target(xy, pages.samples[index]["xyz"])
        expected = sample_grid(reference_xy, unit_lattice(SCORE_HW))
        source_hw = photo.shape[:2]
        reference = normalized_native_xy(expected, source_hw, device=device)
        record = {"id": entry["id"], "input_hw": list(source_hw), "variants": {}}
        examples = {"reference_native_xy": expected}

        with torch.no_grad():
            for grid_hw in ((17, 13), (33, 25), (65, 49), (89, 61)):
                maps, checks = projection_variants(reference, grid_hw)
                group = f"{grid_hw[0]}x{grid_hw[1]}"
                record["variants"][group] = {
                    "checks": {
                        name: distribution(values.detach().cpu().numpy().ravel())
                        for name, values in checks.items()
                    }
                }

                for method, actual in maps.items():
                    errors = pixel_errors(actual, reference, source_hw)
                    key = f"{group}/{method}"
                    pooled.setdefault(key, {"source_px": [], "320eq_px": []})
                    record["variants"][group][method] = {}

                    for frame, values in errors.items():
                        pooled[key][frame].append(values.ravel())
                        record["variants"][group][method][frame] = distribution(
                            values.ravel()
                        )

                    if entry["id"] in EXAMPLE_IDS:
                        examples[f"{group}-{method}-normalized_xy"] = (
                            actual[0].permute(1, 2, 0).cpu().numpy()
                        )

        records.append(record)

        if entry["id"] in EXAMPLE_IDS:
            np.savez_compressed(
                output / f"{entry['id']}-projection-maps.npz", **examples
            )

    summary = {
        key: {
            frame: distribution(np.concatenate(values))
            for frame, values in frames.items()
        }
        for key, frames in pooled.items()
    }
    report = {
        "schema": "oneshotscan-function-projection-native126-v1",
        "captures": len(records),
        "annotation_assisted": True,
        "qualifies_native_target": False,
        "scope": (
            "Representation interpolation/reconstruction only; no RGB inference, "
            "boundary detection, renderer-validity or full-scanner test."
        ),
        "manifest_sha256": MANIFEST_SHA256,
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "summary": summary,
        "per_sample": records,
        "wall_seconds": time.monotonic() - started,
        "device": str(device),
    }
    write_json(output / "report.json", report)
    print("REPORT", output / "report.json", flush=True)
    print("SUMMARY", summary, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--native-rgb-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    run_audit(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
