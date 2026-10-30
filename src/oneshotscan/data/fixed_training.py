"""Training-only subset selection and annotation targets for fixed controls."""

from pathlib import Path

import numpy as np

from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import load_rgb_manifest, safe_path


MANIFEST_SHA256 = "358b232406a60e994ae7599886152eb9a54a2e46d822d716e25223d3bdace294"


def fixed_training_manifest(manifest, destination, *, seed=1733):
    manifest, destination = Path(manifest), Path(destination)

    if destination.parent.resolve() != manifest.parent.resolve():
        raise ValueError("A subset manifest must retain the original dataset root")

    if destination.exists():
        raise FileExistsError("The selected-capture manifest already exists")

    payload = load_rgb_manifest(manifest)
    rng = np.random.default_rng(seed)
    selected = []

    for dataset in ("doc3d", "uvdoc-raw"):
        candidates = [
            entry
            for entry in payload["samples"]
            if entry["split"] == "train" and entry["source_dataset"] == dataset
        ]

        if len(candidates) < 4:
            raise ValueError(
                "The fixed control requires four captures from each source"
            )

        chosen = rng.choice(len(candidates), 4, replace=False)
        selected.extend(candidates[index].copy() for index in chosen)

    validation_ids = {
        entry["id"] for entry in payload["samples"] if entry["split"] == "validation"
    }

    if {entry["id"] for entry in selected} & validation_ids:
        raise ValueError("Training and development identifiers overlap")

    for entry in selected:
        safe_path(manifest.parent, entry["path"])

    subset = dict(payload)
    subset["samples"] = selected
    subset["textures"] = [
        entry for entry in payload["textures"] if entry["split"] == "train"
    ]
    write_json(destination, subset)
    return selected


def canonical_target(xy, xyz):
    corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(axis=-1)))
    reference = np.rot90(xy, origin)
    width, height = material_dimensions(np.rot90(xyz, origin))
    return reference, float(width / height)
