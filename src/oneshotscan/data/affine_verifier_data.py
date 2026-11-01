"""Prepare training-only local affine-verification examples from Doc3D/UVDoc."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.evaluation.inverse_map import inverse_points
from oneshotscan.geometry.affine_observations import (
    affine_relative_error,
    observation_features,
)
from oneshotscan.geometry.contrast_outline import detect_contrast_outline
from oneshotscan.geometry.repeated_motifs import (
    detect_printed_motifs,
    match_repeated_motifs,
    source_affine,
)
from oneshotscan.geometry.resample import bilinear_samples


class UnavailableObservation(ValueError):
    """The untrained RGB frontend did not identify a supported page."""


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def training_affine_errors(motifs, matches, annotation_xy):
    """Use geometry only to label already selected RGB registrations."""
    reference = np.asarray(annotation_xy, dtype=float)

    if (
        reference.ndim != 3
        or reference.shape[-1] != 2
        or min(reference.shape[:2]) < 3
        or not np.isfinite(reference).all()
    ):
        raise ValueError("Training labels require a finite backward geometry grid")

    errors = np.full(len(matches), np.nan, dtype=np.float32)
    supported = np.zeros(len(matches), dtype=bool)

    if not motifs or not matches:
        return errors, supported

    points = np.stack([motif.source_xy for motif in motifs])
    _, nearest = cKDTree(reference.reshape(-1, 2)).query(points)
    rows, columns = reference.shape[:2]
    initial = np.column_stack((nearest % columns, nearest // columns)).astype(float)
    backward = SimpleNamespace(xy=reference, valid=np.ones((rows, columns), dtype=bool))
    coordinates, valid = inverse_points(backward, points, initial)
    derivative_y, derivative_x = np.gradient(reference, axis=(0, 1))
    derivative = np.stack((derivative_x, derivative_y), axis=-1)
    sampled, inside = bilinear_samples(
        derivative.reshape(rows, columns, 4), coordinates
    )
    jacobians = sampled.reshape(-1, 2, 2)
    valid &= inside & np.isfinite(jacobians).all(axis=(1, 2))
    valid &= np.abs(np.linalg.det(jacobians)) > 1e-8

    for position, match in enumerate(matches):
        if not valid[match.first] or not valid[match.second]:
            continue

        expected = jacobians[match.second] @ np.linalg.inv(jacobians[match.first])

        if np.linalg.det(expected) <= 1e-8 or np.linalg.cond(expected) > 50:
            continue

        actual = source_affine(motifs[match.first], motifs[match.second], match)[:2, :2]
        errors[position] = affine_relative_error(actual, expected)
        supported[position] = True

    return errors, supported


def capture_observations(photo, annotation_xy, *, maximum_motifs=256):
    try:
        outline = detect_contrast_outline(photo)
    except ValueError as error:
        raise UnavailableObservation(str(error)) from error

    motifs = detect_printed_motifs(
        photo, maximum_edge=2048, maximum_motifs=maximum_motifs
    )
    retained = []

    for motif in motifs:
        x, y = np.rint(motif.source_xy).astype(int)

        if 0 <= x < photo.shape[1] and 0 <= y < photo.shape[0] and outline.mask[y, x]:
            retained.append(motif)

    matches, diagnostics = match_repeated_motifs(
        retained, neighbors=4, minimum_correlation=0.97
    )
    errors, supported = training_affine_errors(retained, matches, annotation_xy)
    selected = [match for match, valid in zip(matches, supported) if valid]
    patches, metadata = observation_features(photo, retained, selected)
    return (
        patches,
        metadata,
        errors[supported],
        {
            **diagnostics,
            "motifs_inside_rgb_page": len(retained),
            "annotation_supported_pairs": int(supported.sum()),
            "annotation_unsupported_pairs": int((~supported).sum()),
        },
    )


def selected_training_indices(entries, *, start=0, stop=None, fixed_eight=False):
    if not entries or any(entry.get("split") != "train" for entry in entries):
        raise ValueError("Observation learning accepts training captures only")

    if fixed_eight:
        selected = []

        for source in ("doc3d", "uvdoc-raw"):
            available = [
                index
                for index, entry in enumerate(entries)
                if entry["source_dataset"] == source
            ]

            if len(available) < 4:
                raise ValueError(
                    "The control requires four training captures per source"
                )

            selected.extend(available[:4])

        return selected

    stop = len(entries) if stop is None else stop

    if not 0 <= start < stop <= len(entries):
        raise ValueError("Training preparation range is outside the manifest")

    return list(range(start, stop))


def prepare(
    manifest,
    output,
    *,
    start=0,
    stop=None,
    fixed_eight=False,
    maximum_motifs=256,
    maximum_pairs=24,
    seed=5711,
    good_error=0.05,
):
    manifest, output = Path(manifest), Path(output)

    if output.exists():
        raise ValueError("Preserve existing verifier data; use a new output directory")

    if (
        type(maximum_pairs) is not int
        or not 1 <= maximum_pairs <= 128
        or type(maximum_motifs) is not int
        or not 16 <= maximum_motifs <= 1500
        or not np.isfinite(good_error)
        or not 0 < good_error < 1
    ):
        raise ValueError("Observation preparation limits are invalid")

    pages = RGBPages(manifest, "train", seed=seed)
    selected = selected_training_indices(
        pages.entries, start=start, stop=stop, fixed_eight=fixed_eight
    )
    package = Path(__file__).resolve().parents[1]
    sources = (
        "data/affine_verifier_data.py",
        "data/rgb_data.py",
        "geometry/affine_observations.py",
        "geometry/repeated_motifs.py",
        "geometry/contrast_outline.py",
        "geometry/resample.py",
        "evaluation/inverse_map.py",
    )
    protocol = {
        "schema": "oneshotscan-affine-verifier-data-v1",
        "scope": "training captures only; no development accuracy",
        "manifest_sha256": file_sha256(manifest),
        "seed": seed,
        "maximum_motifs": maximum_motifs,
        "maximum_pairs_per_capture": maximum_pairs,
        "good_relative_affine_error": good_error,
        "pair_selection": "RGB registration, then geometry support, then seeded random cap",
        "sources_sha256": {name: file_sha256(package / name) for name in sources},
        "selected_ids": [pages.entries[index]["id"] for index in selected],
        "selection_unit": "capture IDs; unseen-shape generalization is not established",
        "isotropic_augmentation": True,
        "image_context_storage": "uint8 source RGB and ink; labels remain float32",
    }
    output.mkdir(parents=True)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    records = []
    started = time.perf_counter()

    with (output / "records.jsonl").open("x") as journal:
        for position, index in enumerate(selected):
            entry = pages.entries[index]
            pages.rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
            image, _, xy = pages.composition(index, isotropic_augmentation=True)
            record = {
                "id": entry["id"],
                "source_dataset": entry["source_dataset"],
                "split": "train",
                "manifest_index": index,
                "input_rgb_float_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            }

            try:
                patches, metadata, errors, diagnostics = capture_observations(
                    image, xy, maximum_motifs=maximum_motifs
                )
            except UnavailableObservation as error:
                record.update(status="rgb_frontend_rejected", reason=str(error))
            else:
                rng = np.random.default_rng(np.random.SeedSequence([seed, index, 1]))
                selection = rng.permutation(len(errors))[:maximum_pairs]
                record.update(
                    status="ok", pairs=len(selection), diagnostics=diagnostics
                )

                if len(selection):
                    path = output / f"capture-{index:05d}.npz"
                    labels = errors[selection] <= good_error
                    np.savez_compressed(
                        path,
                        patches=np.rint(np.clip(patches[selection], 0, 1) * 255).astype(
                            np.uint8
                        ),
                        metadata=metadata[selection],
                        relative_affine_error=errors[selection],
                        labels=labels.astype(np.float32),
                    )
                    record.update(
                        path=path.name,
                        sha256=file_sha256(path),
                        good_pairs=int(labels.sum()),
                    )

            records.append(record)
            journal.write(json.dumps(record) + "\n")
            journal.flush()

            if position % 25 == 0 or position + 1 == len(selected):
                print(
                    json.dumps(
                        {"captures_prepared": position + 1, "total": len(selected)}
                    ),
                    flush=True,
                )

    report = {
        **protocol,
        "complete": True,
        "records": records,
        "prepared_pairs": sum(record.get("pairs", 0) for record in records),
        "good_pairs": sum(record.get("good_pairs", 0) for record in records),
        "rgb_frontend_rejected_captures": sum(
            record["status"] != "ok" for record in records
        ),
        "captures_without_cached_pairs": sum(
            "path" not in record for record in records
        ),
        "wall_seconds": time.perf_counter() - started,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("REPORT", output / "report.json", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--fixed-eight", action="store_true")
    parser.add_argument("--maximum-motifs", type=int, default=256)
    parser.add_argument("--maximum-pairs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=5711)
    parser.add_argument("--good-error", type=float, default=0.05)
    prepare(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
