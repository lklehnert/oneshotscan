"""Post-inference diagnostics of categorical proposals and label selection."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages, file_hash
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    sample_grid,
    unit_lattice,
)


def candidate_measurements(candidates, selected, expected, source_hw):
    """Measure all nodes, including sites outside the photographed frame."""
    candidates = np.asarray(candidates, dtype=float)
    selected = np.asarray(selected, dtype=float)
    expected = np.asarray(expected, dtype=float)
    height, width = source_hw

    if (
        candidates.ndim != 3
        or candidates.shape[-1] != 2
        or candidates.shape[1] < 1
        or selected.shape != (len(candidates), 2)
        or expected.shape != selected.shape
        or min(height, width) < 2
        or not all(
            np.isfinite(value).all() for value in (candidates, selected, expected)
        )
    ):
        raise ValueError(
            "Finite candidate sites and matching native targets are required"
        )

    scale = np.array([width - 1, height - 1], dtype=float)
    candidate_errors = np.linalg.norm(candidates * scale - expected[:, None], axis=-1)
    nearest_indices = candidate_errors.argmin(axis=1)
    nearest = candidates[np.arange(len(candidates)), nearest_indices]
    selected_errors = np.linalg.norm(selected * scale - expected, axis=-1)
    unary_errors = candidate_errors[:, 0]

    return {
        "unary_node_source_px": unary_errors,
        "joint_node_source_px": selected_errors,
        "annotation_nearest_retained_node_source_px": candidate_errors.min(axis=1),
    }, nearest


def aligned_reference(annotation_xy):
    corners = annotation_xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(axis=-1)))
    return np.rot90(annotation_xy, origin)


def audit(
    manifest, native_rgb_root, checkpoint, joint_report, output, *, device="cuda"
):
    import torch

    from oneshotscan.evaluation.joint_potential_training import load_model
    from oneshotscan.geometry.joint_potentials import (
        decode_cells,
        decode_joint,
        quantize_targets,
        retained_candidates,
    )

    output = Path(output)

    if output.exists():
        raise FileExistsError("The candidate audit needs a new output directory")

    canonical = json.loads(Path(joint_report).read_text())
    recorded = {row["id"]: row for row in canonical["per_sample"]}
    pages = RGBPages(manifest, "validation", seed=29)
    identifiers = [entry["id"] for entry in pages.entries]

    if (
        len(identifiers) != 126
        or len(set(identifiers)) != 126
        or set(identifiers) != set(recorded)
        or canonical["protocol"]["model_sha256"].get("joint_potentials")
        != file_hash(checkpoint)
    ):
        raise ValueError("The audit must match the completed native126 scanner report")

    model, payload = load_model(checkpoint, device=device)
    config = model.config
    nodes = unit_lattice(config.grid_hw)
    scoring_uv = unit_lattice((177, 121))
    source_hashes = {
        str(path.relative_to(Path(__file__).resolve().parents[1])): file_hash(path)
        for path in Path(__file__).resolve().parents[1].rglob("*.py")
    }
    checkpoint_hash = file_hash(checkpoint)
    manifest_hash = file_hash(manifest)
    pooled = {}
    records = []
    started = time.perf_counter()
    output.mkdir(parents=True)

    with (output / "records.jsonl").open("x") as journal:
        for position, identifier in enumerate(identifiers):
            image, _, annotation_xy, composition = native_validation_composition(
                pages, position, native_rgb_root, isotropic_augmentation=True
            )
            overview = cv2.resize(
                image,
                (config.image_edge, config.image_edge),
                interpolation=cv2.INTER_AREA,
            )
            tensor = torch.from_numpy(overview.transpose(2, 0, 1).copy())[None].to(
                device
            )

            with torch.no_grad():
                prediction = model(tensor)
                sites, _, displacements, _ = retained_candidates(prediction, config)
                maps, _, solver = decode_joint(prediction, config, iterations=30)

            # The RGB prediction above has completed before annotations are accessed.
            reference = aligned_reference(annotation_xy)
            expected = sample_grid(reference, nodes).reshape(-1, 2)
            scale = np.array([image.shape[1] - 1, image.shape[0] - 1])
            targets = torch.as_tensor(
                expected / scale, dtype=tensor.dtype, device=device
            )
            labels, _ = quantize_targets(targets[None], config)
            logits, offsets, _, _ = prediction
            retained_labels = logits.topk(config.candidates, dim=-1).indices
            true_offsets = offsets.gather(
                2, labels[..., None, None].expand(-1, -1, 1, 2)
            ).squeeze(2)
            true_cell_sites = (
                decode_cells(labels, true_offsets, config)[0].cpu().numpy()
            )
            candidates = sites[0].cpu().numpy()
            selected = maps[0]
            measurements, nearest = candidate_measurements(
                candidates, selected, expected, image.shape[:2]
            )
            measurements["annotation_true_cell_offset_node_source_px"] = np.linalg.norm(
                true_cell_sites * scale - expected, axis=-1
            )
            edges = model.edges.cpu().numpy()
            predicted_edges = displacements[0].cpu().numpy() * scale
            target_edges = expected[edges[:, 1]] - expected[edges[:, 0]]
            measurements["predicted_neighbor_displacement_source_px"] = np.linalg.norm(
                predicted_edges - target_edges, axis=-1
            )
            dense_expected = sample_grid(reference, scoring_uv)

            for name, points in (
                ("unary", candidates[:, 0]),
                ("joint", selected),
                ("annotation_nearest_retained", nearest),
                ("annotation_true_cell_offset", true_cell_sites),
            ):
                dense = sample_grid(
                    points.reshape(*config.grid_hw, 2) * scale, scoring_uv
                )
                measurements[name + "_raw_dense_source_px"] = np.linalg.norm(
                    dense - dense_expected, axis=-1
                ).reshape(-1)

            # Verify that the scanner rendered these same raw nodes without refitting.
            replay_nodes = unit_lattice((45, 31))
            delta = sample_grid(
                (selected.reshape(*config.grid_hw, 2) * scale).astype(np.float32),
                replay_nodes,
            ) - sample_grid(reference, replay_nodes)
            replay = distribution(np.linalg.norm(delta, axis=-1).reshape(-1))
            original = recorded[identifier]["grid_error_source_px"]

            if any(abs(replay[key] - original[key]) > 0.002 for key in replay):
                raise AssertionError(
                    "Decoded nodes differ from the frozen scanner result"
                )

            top_correct = retained_labels[..., 0] == labels
            covered = (retained_labels == labels[..., None]).any(dim=-1)
            record = {
                "id": identifier,
                "input_hw": list(image.shape[:2]),
                "composition": composition,
                "true_source_cell_top1_fraction": float(top_correct.float().mean()),
                "true_source_cell_retained_fraction": float(covered.float().mean()),
                "retained_site_within_2_native_px_fraction": float(
                    np.mean(
                        measurements["annotation_nearest_retained_node_source_px"] < 2
                    )
                ),
                "joint_solver": solver[0],
                "raw_nodes_match_completed_scanner": True,
                "measurements": {
                    key: distribution(value) for key, value in measurements.items()
                },
            }
            records.append(record)

            for key, values in measurements.items():
                pooled.setdefault(key, []).append(values.astype(np.float32))

            journal.write(json.dumps(record) + "\n")
            journal.flush()

            if (position + 1) % 21 == 0:
                print(json.dumps({"audited_captures": position + 1}), flush=True)

    current_hashes = {
        name: file_hash(Path(__file__).resolve().parents[1] / name)
        for name in source_hashes
    }

    if (
        source_hashes != current_hashes
        or file_hash(checkpoint) != checkpoint_hash
        or file_hash(manifest) != manifest_hash
    ):
        raise AssertionError("An audit input changed during execution")

    arrays = {key: np.concatenate(value) for key, value in pooled.items()}
    np.savez_compressed(output / "errors.npz", **arrays)
    report = {
        "schema": "oneshotscan-joint-candidate-audit-v1",
        "scope": "post-inference native126 diagnosis; no scanner qualification",
        "qualifies_scanner_accuracy": False,
        "annotation_role": "scoring and explicitly named oracle diagnostics after RGB inference",
        "raw_dense_scope": "bilinear raw grids without topology or unsupported-point penalties",
        "nearest_retained_scope": "independent annotation selection at nodes; not a dense error bound",
        "checkpoint_sha256": checkpoint_hash,
        "training_step": payload["step"],
        "manifest_sha256": manifest_hash,
        "scanner_report_sha256": file_hash(joint_report),
        "source_sha256": source_hashes,
        "captures": len(records),
        "all_raw_nodes_match_completed_scanner": True,
        "summary": {key: distribution(value) for key, value in arrays.items()},
        "per_sample": records,
        "wall_seconds": time.perf_counter() - started,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("REPORT", output / "report.json", flush=True)
    print("SUMMARY", json.dumps(report["summary"]), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--native-rgb-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--joint-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    audit(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
