"""Known-view training-only diagnostic after the failed adaptation capacity gate."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import file_hash
from oneshotscan.evaluation.meta_adaptation_control import (
    compare_training_controls,
    prepare_data,
    score_predictions,
    state_hash,
    training_draw,
)
from oneshotscan.geometry.meta_adaptation import (
    adapt_parameters,
    functional_prediction,
    homography_view,
    load_adaptation_model,
    probe_homography,
    transform_positions,
)


SHIFT_SEEDS = (11003, 11009, 11027, 11047)


def verify_disjoint_probes(summaries, shift_seeds):
    if (
        not shift_seeds
        or len(set(shift_seeds)) != len(shift_seeds)
        or any(type(seed) is not int or not 0 <= seed < 2**63 for seed in shift_seeds)
    ):
        raise ValueError("Held-out transformations require distinct bounded seeds")

    for summary in summaries:
        used = {summary["adaptation"]["probe_seed"]}
        sources = [sample["source_dataset"] for sample in summary["data"]["samples"]]

        for step in range(1, summary["steps"] + 1):
            _, _, seeds = training_draw(step, sources, summary["seed"])
            used.update(int(seed) for seed in seeds)

        if used.intersection(shift_seeds):
            raise ValueError("A held-out view reuses a training or evaluation probe")


def restore_prediction(prediction, shift_matrix):
    mapping, aspect = prediction
    restored = transform_positions(mapping, np.linalg.inv(shift_matrix))
    return restored[0].detach().cpu().numpy(), float(aspect[0].detach().cpu())


def score_shifted_model(model, prepared, fine, ids, config, device, shift_seeds):
    previous_mode = model.training
    initial_state = state_hash(model)
    model.eval()
    before, after, expanded_ids, expanded_fine, diagnostics = [], [], [], [], []
    target_indices = []
    query_hash = hashlib.sha256()
    inner_matrix = probe_homography(config.probe_seed)

    try:
        for index, identifier in enumerate(ids):
            image = prepared[0][index : index + 1].to(device)

            for seed in shift_seeds:
                shift_matrix = probe_homography(seed)
                query = homography_view(image, shift_matrix)
                query_hash.update(query.detach().cpu().contiguous().numpy().tobytes())

                with torch.enable_grad():
                    adapted = adapt_parameters(model, query, inner_matrix, config)

                with torch.no_grad():
                    prediction = functional_prediction(
                        model, adapted.parameters, adapted.buffers, query
                    )

                before.append(
                    restore_prediction(adapted.before_prediction, shift_matrix)
                )
                after.append(restore_prediction(prediction, shift_matrix))
                expanded_ids.append(f"{identifier}#shift-{seed}")
                expanded_fine.append(fine[index])
                target_indices.append(index)
                diagnostics.append(
                    {
                        "id": str(identifier),
                        "shift_seed": seed,
                        "fast_parameter_delta_norm": float(
                            adapted.diagnostics["fast_parameter_delta_norm"].cpu()
                        ),
                    }
                )
    finally:
        model.train(previous_mode)

    if state_hash(model) != initial_state:
        raise RuntimeError("A disposable query update changed the base learner")

    expanded = (None, prepared[1][target_indices], prepared[2][target_indices])
    return {
        "before": score_predictions(before, expanded, expanded_fine, expanded_ids),
        "after": score_predictions(after, expanded, expanded_fine, expanded_ids),
        "queries": len(expanded_ids),
        "query_rgb_sha256": query_hash.hexdigest(),
        "diagnostics": diagnostics,
        "base_state_unchanged": True,
        "inference_geometry_annotation_access": False,
        "cross_image_parameter_carryover": False,
    }


def compare_shift_scores(meta, joint):
    if (
        meta["queries"] != joint["queries"]
        or meta["query_rgb_sha256"] != joint["query_rgb_sha256"]
    ):
        raise ValueError("Known-view scores require identical generated queries")

    after = meta["after"]["dense_analysis640_px"]
    comparators = (
        meta["before"]["dense_analysis640_px"],
        joint["before"]["dense_analysis640_px"],
        joint["after"]["dense_analysis640_px"],
    )
    supported = all(
        after[key] < comparator[key]
        for key in ("median", "p95")
        for comparator in comparators
    )
    return {
        "diagnostic_support": bool(supported),
        "requirements": "meta after median and p95 lower than meta before and both joint arms",
        "qualifies_scanner_accuracy": False,
        "original_capacity_gate_replaced": False,
    }


def training_source_hashes():
    package = Path(__file__).parents[1]
    return {
        "training": file_hash(package / "evaluation/meta_adaptation_control.py"),
        "adaptation": file_hash(package / "geometry/meta_adaptation.py"),
        "learner": file_hash(package / "geometry/cyclic_equivariance.py"),
    }


def evaluate(data, manifest, meta_directory, joint_directory, output, *, device="cuda"):
    directories = {"meta": Path(meta_directory), "joint": Path(joint_directory)}
    summaries = {
        regime: json.loads((path / "summary.json").read_text())
        for regime, path in directories.items()
    }
    capacity = compare_training_controls(summaries["meta"], summaries["joint"])

    if any(
        summary["source_sha256"] != training_source_hashes()
        for summary in summaries.values()
    ):
        raise ValueError(
            "The diagnostic implementation differs from the trained source"
        )

    verify_disjoint_probes(tuple(summaries.values()), SHIFT_SEEDS)
    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("The known-view diagnostic requires a fresh output")

    if device not in ("cpu", "cuda") or (
        device == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError("The requested diagnostic device is unavailable")

    scores, model_hashes = {}, {}
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False

    for regime, directory in directories.items():
        model_path = directory / "model.pt"
        summary = summaries[regime]
        model, config, saved_regime = load_adaptation_model(model_path)

        if (
            saved_regime != regime
            or asdict(model.config) != summary["learner"]
            or asdict(config) != summary["adaptation"]
            or file_hash(model_path) != summary["model_sha256"]
            or state_hash(model) != summary["final_state_sha256"]
        ):
            raise ValueError("A trained learner no longer matches its completed report")

        prepared, ids, fine, identity = prepare_data(data, manifest, model.config)
        prepared_hash = hashlib.sha256(prepared[0].numpy().tobytes()).hexdigest()

        if (
            identity != summary["data"]
            or prepared_hash != summary["prepared_rgb_sha256"]
        ):
            raise ValueError(
                "The known-view input differs from the frozen training data"
            )

        scores[regime] = score_shifted_model(
            model.to(device), prepared, fine, ids, config, device, SHIFT_SEEDS
        )
        model_hashes[regime] = file_hash(model_path)

    comparison = compare_shift_scores(scores["meta"], scores["joint"])
    report = {
        "schema": "oneshotscan-meta-adaptation-known-view-probe-v1",
        "complete": True,
        "qualifies_scanner_accuracy": False,
        "frame": "original analysis640 coordinates after undoing the known query transform",
        "scope": "eight training captures, four new image-plane views each; no new paper shapes",
        "shift_seeds": list(SHIFT_SEEDS),
        "shift_seeds_disjoint_from_training_probes": True,
        "original_capacity_comparison": capacity,
        "scores": scores,
        "comparison": comparison,
        "model_sha256": model_hashes,
        "source_sha256": file_hash(Path(__file__)),
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
    }
    output.mkdir()
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--meta-directory", type=Path, required=True)
    parser.add_argument("--joint-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    arguments = parser.parse_args()
    evaluate(**vars(arguments))


if __name__ == "__main__":
    main()
