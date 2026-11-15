"""Replay the completed development evidence without fitting or chart selection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oneshotscan.data.io import write_json
from oneshotscan.geometry.rgb_grid import RGBGridPredictor
from research.raw_v3_learning.data import TrainingCorpus
from research.raw_v3_learning.fine_tune import fixed_chart_errors
from research.raw_v3_learning.predictor import sha256
from research.raw_v3_robust.predictor import RobustGridPredictor, selected_checkpoint


def audit(run, data, destination):
    selected, config, selection = selected_checkpoint(run)
    corpus = TrainingCorpus(data)
    ids = [record["id"] for record in corpus.development]
    scale = np.array([487, 711], dtype=float) / 2
    targets = [
        (corpus.target(record).numpy().transpose(1, 2, 0).astype(float) + 1) * scale
        for record in corpus.development
    ]
    published = RGBGridPredictor("artifacts/models/uvdoc.pkl", device="cpu")
    initial = {
        name: tensor.detach().clone()
        for name, tensor in published.model.state_dict().items()
    }
    intervals = []
    for step in range(0, 2001, 500):
        directory = run / f"development-{step:05d}"
        report = json.loads((directory / "report.json").read_text())
        with np.load(directory / "predictions.npz", allow_pickle=False) as saved:
            if saved["ids"].tolist() != ids:
                raise ValueError("Development prediction identities changed")

            predictions = saved["normalized_xy"].copy()

        if predictions.shape != (64, 45, 31, 2):
            raise ValueError("Incorrect development query population")

        errors, failures = [], []
        for prediction, target in zip(predictions, targets, strict=True):
            error, failure = fixed_chart_errors(
                (prediction.astype(float) + 1) * scale, target
            )
            errors.append(error)
            failures.append(failure)

        values = np.stack(errors)
        with np.load(directory / "errors.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["ids"], ids)
            np.testing.assert_array_equal(saved["errors"], values)

        expected = {
            "median_px": float(np.median(values)),
            "p95_px": float(np.quantile(values, 0.95)),
            "selection_mean_capture_median_px": float(
                np.median(values, axis=(1, 2)).mean()
            ),
            "rejected": sum(failure is not None for failure in failures),
        }
        for key, value in expected.items():
            if value != report[key]:
                raise ValueError(f"Development aggregate changed: step {step}, {key}")

        for index, row in enumerate(report["per_sample"]):
            if row != {
                "id": ids[index],
                "median_px": float(np.median(values[index])),
                "failure": failures[index],
            }:
                raise ValueError("Development per-capture score changed")

        checkpoint = run / f"step-{step:05d}.pt"
        unsafe = torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint)
        if unsafe:
            raise ValueError(f"Unexpected checkpoint globals: {unsafe}")

        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload["step"] != step or payload["config"] != config:
            raise ValueError("Checkpoint payload identity changed")

        # Strictly validate every model, not just names found in the checkpoint.
        published.model.load_state_dict(payload["model_state"], strict=True)
        changed = sum(
            not torch.equal(tensor, initial[name])
            for name, tensor in payload["model_state"].items()
        )
        if step == 0 and changed:
            raise ValueError("Untrained control is not the pinned published model")

        intervals.append(
            {
                "step": step,
                **expected,
                "checkpoint_sha256": sha256(checkpoint),
                "unsafe_globals": unsafe,
                "changed_parameter_tensors": changed,
                "predictions_sha256": sha256(directory / "predictions.npz"),
                "errors_sha256": sha256(directory / "errors.npz"),
            }
        )

    predictor = RobustGridPredictor(run, device="cpu")
    if predictor.checkpoint_sha256 != sha256(selected):
        raise ValueError(
            "Research predictor did not load the globally selected weights"
        )

    result = {
        "complete": True,
        "all_five_intervals_and_320_capture_records_replayed": True,
        "all_fixed_chart_errors_recomputed": True,
        "all_checkpoints_weights_only_and_strictly_loaded": True,
        "step_zero_is_published_control": True,
        "selection": selection,
        "predictor_receipt": predictor.receipt,
        "intervals": intervals,
        "source_sha256": sha256(__file__),
        "scope": "Consumed additional-training development only; no regression or generalization claim",
    }
    write_json(destination, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    arguments = parser.parse_args()
    audit(arguments.run, arguments.data, arguments.report)
