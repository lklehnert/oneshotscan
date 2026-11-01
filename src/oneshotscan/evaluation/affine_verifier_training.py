"""Fit local RGB evidence verification with capture-separated training calibration."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
from scipy.stats import rankdata
import torch
from torch.nn import functional as F

from oneshotscan.data.affine_verifier_data import file_sha256
from oneshotscan.data.rgb_data import safe_path
from oneshotscan.geometry.affine_verifier import (
    AffineObservationVerifier,
    AffineVerifierConfig,
    load_affine_verifier,
    save_affine_verifier,
)


def load_observation_data(reports):
    blocks = {name: [] for name in ("patches", "metadata", "labels")}
    identifiers, sources, identities = [], [], []
    seen = set()
    shared = None

    for path in map(Path, reports):
        report = json.loads(path.read_text())
        settings = {
            key: report[key]
            for key in (
                "schema",
                "manifest_sha256",
                "seed",
                "maximum_motifs",
                "maximum_pairs_per_capture",
                "good_relative_affine_error",
                "sources_sha256",
            )
        }

        if report.get("complete") is not True:
            raise ValueError("Training requires completed observation preparations")

        if shared is not None and settings != shared:
            raise ValueError("Observation shards have different preparation identities")

        shared = settings
        identities.append({"path": str(path), "sha256": file_sha256(path)})

        for record in report["records"]:
            identifier = record["id"]

            if record.get("split") != "train" or identifier in seen:
                raise ValueError("Observation records must be unique training captures")

            seen.add(identifier)

            if "path" not in record:
                continue

            source = record["source_dataset"]

            if source not in {"doc3d", "uvdoc-raw"}:
                raise ValueError("Observation learning permits only Doc3D and UVDoc")

            array_path = safe_path(path.parent, record["path"])

            if file_sha256(array_path) != record["sha256"]:
                raise ValueError("Observation arrays changed after preparation")

            with np.load(array_path, allow_pickle=False) as arrays:
                patches = arrays["patches"].copy()
                metadata = arrays["metadata"].copy()
                labels = arrays["labels"].copy()
                errors = arrays["relative_affine_error"].copy()

            count = len(labels)

            if (
                patches.dtype != np.uint8
                or patches.shape != (count, 8, 48, 48)
                or metadata.shape != (count, 20)
                or labels.shape != (count,)
                or errors.shape != (count,)
                or record.get("pairs") != count
                or count > shared["maximum_pairs_per_capture"]
                or not np.isfinite(metadata).all()
                or not np.isfinite(errors).all()
                or not np.array_equal(
                    labels, errors <= shared["good_relative_affine_error"]
                )
            ):
                raise ValueError(
                    "Observation cache has inconsistent features or labels"
                )

            for name, values in (
                ("patches", patches),
                ("metadata", metadata),
                ("labels", labels),
            ):
                blocks[name].append(values)

            identifiers.extend([identifier] * count)
            sources.extend([source] * count)

    if not blocks["labels"]:
        raise ValueError("No supported training observations were prepared")

    return {
        **{name: np.concatenate(values) for name, values in blocks.items()},
        "ids": np.asarray(identifiers),
        "sources": np.asarray(sources),
        "report_identities": identities,
        "preparation": shared,
        "selected_capture_count": len(seen),
    }


def capture_partitions(identifiers, sources, *, seed=5711):
    """Hold out whole capture IDs within training data; shapes may still overlap."""
    identifiers, sources = np.asarray(identifiers), np.asarray(sources)

    if (
        identifiers.ndim != 1
        or sources.shape != identifiers.shape
        or not len(identifiers)
        or not np.isin(sources, ["doc3d", "uvdoc-raw"]).all()
    ):
        raise ValueError("Calibration requires matching training capture/source arrays")

    calibration_ids = set()

    for source in ("doc3d", "uvdoc-raw"):
        available = sorted(set(identifiers[sources == source]))

        if len(available) < 2:
            raise ValueError(
                "Capture-separated calibration needs both training sources"
            )

        ordered = sorted(
            available,
            key=lambda identifier: hashlib.sha256(
                f"{seed}:{identifier}".encode()
            ).hexdigest(),
        )
        calibration_ids.update(ordered[: max(1, len(ordered) // 5)])

    calibration = np.asarray(
        [identifier in calibration_ids for identifier in identifiers]
    )
    return np.flatnonzero(~calibration), np.flatnonzero(calibration)


def classification_metrics(probabilities, labels, threshold=0.5):
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=float)

    if (
        probabilities.ndim != 1
        or labels.shape != probabilities.shape
        or not len(labels)
        or not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
        or not np.isin(labels, [0, 1]).all()
    ):
        raise ValueError(
            "Classification metrics require finite probabilities and labels"
        )

    selected = probabilities >= threshold
    positive = labels == 1
    true_positive = int((selected & positive).sum())
    precision = true_positive / max(int(selected.sum()), 1)
    recall = true_positive / max(int(positive.sum()), 1)
    denominator = 0.25 * precision + recall
    f_half = 1.25 * precision * recall / denominator if denominator else 0.0
    clipped = np.clip(probabilities, 1e-7, 1 - 1e-7)
    positive_count = int(positive.sum())
    negative_count = len(labels) - positive_count
    auc = None

    if positive_count and negative_count:
        ranks = rankdata(probabilities)
        auc = float(
            (ranks[positive].sum() - positive_count * (positive_count + 1) / 2)
            / (positive_count * negative_count)
        )

    return {
        "observations": len(labels),
        "good_observations": positive_count,
        "selected": int(selected.sum()),
        "precision": precision,
        "recall": recall,
        "f_half": f_half,
        "roc_auc": auc,
        "brier": float(np.square(probabilities - labels).mean()),
        "nll": float(
            -(labels * np.log(clipped) + (1 - labels) * np.log1p(-clipped)).mean()
        ),
        "threshold": float(threshold),
    }


def choose_threshold(probabilities, labels):
    candidates = [
        classification_metrics(probabilities, labels, threshold)
        for threshold in np.linspace(0.05, 0.99, 95)
    ]
    return max(candidates, key=lambda row: (row["f_half"], row["threshold"]))


def untrained_cycle_rule(metadata):
    affine = metadata[:, :4].reshape(-1, 2, 2)
    return (
        (metadata[:, 12] >= 0.97)
        & (metadata[:, 13] <= 0.5)
        & (metadata[:, 14] > 0)
        & (metadata[:, 15] <= 0.5)
        & (np.linalg.det(affine) > 1e-8)
        & (np.linalg.cond(affine) <= 20)
    ).astype(np.float32)


def predict_cached(model, data, indices, *, batch_size=256):
    device = next(model.parameters()).device
    values = []
    model.eval()

    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            patches = (
                torch.as_tensor(data["patches"][selected], device=device).float() / 255
            )
            metadata = torch.as_tensor(data["metadata"][selected], device=device)
            values.append(model(patches, metadata).sigmoid().cpu().numpy())

    return np.concatenate(values)


def train(
    reports,
    output,
    *,
    steps=6000,
    batch=128,
    seed=5711,
    device="cuda",
    resume=False,
    registration_only=False,
):
    if type(steps) is not int or steps < 1 or type(batch) is not int or batch < 2:
        raise ValueError("Verifier training needs positive steps and a batch >= 2")

    output = Path(output)
    data = load_observation_data(reports)
    training, calibration = capture_partitions(data["ids"], data["sources"], seed=seed)

    for indices in (training, calibration):
        if not 0 < data["labels"][indices].sum() < len(indices):
            raise ValueError(
                "Both capture partitions need positive and negative observations"
            )

    torch.set_num_threads(4)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    generator = torch.Generator().manual_seed(seed + 1)
    config = AffineVerifierConfig(use_rgb_context=not registration_only)
    model = AffineObservationVerifier(config).to(device)
    initial_parameters = hashlib.sha256()

    for name, value in model.state_dict().items():
        initial_parameters.update(name.encode())
        initial_parameters.update(value.detach().cpu().numpy().tobytes())

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
    package = Path(__file__).resolve().parents[1]
    identity = {
        "schema": "oneshotscan-affine-verifier-fit-v1",
        "reports": data["report_identities"],
        "preparation": data["preparation"],
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "model": asdict(model.config),
        "initial_parameter_sha256": initial_parameters.hexdigest(),
        "variant": "registration-only" if registration_only else "RGB-context",
        "objective": "unweighted Bernoulli NLL of measured affine compatibility",
        "training_ids": sorted(set(data["ids"][training])),
        "calibration_ids": sorted(set(data["ids"][calibration])),
        "calibration_unit": "capture IDs within training split; shape leakage is not excluded",
        "source_sha256": {
            name: file_sha256(package / name)
            for name in (
                "evaluation/affine_verifier_training.py",
                "geometry/affine_verifier.py",
                "geometry/affine_observations.py",
            )
        },
    }
    identity_hash = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    initial_step, best_nll, previous_wall = 0, float("inf"), 0.0
    checkpoint = output / "training-last.pt"

    if resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)

        if saved["identity_sha256"] != identity_hash:
            raise ValueError(
                "Verifier resume identity does not match the frozen experiment"
            )

        if (output / "summary.json").exists():
            raise ValueError("The verifier trial is complete and must not be resumed")

        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["generator"])
        initial_step, best_nll = saved["step"], saved["best_nll"]
        previous_wall = saved["training_wall_seconds"]
    else:
        if output.exists():
            raise ValueError(
                "Preserve the existing trial; explicitly verify any resume"
            )

        output.mkdir(parents=True)
        (output / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")

    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()

    for step in range(initial_step + 1, steps + 1):
        model.train()
        positions = torch.randint(len(training), (batch,), generator=generator).numpy()
        selected = training[positions]
        patches = (
            torch.as_tensor(data["patches"][selected], device=device).float() / 255
        )
        metadata = torch.as_tensor(data["metadata"][selected], device=device)
        labels = torch.as_tensor(data["labels"][selected], device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(patches, metadata), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        learning_rate = 0.00003 + 0.00027 * (1 + math.cos(math.pi * step / steps)) / 2

        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        optimizer.step()

        if step % 500 == 0 or step == steps:
            probabilities = predict_cached(model, data, calibration)
            measured = classification_metrics(
                probabilities, data["labels"][calibration]
            )
            record = {
                "step": step,
                "training_minibatch_nll": float(loss.detach()),
                **measured,
            }
            print(json.dumps(record), flush=True)

            if measured["nll"] < best_nll:
                best_nll = measured["nll"]
                save_affine_verifier(
                    output / "best.pt",
                    model,
                    {"identity_sha256": identity_hash, "step": step},
                )

            temporary = checkpoint.with_suffix(".tmp")
            torch.save(
                {
                    "identity_sha256": identity_hash,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "generator": generator.get_state(),
                    "step": step,
                    "best_nll": best_nll,
                    "training_wall_seconds": previous_wall
                    + time.perf_counter()
                    - started,
                },
                temporary,
            )
            temporary.replace(checkpoint)

    best, metadata = load_affine_verifier(output / "best.pt", device=device)
    probabilities = predict_cached(best, data, calibration)
    calibrated = choose_threshold(probabilities, data["labels"][calibration])
    baseline = classification_metrics(
        untrained_cycle_rule(data["metadata"][calibration]), data["labels"][calibration]
    )
    metadata.update(
        threshold=calibrated["threshold"],
        threshold_selection="highest F0.5 on capture-separated training calibration",
        calibration=calibrated,
        untrained_cycle_rule=baseline,
    )
    save_affine_verifier(output / "best.pt", best, metadata)
    summary = {
        "identity": identity,
        "identity_sha256": identity_hash,
        "complete": True,
        "completed_steps": steps,
        "scope": "local observation classification within training data; no scanner accuracy",
        "cached_captures": len(set(data["ids"])),
        "selected_captures": data["selected_capture_count"],
        "observations": len(data["labels"]),
        "calibration": calibrated,
        "untrained_cycle_rule": baseline,
        "best_checkpoint_sha256": file_sha256(output / "best.pt"),
        "resources": {
            "device": (
                torch.cuda.get_device_name()
                if str(device).startswith("cuda")
                else "cpu"
            ),
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated()
                if str(device).startswith("cuda")
                else 0
            ),
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "training_wall_seconds": previous_wall + time.perf_counter() - started,
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY", output / "summary.json", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=5711)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--registration-only", action="store_true")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
