"""Bounded, deterministic CPU training and geometry-disjoint evaluation."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import platform
import random
import resource
import time

import cv2
import numpy as np
from scipy.optimize import minimize
import torch
from torch.utils.data import DataLoader, Dataset

from flatscan.data import TEST_ONLY_SOURCES, load_sample, read_manifest, write_json
from flatscan.grid import resize_points
from flatscan.losses import detector_loss, make_targets
from flatscan.metrics import detection_metrics
from flatscan.model import (
    DetectorConfig,
    TinyGridDetector,
    load_checkpoint,
    model_resources,
    predict,
    save_checkpoint,
)


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 500
    batch_size: int = 4
    learning_rate: float = 0.002
    seed: int = 7
    threads: int = 2
    log_interval: int = 25
    evaluation_interval: int = 100

    def __post_init__(self) -> None:
        limits = (
            self.steps,
            self.batch_size,
            self.threads,
            self.log_interval,
            self.evaluation_interval,
        )

        if min(limits) < 1 or self.learning_rate <= 0.0:
            raise ValueError("Training limits and learning rate must be positive")


@dataclass(frozen=True)
class DetectorSample:
    image: np.ndarray
    xy: np.ndarray
    visible: np.ndarray
    metadata: dict


class GridDataset(Dataset):
    def __init__(self, manifest_path: str | Path, split: str, config: DetectorConfig):
        self.root = Path(manifest_path).parent
        self.entries = [
            entry for entry in read_manifest(manifest_path) if entry["split"] == split
        ]
        self.config = config
        self.samples = []
        modes = set()

        for entry in self.entries:
            sample = load_sample(self.root / entry["path"])

            if sample.spec != config.spec:
                raise ValueError("Dataset and detector grid shapes differ")

            if sample.metadata["geometry_id"] != entry["geometry_id"]:
                raise ValueError(
                    "Manifest geometry ID disagrees with sample provenance"
                )

            source = sample.metadata.get("source_dataset", "").lower()

            if source != entry.get("source_dataset", "").lower():
                raise ValueError("Manifest source disagrees with sample provenance")

            if source in TEST_ONLY_SOURCES and split != "test":
                raise ValueError(
                    "Benchmark samples are prohibited from training and validation"
                )

            modes.add(sample.metadata["mode"])
            self.samples.append(
                DetectorSample(sample.image, sample.xy, sample.visible, sample.metadata)
            )

        if len(modes) > 1:
            raise ValueError(
                "Material and projector index semantics require separate runs"
            )

        self.mode = next(iter(modes)) if modes else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        size = self.config.image_size
        resized = cv2.resize(sample.image, (size, size), interpolation=cv2.INTER_AREA)
        coordinates = resize_points(sample.xy, sample.image.shape[:2], (size, size))
        image_tensor = torch.from_numpy(
            np.ascontiguousarray(resized.transpose(2, 0, 1))
        )
        return {
            "image": image_tensor,
            "xy": torch.from_numpy(coordinates.astype(np.float32)),
            "visible": torch.from_numpy(sample.visible),
            "id": self.entries[index]["id"],
        }


def validate_checkpoint_manifest(metadata: dict, manifest_path: str | Path) -> None:
    expected = metadata.get("manifest_sha256")
    actual = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()

    if not expected or actual != expected:
        raise ValueError(
            "Calibration and export require the checkpoint's original manifest"
        )


def validate_checkpoint_split(metadata: dict, entries: list[dict], split: str) -> None:
    if split not in {"validation", "test"}:
        return

    if "train_geometries" not in metadata or "validation_geometries" not in metadata:
        raise ValueError("Checkpoint lacks geometry-level split provenance")

    forbidden = set(metadata["train_geometries"])

    if split == "test":
        forbidden.update(metadata["validation_geometries"])

    selected = {entry["geometry_id"] for entry in entries}

    if forbidden & selected:
        raise ValueError("Checkpoint geometry leakage into the evaluation split")


def evaluate_detector(
    model: TinyGridDetector,
    dataset: GridDataset,
    *,
    threshold: float = 0.5,
    tolerance_px: float = 3.0,
    predictor: Callable[[np.ndarray], dict] | None = None,
) -> dict:
    previous_training = model.training
    model.eval()
    per_sample = []
    accepted_errors = []
    raw_errors = []
    total_visible = 0
    total_accepted = 0
    total_correct = 0
    index_errors = 0
    spatial_matches = 0
    confidence_values = []
    success_values = []

    for entry, sample in zip(dataset.entries, dataset.samples, strict=True):
        if predictor is None:
            prediction = predict(model, sample.image)
        else:
            prediction = predictor(sample.image)

        metrics = detection_metrics(
            prediction["xy"],
            prediction["confidence"],
            sample.xy,
            sample.visible,
            threshold=threshold,
            tolerance_px=tolerance_px,
        )
        error = np.linalg.norm(prediction["xy"] - sample.xy, axis=-1)
        accepted = prediction["confidence"] >= threshold
        correct = sample.visible & (error <= tolerance_px)
        accepted_errors.extend(error[sample.visible & accepted].tolist())
        raw_errors.extend(error[sample.visible].tolist())
        confidence_values.extend(prediction["confidence"].tolist())
        success_values.extend(correct.tolist())
        total_visible += int(sample.visible.sum())
        total_accepted += int(accepted.sum())
        total_correct += int((accepted & correct).sum())
        index_errors += metrics["index_errors"]
        spatial_matches += metrics["spatially_matched_nodes"]
        per_sample.append({"id": entry["id"], **metrics})

    model.train(previous_training)
    probabilities = np.asarray(confidence_values)
    successes = np.asarray(success_values, dtype=float)
    summary = {
        "samples": len(dataset),
        "visible_nodes": total_visible,
        "accepted_nodes": total_accepted,
        "localization_median_px": (
            float(np.median(accepted_errors)) if accepted_errors else None
        ),
        "localization_p95_px": (
            float(np.quantile(accepted_errors, 0.95)) if accepted_errors else None
        ),
        "raw_visible_median_px": float(np.median(raw_errors)) if raw_errors else None,
        "raw_visible_p95_px": (
            float(np.quantile(raw_errors, 0.95)) if raw_errors else None
        ),
        "visible_recall_at_tolerance": (
            total_correct / total_visible if total_visible else None
        ),
        "precision_at_tolerance": (
            total_correct / total_accepted if total_accepted else None
        ),
        "spatially_matched_nodes": spatial_matches,
        "index_errors": index_errors,
        "index_error_rate_among_spatial_matches": (
            index_errors / spatial_matches if spatial_matches else None
        ),
        "brier_score": (
            float(np.mean((probabilities - successes) ** 2))
            if len(probabilities)
            else None
        ),
        "threshold": threshold,
        "tolerance_px": tolerance_px,
    }
    return {"summary": summary, "per_sample": per_sample}


def train_detector(
    manifest_path: str | Path,
    output_directory: str | Path,
    detector_config: DetectorConfig = DetectorConfig(),
    training_config: TrainingConfig = TrainingConfig(),
) -> dict:
    output_directory = Path(output_directory)

    if (output_directory / "best.pt").exists():
        raise FileExistsError(
            "Use a new run directory instead of overwriting a checkpoint"
        )

    random.seed(training_config.seed)
    np.random.seed(training_config.seed)
    torch.manual_seed(training_config.seed)
    torch.set_num_threads(training_config.threads)
    torch.use_deterministic_algorithms(True)
    train_data = GridDataset(manifest_path, "train", detector_config)
    validation_data = GridDataset(manifest_path, "validation", detector_config)

    if not len(train_data) or not len(validation_data):
        raise ValueError(
            "Training requires nonempty, geometry-disjoint train and validation splits"
        )

    if train_data.mode != validation_data.mode:
        raise ValueError("Training and validation must share acquisition semantics")

    output_directory.mkdir(parents=True, exist_ok=True)
    model = TinyGridDetector(detector_config)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training_config.learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=training_config.steps,
        eta_min=training_config.learning_rate * 0.05,
    )
    generator = torch.Generator().manual_seed(training_config.seed)
    loader = DataLoader(
        train_data,
        batch_size=training_config.batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    iterator = iter(loader)
    best_score = float("inf")
    best_step = 0
    best_validation = None
    started = time.perf_counter()
    metadata = {
        "training": asdict(training_config),
        "mode": train_data.mode,
        "training_data_kind": (
            "synthetic_smoke"
            if all(
                entry["source_dataset"] == "synthetic-strip"
                for entry in train_data.entries
            )
            else "declared_manifest_sources"
        ),
        "manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        "train_geometries": sorted(
            {entry["geometry_id"] for entry in train_data.entries}
        ),
        "validation_geometries": sorted(
            {entry["geometry_id"] for entry in validation_data.entries}
        ),
        "torch_version": str(torch.__version__),
        "device": "cpu",
    }

    with (output_directory / "training.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, training_config.steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            target = make_targets(batch["xy"], batch["visible"], detector_config)
            output = model(batch["image"])
            loss, components = detector_loss(output, target, detector_config)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()

            if step == 1 or step % training_config.log_interval == 0:
                record = {
                    "step": step,
                    "learning_rate": scheduler.get_last_lr()[0],
                    **components,
                }
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                print(json.dumps(record, allow_nan=False), flush=True)

            if (
                step % training_config.evaluation_interval == 0
                or step == training_config.steps
            ):
                evaluation = evaluate_detector(model, validation_data)
                score = evaluation["summary"]["raw_visible_median_px"]
                write_json(output_directory / "validation-latest.json", evaluation)

                if score is not None and score < best_score:
                    best_score = score
                    best_step = step
                    best_validation = evaluation["summary"]
                    save_checkpoint(
                        output_directory / "best.pt",
                        model,
                        {**metadata, "step": step, "validation": best_validation},
                    )
                    write_json(output_directory / "validation-best.json", evaluation)

    elapsed = time.perf_counter() - started
    save_checkpoint(
        output_directory / "last.pt", model, {**metadata, "step": training_config.steps}
    )
    report = {
        **metadata,
        "detector": detector_config.to_dict(),
        "resources": model_resources(model),
        "duration_seconds": elapsed,
        "best_step": best_step,
        "best_validation": best_validation,
        "train_samples": len(train_data),
        "validation_samples": len(validation_data),
    }
    write_json(output_directory / "run.json", report)
    return report


def calibrate_checkpoint(
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    tolerance_px: float = 3.0,
) -> dict:
    model, metadata = load_checkpoint(checkpoint_path)
    validate_checkpoint_manifest(metadata, manifest_path)
    dataset = GridDataset(manifest_path, "validation", model.config)
    validate_checkpoint_split(metadata, dataset.entries, "validation")
    logits = []
    successes = []

    for sample in dataset.samples:
        prediction = predict(model, sample.image)
        probability = np.clip(prediction["confidence"], 1e-6, 1.0 - 1e-6)
        logits.extend(np.log(probability / (1.0 - probability)).tolist())
        error = np.linalg.norm(prediction["xy"] - sample.xy, axis=-1)
        successes.extend((sample.visible & (error <= tolerance_px)).tolist())

    logits = np.asarray(logits)
    successes = np.asarray(successes, dtype=float)

    if not len(logits) or len(np.unique(successes)) < 2:
        raise ValueError(
            "Calibration needs both successful and failed validation detections"
        )

    def objective(parameters: np.ndarray) -> float:
        temperature = np.exp(parameters[0])
        adjusted = logits / temperature + parameters[1]
        nll = np.mean(np.logaddexp(0.0, adjusted) - successes * adjusted)
        return float(nll + 0.001 * np.sum(parameters**2))

    result = minimize(
        objective, np.zeros(2), method="L-BFGS-B", bounds=[(-3, 3), (-8, 8)]
    )

    if not result.success:
        raise RuntimeError("Confidence calibration did not converge")

    temperature = float(np.exp(result.x[0]))
    bias = float(result.x[1])
    before = 1.0 / (1.0 + np.exp(-logits))
    after = 1.0 / (1.0 + np.exp(-(logits / temperature + bias)))
    report = {
        "split": "validation",
        "nodes": len(logits),
        "successes": int(successes.sum()),
        "tolerance_px": tolerance_px,
        "temperature_factor": temperature,
        "bias_adjustment": bias,
        "brier_before": float(np.mean((before - successes) ** 2)),
        "brier_after": float(np.mean((after - successes) ** 2)),
        "fit_scope": "validation only; evaluate calibration on the untouched test split",
    }
    calibrated_config = replace(
        model.config,
        confidence_temperature=model.config.confidence_temperature * temperature,
        confidence_bias=model.config.confidence_bias / temperature + bias,
    )
    calibrated = TinyGridDetector(calibrated_config)
    calibrated.load_state_dict(model.state_dict())
    save_checkpoint(output_path, calibrated, {**metadata, "calibration": report})
    return report


def benchmark_torch(
    model: TinyGridDetector,
    *,
    warmup: int = 5,
    repeats: int = 30,
    threads: int = 2,
) -> dict:
    if min(warmup, repeats, threads) < 1:
        raise ValueError("Benchmark limits must be positive")

    torch.set_num_threads(threads)
    model.eval()
    image = torch.zeros(1, 3, model.config.image_size, model.config.image_size)
    timings = []

    with torch.no_grad():
        for _ in range(warmup):
            model(image)

        for _ in range(repeats):
            started = time.perf_counter_ns()
            model(image)
            timings.append((time.perf_counter_ns() - started) / 1e6)

    return {
        "runtime": "pytorch-cpu",
        "machine": platform.machine(),
        "system": platform.system(),
        "threads": threads,
        "batch_size": 1,
        "warmup": warmup,
        "repeats": repeats,
        "median_ms": float(np.median(timings)),
        "p95_ms": float(np.quantile(timings, 0.95)),
        "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / 1024.0,
        "scope": "model forward only; excludes preprocessing, decoding, and resampling",
        "mobile_hardware": False,
    }
