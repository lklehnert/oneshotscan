"""Bounded CPU/GPU training and geometry-disjoint quality evaluation."""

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
from scipy.special import expit
import torch
from torch.utils.data import DataLoader, Dataset

from oneshotscan.markers.augmentation import (
    augment_capture,
    augment_photometry,
    fixed_validation_exposure,
)
from oneshotscan.data.io import (
    TEST_ONLY_SOURCES,
    load_sample,
    read_manifest,
    read_rgb,
    write_json,
)
from oneshotscan.geometry.grid import resize_points
from oneshotscan.markers.input_encoding import (
    encode_reference_tokens,
    input_preprocessing_receipt,
    prepare_detector_image,
)
from oneshotscan.markers.quantization import configure_fake_quantization
from oneshotscan.markers.resolution import scaled_context_dilations
from oneshotscan.markers.losses import detector_loss, make_targets
from oneshotscan.evaluation.metrics import detection_metrics
from oneshotscan.markers.model import (
    DetectorConfig,
    TinyGridDetector,
    decode_torch,
    load_checkpoint,
    model_resources,
    predict,
    save_checkpoint,
    sample_tensor_field,
)


TRAINING_SOURCES = frozenset({"doc3d", "uvdoc", "uvdoc-raw"})


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 500
    batch_size: int = 4
    learning_rate: float = 0.002
    seed: int = 7
    threads: int = 2
    log_interval: int = 25
    evaluation_interval: int = 100
    device: str = "cpu"
    gpu_memory_fraction: float = 0.6
    selection_metric: str = "raw_visible_p95_px"
    augment: bool = False
    photometric_augment: bool = False
    initial_checkpoint: str | None = None
    quantization_aware: bool = False
    peak_margin_weight: float = 0.0
    freeze_batch_norm: bool = False
    native_input: bool = False
    accumulation_steps: int = 1
    allow_resolution_change: bool = False
    scale_context_with_resolution: bool = False
    initialize_global_detail: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.accumulation_steps, int) or isinstance(
            self.accumulation_steps, bool
        ):
            raise ValueError("Accumulation steps must be a positive integer")

        limits = (
            self.steps,
            self.batch_size,
            self.threads,
            self.log_interval,
            self.evaluation_interval,
            self.accumulation_steps,
        )

        if min(limits) < 1 or self.learning_rate <= 0.0:
            raise ValueError("Training limits and learning rate must be positive")

        if not np.isfinite(self.peak_margin_weight) or self.peak_margin_weight < 0:
            raise ValueError("Peak margin weight must be finite and nonnegative")

        if self.augment and self.photometric_augment:
            raise ValueError("Select full or photometric-only augmentation, not both")

        if self.native_input and self.augment:
            raise ValueError(
                "Native-input training currently uses photometric-only augmentation"
            )

        if self.allow_resolution_change and (
            not self.native_input or self.initial_checkpoint is None
        ):
            raise ValueError(
                "Resolution transfer requires native input and an initializer"
            )

        if self.scale_context_with_resolution and not self.allow_resolution_change:
            raise ValueError("Context scaling requires explicit resolution transfer")

        if self.initialize_global_detail and (
            not self.allow_resolution_change or self.scale_context_with_resolution
        ):
            raise ValueError(
                "Global/detail initialization needs resolution transfer with fixed context"
            )

        if self.quantization_aware and self.initial_checkpoint is None:
            raise ValueError(
                "Fake-quantization fine-tuning needs an initial checkpoint"
            )

        if self.device not in {"cpu", "cuda"}:
            raise ValueError("Training device must be cpu or cuda")

        if not 0.0 < self.gpu_memory_fraction <= 1.0:
            raise ValueError("GPU memory fraction must be in (0, 1]")

        if self.selection_metric not in {
            "raw_visible_median_px",
            "raw_visible_p95_px",
            "worst_photometric_p95_px",
            "worst_photometric_failure_rate_3px",
            "worst_photometric_pitch_relative_p95",
        }:
            raise ValueError("Unknown checkpoint quality-selection metric")


@dataclass(frozen=True)
class DetectorSample:
    image: np.ndarray
    xy: np.ndarray
    visible: np.ndarray
    metadata: dict
    neighbor_targets: np.ndarray | None = None
    neighbor_mask: np.ndarray | None = None
    pitch_xy: np.ndarray | None = None
    pitch_vectors: np.ndarray | None = None
    pitch_mask: np.ndarray | None = None
    metric_hw: tuple[int, int] | None = None


class GridDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        config: DetectorConfig,
        *,
        augmentation_seed: int | None = None,
        augmentation_kind: str = "full",
        degraded_validation: bool = False,
        native_input: bool = False,
    ):
        if (
            native_input
            and augmentation_seed is not None
            and augmentation_kind == "full"
        ):
            raise ValueError(
                "Native-input training currently uses photometric-only augmentation"
            )

        if augmentation_seed is not None and split != "train":
            raise ValueError("Augmentation is restricted to the training split")

        if augmentation_kind not in {"full", "photometric"}:
            raise ValueError("Unknown training augmentation kind")

        if degraded_validation and (
            split != "validation" or augmentation_seed is not None
        ):
            raise ValueError("Fixed degraded evaluation is validation-only")

        if (
            config.topology_output != "global"
            and augmentation_seed is not None
            and augmentation_kind == "full"
        ):
            raise ValueError(
                "Local pitch currently supports photometric augmentation only"
            )

        self.augmentation_kind = augmentation_kind
        self.degraded_validation = degraded_validation
        self.native_input = native_input
        self.rng = (
            np.random.default_rng(augmentation_seed)
            if augmentation_seed is not None
            else None
        )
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

            neighbor_targets = None
            neighbor_mask = None
            pitch_xy = None
            pitch_vectors = None
            pitch_mask = None

            if config.topology_output != "global":
                from oneshotscan.markers.local_pitch import (
                    dense_pitch_targets,
                    interior_pitch_supervision,
                )

                if source not in {"uvdoc", "uvdoc-raw"}:
                    raise ValueError(
                        "Local-pitch supervision requires UVDoc dense labels"
                    )

                annotation = self.root / "dense_annotations" / (entry["id"] + ".npz")

                with np.load(annotation, allow_pickle=False) as arrays:
                    dense_xy = arrays["xy"]

                neighbor_targets, neighbor_mask = dense_pitch_targets(
                    dense_xy,
                    np.asarray(sample.metadata["selected_rows"]),
                    np.asarray(sample.metadata["selected_cols"]),
                    sample.xy,
                    sample.image.shape[:2],
                    (config.image_size, config.image_size),
                )

                if config.topology_output == "dense-pitch":
                    pitch_xy, pitch_vectors, pitch_mask = interior_pitch_supervision(
                        dense_xy,
                        np.asarray(sample.metadata["selected_rows"]),
                        np.asarray(sample.metadata["selected_cols"]),
                        sample.image.shape[:2],
                        (config.image_size, config.image_size),
                    )

            image = sample.image
            xy = sample.xy
            metric_hw = None

            if native_input:
                identifier = entry["id"]

                if Path(identifier).name != identifier or identifier in {".", ".."}:
                    raise ValueError("Native input needs a plain capture identifier")

                native = self.root / "native/samples/uv" / (identifier + ".png")

                if not native.resolve().is_relative_to(self.root.resolve()):
                    raise ValueError("Native input must remain inside the dataset root")

                if not native.is_file():
                    raise FileNotFoundError(
                        f"Native marker image is required: {native}"
                    )

                metric_hw = sample.image.shape[:2]
                image = prepare_detector_image(read_rgb(native), config.image_size)
                xy = resize_points(sample.xy, metric_hw, image.shape[:2])

            modes.add(sample.metadata["mode"])
            self.samples.append(
                DetectorSample(
                    image,
                    xy,
                    sample.visible,
                    sample.metadata,
                    neighbor_targets,
                    neighbor_mask,
                    pitch_xy,
                    pitch_vectors,
                    pitch_mask,
                    metric_hw,
                )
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
        resized = prepare_detector_image(sample.image, size)
        coordinates = resize_points(sample.xy, sample.image.shape[:2], (size, size))
        visible = sample.visible.copy()
        spatial_scale = (
            np.array([size, size]) / np.asarray(sample.metric_hw[::-1])
            if sample.metric_hw is not None
            else np.ones(2)
        )

        if self.rng is not None:
            augmentation_rng = self.rng

            if self.native_input:
                # Noise-array size must not change the next item's exposure draw.
                augmentation_rng = np.random.default_rng(
                    self.rng.integers(0, np.iinfo(np.int64).max)
                )

            if self.augmentation_kind == "photometric":
                resized = augment_photometry(
                    resized, augmentation_rng, spatial_scale_xy=spatial_scale
                )
            else:
                resized, coordinates, visible = augment_capture(
                    resized, coordinates, visible, augmentation_rng
                )

        if self.degraded_validation:
            resized = fixed_validation_exposure(resized, spatial_scale_xy=spatial_scale)

        if self.config.reference_tokens:
            resized = encode_reference_tokens(resized)

        image_tensor = torch.from_numpy(
            np.ascontiguousarray(resized.transpose(2, 0, 1))
        )
        result = {
            "image": image_tensor,
            "xy": torch.from_numpy(coordinates.astype(np.float32)),
            "visible": torch.from_numpy(visible),
            "id": self.entries[index]["id"],
        }

        if sample.metric_hw is not None:
            result["confidence_scale_xy"] = torch.tensor(
                np.asarray(sample.metric_hw[::-1]) / size, dtype=torch.float32
            )

        if sample.neighbor_targets is not None:
            result["neighbor_targets"] = torch.from_numpy(
                sample.neighbor_targets.copy()
            )
            result["neighbor_mask"] = torch.from_numpy(sample.neighbor_mask.copy())

        if sample.pitch_xy is not None:
            result["pitch_xy"] = torch.from_numpy(sample.pitch_xy.copy())
            result["pitch_vectors"] = torch.from_numpy(sample.pitch_vectors.copy())
            result["pitch_mask"] = torch.from_numpy(sample.pitch_mask.copy())

        return result

    def evaluation_sample(self, sample: DetectorSample) -> DetectorSample:
        """Apply deterministic evaluation conditions independently of train RNG."""
        if not self.degraded_validation:
            return sample

        size = self.config.image_size
        resized = cv2.resize(sample.image, (size, size), interpolation=cv2.INTER_AREA)
        spatial_scale = (
            np.array([size, size]) / np.asarray(sample.metric_hw[::-1])
            if sample.metric_hw is not None
            else np.ones(2)
        )
        return replace(
            sample,
            image=fixed_validation_exposure(resized, spatial_scale_xy=spatial_scale),
            xy=resize_points(sample.xy, sample.image.shape[:2], (size, size)),
        )


def validate_transfer_configuration(
    initial: DetectorConfig,
    target: DetectorConfig,
    training: TrainingConfig,
) -> bool:
    """Validate documented transfer changes; return whether topology needs migration."""
    comparable = initial.to_dict()
    comparable["confidence_output"] = target.confidence_output
    # Token encoding changes input preprocessing, not tensor weights.
    comparable["reference_tokens"] = target.reference_tokens

    if training.allow_resolution_change:
        comparable["image_size"] = target.image_size

    if training.scale_context_with_resolution:
        comparable["context_dilations"] = scaled_context_dilations(
            initial.context_dilations, initial.image_size, target.image_size
        )

    if training.initialize_global_detail:
        if (
            initial.global_image_size is not None
            or target.global_image_size != initial.image_size
        ):
            raise ValueError(
                "Global/detail transfer must preserve the initializer's context size"
            )

        comparable["global_image_size"] = initial.image_size

    convert_topology = (
        initial.topology_output == "global"
        and target.topology_output in {"local-pitch", "dense-pitch"}
    )

    if convert_topology:
        comparable["topology_output"] = target.topology_output

    if comparable != target.to_dict():
        raise ValueError("Fine-tuning architecture must match the initial checkpoint")

    return convert_topology


def initialize_global_detail(
    model: TinyGridDetector, initial: TinyGridDetector
) -> None:
    """Copy the global predictor and separate detail-stem statistics exactly."""
    if (
        initial.config.global_image_size is not None
        or model.config.global_image_size != initial.config.image_size
        or model.detail_stem is None
    ):
        raise ValueError(
            "Expected a new detail branch around the existing context predictor"
        )

    original = initial.state_dict()
    state = model.state_dict()
    new_keys = set(state) - set(original)
    allowed_prefixes = ("detail_stem.", "detail_downsample.", "detail_projection.")

    if set(original) - set(state) or any(
        not key.startswith(allowed_prefixes) for key in new_keys
    ):
        raise ValueError(
            "Detail initialization cannot introduce other architecture changes"
        )

    state.update(original)

    for key in new_keys:
        if key.startswith("detail_stem."):
            state[key] = original["stem." + key.removeprefix("detail_stem.")].clone()
        elif key.startswith("detail_downsample."):
            state[key] = original[
                "downsample.0." + key.removeprefix("detail_downsample.")
            ].clone()
        else:
            state[key] = torch.zeros_like(state[key])

    model.load_state_dict(state, strict=True)


def initialize_local_pitch(model: TinyGridDetector, initial: TinyGridDetector) -> None:
    """Transfer an existing backbone and average the global right/down heads."""
    if (
        initial.config.topology_output != "global"
        or model.config.topology_output not in {"local-pitch", "dense-pitch"}
        or initial.topology_head is None
    ):
        raise ValueError(
            "Local-pitch transfer requires an existing global topology head"
        )

    state = initial.state_dict()
    count = initial.config.spec.count
    channels = initial.config.feature_channels
    state["topology_head.weight"] = (
        state["topology_head.weight"]
        .reshape(count, 4, channels)
        .mean(dim=0)[..., None, None]
    )
    state["topology_head.bias"] = (
        state["topology_head.bias"].reshape(count, 4).mean(dim=0)
    )
    model.load_state_dict(state, strict=True)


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


def dense_pitch_evaluation_errors(
    prediction: dict, sample: DetectorSample, image_size: int
) -> np.ndarray:
    """Score the inferred field against stored evaluation-only dense derivatives."""
    if sample.pitch_xy is None or "pitch_field_px" not in prediction:
        raise ValueError(
            "Dense-pitch scoring requires inference fields and dense labels"
        )

    xy = resize_points(
        sample.pitch_xy, (image_size, image_size), sample.image.shape[:2]
    )
    field = torch.from_numpy(
        np.asarray(prediction["pitch_field_px"], dtype=np.float32)
    )[None]
    queries = torch.from_numpy(xy.astype(np.float32))[None]

    with torch.no_grad():
        predicted = sample_tensor_field(field, queries, sample.image.shape[:2])[
            0
        ].numpy()

    scale = np.tile(np.array(sample.image.shape[1::-1]) / image_size, 2)
    truth = (sample.pitch_vectors * scale).reshape(-1, 2, 2)
    predicted = predicted.reshape(-1, 2, 2)
    magnitude = np.linalg.norm(truth, axis=-1)
    mask = sample.pitch_mask & (magnitude > 1e-6)

    if not np.isfinite(predicted).all():
        raise ValueError("Dense-pitch inference contains nonfinite vectors")

    relative = np.linalg.norm(predicted - truth, axis=-1) / np.maximum(magnitude, 1e-6)
    return relative[mask]


def metric_coordinates(sample: DetectorSample, xy: np.ndarray) -> np.ndarray:
    """Keep resolution comparisons and confidence calibration in stored-label pixels."""
    if sample.metric_hw is None or sample.metric_hw == sample.image.shape[:2]:
        return np.asarray(xy)

    return resize_points(xy, sample.image.shape[:2], sample.metric_hw)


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
    pitch_relative_errors = []

    for entry, original_sample in zip(dataset.entries, dataset.samples, strict=True):
        sample = dataset.evaluation_sample(original_sample)

        if predictor is None:
            prediction = predict(model, sample.image)
        else:
            prediction = predictor(sample.image)

        predicted_xy = metric_coordinates(sample, prediction["xy"])
        expected_xy = metric_coordinates(sample, sample.xy)
        metrics = detection_metrics(
            predicted_xy,
            prediction["confidence"],
            expected_xy,
            sample.visible,
            threshold=threshold,
            tolerance_px=tolerance_px,
        )
        error = np.linalg.norm(predicted_xy - expected_xy, axis=-1)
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
        if model.config.topology_output == "dense-pitch":
            pitch_errors = dense_pitch_evaluation_errors(
                prediction, sample, model.config.image_size
            )
            pitch_relative_errors.extend(pitch_errors.tolist())
            metrics["dense_pitch_relative_p95"] = (
                float(np.quantile(pitch_errors, 0.95)) if len(pitch_errors) else None
            )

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
        "metric_frame": (
            "stored_sample_pixels"
            if getattr(dataset, "native_input", False)
            else "sample_image_pixels"
        ),
    }

    if model.config.topology_output == "dense-pitch":
        summary["dense_pitch_relative_median"] = (
            float(np.median(pitch_relative_errors)) if pitch_relative_errors else None
        )
        summary["dense_pitch_relative_p95"] = (
            float(np.quantile(pitch_relative_errors, 0.95))
            if pitch_relative_errors
            else None
        )
        summary["dense_pitch_evaluated_vectors"] = len(pitch_relative_errors)

    return {"summary": summary, "per_sample": per_sample}


def worst_photometric_failure_rate(clean: dict, degraded: dict) -> float:
    """Select rare-error performance at the declared 3px / 0.5 operating point."""
    recalls = []

    for summary in (clean, degraded):
        if (
            summary["tolerance_px"] != 3.0
            or summary["threshold"] != 0.5
            or summary["visible_nodes"] <= 0
        ):
            raise ValueError("Failure-rate selection needs visible nodes at 3px / 0.5")

        recall = summary["visible_recall_at_tolerance"]

        if recall is None or not np.isfinite(recall) or not 0.0 <= recall <= 1.0:
            raise ValueError("Failure-rate selection needs a finite recall in [0, 1]")

        recalls.append(float(recall))

    return 1.0 - min(recalls)


def backward_detector_batches(
    model: TinyGridDetector,
    batches: list[dict],
    *,
    device: torch.device,
    peak_margin_weight: float = 0.0,
) -> dict[str, float]:
    """Sample-weight microbatch gradients; the caller owns optimizer steps."""
    counts = [int(batch["image"].shape[0]) for batch in batches]

    if not counts or min(counts) < 1:
        raise ValueError("Gradient accumulation requires nonempty microbatches")

    total_examples = sum(counts)
    components = {}

    for batch, count in zip(batches, counts, strict=True):
        image = batch["image"].to(device, non_blocking=True)
        xy = batch["xy"].to(device, non_blocking=True)
        visible = batch["visible"].to(device, non_blocking=True)
        target_kwargs = {}

        if model.config.topology_output != "global":
            target_kwargs = {
                "neighbor_targets": batch["neighbor_targets"].to(device),
                "neighbor_mask": batch["neighbor_mask"].to(device),
            }

        if model.config.topology_output == "dense-pitch":
            target_kwargs.update(
                {
                    "pitch_xy": batch["pitch_xy"].to(device),
                    "pitch_vectors": batch["pitch_vectors"].to(device),
                    "pitch_mask": batch["pitch_mask"].to(device),
                }
            )

        target = make_targets(xy, visible, model.config, **target_kwargs)
        output = model(image)
        confidence_scale = batch.get("confidence_scale_xy")

        if confidence_scale is not None:
            confidence_scale = confidence_scale.to(device)

        loss, values = detector_loss(
            output,
            target,
            model.config,
            peak_margin_weight=peak_margin_weight,
            confidence_scale_xy=confidence_scale,
        )

        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite detector microbatch loss")

        weight = count / total_examples
        (loss * weight).backward()

        for key, value in values.items():
            components[key] = components.get(key, 0.0) + value * weight

        del image, xy, visible, target, output, loss

    return components


def train_detector(
    manifest_path: str | Path,
    output_directory: str | Path,
    detector_config: DetectorConfig = DetectorConfig(),
    training_config: TrainingConfig = TrainingConfig(),
) -> dict:
    output_directory = Path(output_directory)

    if (
        training_config.selection_metric == "worst_photometric_pitch_relative_p95"
        and detector_config.topology_output != "dense-pitch"
    ):
        raise ValueError("Dense-pitch selection requires a dense-pitch detector")

    if (output_directory / "best.pt").exists():
        raise FileExistsError(
            "Use a new run directory instead of overwriting a checkpoint"
        )

    random.seed(training_config.seed)
    np.random.seed(training_config.seed)
    torch.manual_seed(training_config.seed)
    torch.set_num_threads(training_config.threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device(training_config.device)

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA training requested, but CUDA is unavailable")

        torch.cuda.manual_seed_all(training_config.seed)
        torch.cuda.set_per_process_memory_fraction(training_config.gpu_memory_fraction)
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cudnn.benchmark = False

    entries = read_manifest(manifest_path)
    development_sources = {
        entry.get("source_dataset", "").lower()
        for entry in entries
        if entry["split"] in {"train", "validation"}
    }

    if not development_sources <= TRAINING_SOURCES:
        raise ValueError(
            "Training and validation are restricted to Doc3D and UVDoc; "
            f"unsupported sources: {sorted(development_sources - TRAINING_SOURCES)}"
        )

    train_data = GridDataset(
        manifest_path,
        "train",
        detector_config,
        augmentation_seed=(
            training_config.seed
            if training_config.augment or training_config.photometric_augment
            else None
        ),
        augmentation_kind=(
            "photometric" if training_config.photometric_augment else "full"
        ),
        native_input=training_config.native_input,
    )
    validation_data = GridDataset(
        manifest_path,
        "validation",
        detector_config,
        native_input=training_config.native_input,
    )
    degraded_validation = (
        GridDataset(
            manifest_path,
            "validation",
            detector_config,
            degraded_validation=True,
            native_input=training_config.native_input,
        )
        if training_config.selection_metric
        in {
            "worst_photometric_p95_px",
            "worst_photometric_failure_rate_3px",
            "worst_photometric_pitch_relative_p95",
        }
        else None
    )

    if not len(train_data) or not len(validation_data):
        raise ValueError(
            "Training requires nonempty, geometry-disjoint train and validation splits"
        )

    if train_data.mode != validation_data.mode:
        raise ValueError("Training and validation must share acquisition semantics")

    output_directory.mkdir(parents=True, exist_ok=True)
    model = TinyGridDetector(detector_config).to(device)
    initialization = None

    if training_config.initial_checkpoint is not None:
        initial, initial_metadata = load_checkpoint(training_config.initial_checkpoint)
        validate_checkpoint_manifest(initial_metadata, manifest_path)
        initial_sources = set(initial_metadata.get("training_sources", []))

        if not initial_sources or not initial_sources <= TRAINING_SOURCES:
            raise ValueError("Initialization must have Doc3D/UVDoc-only provenance")

        convert_topology = validate_transfer_configuration(
            initial.config, detector_config, training_config
        )

        if training_config.initialize_global_detail and convert_topology:
            raise ValueError(
                "Initialize detail and migrate topology in separate experiments"
            )

        if training_config.initialize_global_detail:
            initialize_global_detail(model, initial)
        elif convert_topology:
            initialize_local_pitch(model, initial)
        else:
            model.load_state_dict(initial.state_dict(), strict=True)

        initialization = {
            "checkpoint_sha256": hashlib.sha256(
                Path(training_config.initial_checkpoint).read_bytes()
            ).hexdigest(),
            "training_sources": sorted(initial_sources),
            "reference_tokens_before": initial.config.reference_tokens,
            "reference_tokens_after": detector_config.reference_tokens,
            "input_size_before": initial.config.image_size,
            "input_size_after": detector_config.image_size,
            "resolution_transfer_enabled": training_config.allow_resolution_change,
            "global_image_size_before": initial.config.global_image_size,
            "global_image_size_after": detector_config.global_image_size,
            "detail_initialization": (
                "separate copied stem/downsample statistics; zero residual projection"
                if training_config.initialize_global_detail
                else None
            ),
            "context_dilations_before": list(initial.config.context_dilations),
            "context_dilations_after": list(detector_config.context_dilations),
            "context_transformation": (
                "input-size ratio, integer round-half-up with minimum dilation one"
                if training_config.scale_context_with_resolution
                else None
            ),
            "topology_transformation": (
                "mean global-node Linear weights/bias to shared local-pitch Conv2d"
                if convert_topology
                else None
            ),
        }

    configure_fake_quantization(model, training_config.quantization_aware)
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
        pin_memory=device.type == "cuda",
    )
    iterator = iter(loader)
    best_score = float("inf")
    best_step = 0
    best_validation = None
    started = time.perf_counter()
    metadata = {
        "training": asdict(training_config),
        "effective_batch_size": (
            training_config.batch_size * training_config.accumulation_steps
        ),
        "input_pixel_source": (
            "native encoded marker PNG"
            if training_config.native_input
            else "stored sample image"
        ),
        "quality_metric_frame": "stored sample pixels",
        "mode": train_data.mode,
        "initialization": initialization,
        "input_preprocessing": input_preprocessing_receipt(
            detector_config.reference_tokens
        ),
        "training_data_kind": (
            "synthetic_smoke"
            if all(
                entry["source_dataset"] == "synthetic-strip"
                for entry in train_data.entries
            )
            else "declared_manifest_sources"
        ),
        "training_sources": sorted(development_sources),
        "manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        "train_geometries": sorted(
            {entry["geometry_id"] for entry in train_data.entries}
        ),
        "validation_geometries": sorted(
            {entry["geometry_id"] for entry in validation_data.entries}
        ),
        "torch_version": str(torch.__version__),
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.processor()
        ),
    }

    with (output_directory / "training.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, training_config.steps + 1):
            microbatches = []

            for _ in range(training_config.accumulation_steps):
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    batch = next(iterator)

                microbatches.append(batch)

            model.train()

            if training_config.quantization_aware or training_config.freeze_batch_norm:
                for module in model.modules():
                    if isinstance(module, torch.nn.BatchNorm2d):
                        module.eval()

            optimizer.zero_grad(set_to_none=True)
            components = backward_detector_batches(
                model,
                microbatches,
                device=device,
                peak_margin_weight=training_config.peak_margin_weight,
            )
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

                if degraded_validation is not None:
                    degraded = evaluate_detector(model, degraded_validation)
                    evaluation["degraded_validation"] = degraded
                    evaluation["summary"]["worst_photometric_failure_rate_3px"] = (
                        worst_photometric_failure_rate(
                            evaluation["summary"], degraded["summary"]
                        )
                    )
                    evaluation["summary"]["worst_photometric_p95_px"] = max(
                        evaluation["summary"]["raw_visible_p95_px"],
                        degraded["summary"]["raw_visible_p95_px"],
                    )

                    if detector_config.topology_output == "dense-pitch":
                        evaluation["summary"][
                            "worst_photometric_pitch_relative_p95"
                        ] = max(
                            evaluation["summary"]["dense_pitch_relative_p95"],
                            degraded["summary"]["dense_pitch_relative_p95"],
                        )

                score = evaluation["summary"][training_config.selection_metric]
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
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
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
    dataset = GridDataset(
        manifest_path,
        "validation",
        model.config,
        native_input=metadata.get("training", {}).get("native_input", False),
    )
    validate_checkpoint_split(metadata, dataset.entries, "validation")
    logit_config = replace(model.config, confidence_output="logits")
    logit_model = TinyGridDetector(logit_config).eval()
    logit_model.load_state_dict(model.state_dict())
    logits = []
    successes = []
    size = model.config.image_size

    for sample in dataset.samples:
        resized = prepare_detector_image(
            sample.image, size, reference_tokens=model.config.reference_tokens
        )
        tensor = torch.from_numpy(
            np.ascontiguousarray(resized.transpose(2, 0, 1))
        ).unsqueeze(0)

        with torch.no_grad():
            output = logit_model(tensor)
            decoded = decode_torch(output, logit_config)

        # Read logits before sigmoid saturation; inverse clipped probabilities
        # would underestimate large logits and misreport the fitted Brier score.
        logits.extend(output[2][0].numpy().tolist())
        xy = resize_points(
            decoded["xy"][0].numpy(), (size, size), sample.image.shape[:2]
        )
        error = np.linalg.norm(
            metric_coordinates(sample, xy) - metric_coordinates(sample, sample.xy),
            axis=-1,
        )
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
    before = expit(logits)
    after = expit(logits / temperature + bias)
    report = {
        "split": "validation",
        "nodes": len(logits),
        "successes": int(successes.sum()),
        "tolerance_px": tolerance_px,
        "metric_frame": "stored sample pixels",
        "input_pixel_source": metadata.get("input_pixel_source", "stored sample image"),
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
