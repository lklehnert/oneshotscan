"""Experimental dense nominal-index prediction with UVDoc-only supervision."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from oneshotscan.markers.augmentation import fixed_validation_exposure
from oneshotscan.data.io import read_manifest, read_rgb, write_json
from oneshotscan.markers.input_encoding import prepare_detector_image
from oneshotscan.markers.model import (
    DetectorConfig,
    TinyGridDetector,
    load_checkpoint,
    sample_tensor_field,
)
from oneshotscan.markers.train import (
    GridDataset,
    TRAINING_SOURCES,
    validate_checkpoint_manifest,
)


INDEX_FIELD_SCHEMA = "flatscan-inverse-index-v1"
INDEX_EXTENT_XY = (60.0, 88.0)
INTERIOR_SHAPE = (85, 57)
TRUNK_PREFIXES = (
    "stem.",
    "downsample.",
    "context.",
    "pyramid_fusion.",
    "pyramid_refine.",
    "fusion.",
)


class DenseIndexDetector(nn.Module):
    """Predict column/60 and row/88, without image synthesis or peak argmax."""

    def __init__(self, config: DetectorConfig) -> None:
        super().__init__()

        if (
            config.architecture != "pyramid"
            or config.reference_tokens
            or config.global_image_size is not None
        ):
            raise ValueError("The index-field experiment needs a raw-RGB pyramid")

        self.config = config
        self.backbone = TinyGridDetector(config)
        # Only the trunk participates in this experiment. Keep no unused heads
        # or optimizer parameters from the initialized heatmap detector.
        for name in (
            "heatmap_head",
            "offset_head",
            "confidence_head",
            "topology_head",
            "anchor_head",
        ):
            setattr(self.backbone, name, None)

        self.index_head = nn.Conv2d(config.feature_channels + 2, 2, 1)
        nn.init.zeros_(self.index_head.weight)
        nn.init.zeros_(self.index_head.bias)

        with torch.no_grad():
            self.index_head.weight[0, -2, 0, 0] = 3.0
            self.index_head.weight[1, -1, 0, 0] = 3.0

    def initialize_trunk(self, initial: TinyGridDetector) -> None:
        if initial.config != self.config:
            raise ValueError(
                "Index-field initialization must preserve trunk configuration"
            )

        trunk = {
            key: value
            for key, value in initial.state_dict().items()
            if key.startswith(TRUNK_PREFIXES)
        }
        self.backbone.load_state_dict(trunk, strict=True)

    def forward(self, image: Tensor) -> Tensor:
        feature = self.backbone.forward_features(image)
        coordinates = self.backbone.coordinates.expand(image.shape[0], -1, -1, -1)
        logits = self.index_head(torch.cat((feature, coordinates), dim=1))
        return torch.sigmoid(logits)


def nominal_index_targets(*, device=None) -> Tensor:
    """UVDoc contour-adjusted outer rows never enter these 4,845 dot labels."""
    rows, columns = torch.meshgrid(
        torch.arange(2, 87, device=device),
        torch.arange(2, 59, device=device),
        indexing="ij",
    )
    nominal = torch.stack((columns, rows), dim=-1).reshape(-1, 2).float()
    return nominal / nominal.new_tensor(INDEX_EXTENT_XY)


def index_field_loss(
    field: Tensor,
    xy: Tensor,
    mask: Tensor,
    image_size: int,
) -> tuple[Tensor, dict[str, float]]:
    count = int(np.prod(INTERIOR_SHAPE))

    if (
        field.ndim != 4
        or field.shape[1] != 2
        or xy.shape != (field.shape[0], count, 2)
        or mask.shape != xy.shape[:2]
    ):
        raise ValueError(
            "Index supervision needs NCHW/2 fields and 4,845 xy/mask labels"
        )

    inside = torch.isfinite(xy).all(dim=-1)
    inside &= ((xy >= 0) & (xy <= image_size - 1)).all(dim=-1)
    valid = mask.bool() & inside
    prediction = sample_tensor_field(
        field, torch.nan_to_num(xy), (image_size, image_size)
    )
    expected = nominal_index_targets(device=field.device)
    error = (prediction - expected) * field.new_tensor(INDEX_EXTENT_XY)
    point_error = F.smooth_l1_loss(
        error, torch.zeros_like(error), beta=0.5, reduction="none"
    ).mean(dim=-1)
    denominator = valid.sum().clamp_min(1)
    point_loss = (point_error * valid).sum() / denominator
    error_grid = error.reshape(-1, *INTERIOR_SHAPE, 2)
    valid_grid = valid.reshape(-1, *INTERIOR_SHAPE)
    edge_total = field.sum() * 0.0
    edge_count = valid.sum() * 0

    for axis in (1, 2):
        first = [slice(None)] * 4
        second = [slice(None)] * 4
        first[axis] = slice(None, -1)
        second[axis] = slice(1, None)
        edge_error = error_grid[tuple(second)] - error_grid[tuple(first)]
        edge_mask = valid_grid[tuple(second[:3])] & valid_grid[tuple(first[:3])]
        penalty = F.smooth_l1_loss(
            edge_error, torch.zeros_like(edge_error), beta=0.25, reduction="none"
        ).mean(dim=-1)
        edge_total = edge_total + (penalty * edge_mask).sum()
        edge_count = edge_count + edge_mask.sum()

    increment_loss = edge_total / edge_count.clamp_min(1)
    total = point_loss + 0.25 * increment_loss
    return total, {
        "loss": float(total.detach()),
        "absolute_index": float(point_loss.detach()),
        "local_increment": float(increment_loss.detach()),
    }


def score_index_samples(prediction: np.ndarray, valid: np.ndarray) -> dict:
    expected = nominal_index_targets().numpy()

    if prediction.shape != expected.shape or valid.shape != expected.shape[:1]:
        raise ValueError("Index scoring requires one interior UVDoc lattice")

    selected = valid & np.isfinite(prediction).all(axis=-1)
    difference = (prediction - expected) * np.asarray(INDEX_EXTENT_XY)
    errors = np.max(np.abs(difference), axis=-1)
    exact = (
        np.rint(prediction * INDEX_EXTENT_XY) == np.rint(expected * INDEX_EXTENT_XY)
    ).all(axis=-1)
    return {
        "nodes": int(valid.sum()),
        "finite_nodes": int(selected.sum()),
        "exact_rounded_indices": int((exact & selected).sum()),
        "linf_errors": errors[selected],
    }


def summarize_index_scores(records: list[dict]) -> dict:
    nodes = sum(record["nodes"] for record in records)
    errors = np.concatenate([record["linf_errors"] for record in records])
    correct = sum(record["exact_rounded_indices"] for record in records)
    return {
        "nodes": nodes,
        "finite_nodes": sum(record["finite_nodes"] for record in records),
        "exact_rounded_index_fraction": correct / nodes if nodes else 0.0,
        "index_linf_median": float(np.median(errors)) if len(errors) else None,
        "index_linf_p95": float(np.quantile(errors, 0.95)) if len(errors) else None,
        "index_linf_max": float(np.max(errors)) if len(errors) else None,
        "query_scope": "annotated dot positions for scoring, not inference inputs",
    }


def validation_images(dataset: GridDataset) -> list[np.ndarray]:
    images = []

    for entry in dataset.entries:
        native = dataset.root / "native/samples/uv" / (entry["id"] + ".png")
        image = read_rgb(native)
        images.append(prepare_detector_image(image, dataset.config.image_size))

    return images


def evaluate_index_field(
    model: DenseIndexDetector,
    dataset: GridDataset,
    prepared_images: list[np.ndarray],
    *,
    degraded: bool = False,
) -> dict:
    if len(prepared_images) != len(dataset):
        raise ValueError("Each validation sample needs its own native marker pixels")

    previous = model.training
    model.eval()
    records = []
    device = next(model.parameters()).device

    with torch.no_grad():
        for sample, image in zip(dataset.samples, prepared_images, strict=True):
            if degraded:
                image = fixed_validation_exposure(image)

            tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))[
                None
            ].to(device)
            field = model(tensor)
            xy = torch.from_numpy(sample.pitch_xy)[None].to(device)
            prediction = (
                sample_tensor_field(
                    field, xy, (model.config.image_size, model.config.image_size)
                )[0]
                .cpu()
                .numpy()
            )
            records.append(
                score_index_samples(prediction, sample.pitch_mask.all(axis=-1))
            )

    model.train(previous)
    return summarize_index_scores(records)


def save_index_checkpoint(
    path: Path, model: DenseIndexDetector, metadata: dict
) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "schema": INDEX_FIELD_SCHEMA,
            "config": model.config.to_dict(),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        temporary,
    )
    temporary.replace(path)


def load_index_checkpoint(path: str | Path) -> tuple[DenseIndexDetector, dict]:
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")

    if checkpoint.get("schema") != INDEX_FIELD_SCHEMA:
        raise ValueError("Expected an explicit inverse-index checkpoint")

    model = DenseIndexDetector(DetectorConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]


def train_inverse_index(
    manifest_path: str | Path,
    initial_checkpoint: str | Path,
    output_directory: str | Path,
    *,
    steps: int = 6000,
    evaluation_interval: int = 1000,
    batch_size: int = 8,
    seed: int = 47,
    learning_rate: float = 0.0002,
    gpu_memory_fraction: float = 0.6,
) -> dict:
    manifest = Path(manifest_path)
    output = Path(output_directory)
    entries = read_manifest(manifest)
    development = [entry for entry in entries if entry["split"] != "test"]
    sources = {entry.get("source_dataset", "").lower() for entry in development}

    if not sources or not sources <= TRAINING_SOURCES:
        raise ValueError("Index training is restricted to Doc3D and UVDoc")

    if sources - {"uvdoc", "uvdoc-raw"}:
        raise ValueError("This dense-label adapter currently requires UVDoc")

    if min(steps, evaluation_interval, batch_size) < 1 or learning_rate <= 0:
        raise ValueError(
            "Training steps, intervals, batch size and rate must be positive"
        )

    if not 0 < gpu_memory_fraction <= 1:
        raise ValueError("GPU memory fraction must be in (0, 1]")

    if output.exists():
        raise FileExistsError("Inverse-index experiments need a fresh output directory")

    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA; there is no CPU fallback")

    initial, metadata = load_checkpoint(initial_checkpoint)
    validate_checkpoint_manifest(metadata, manifest)
    initial_sources = set(metadata.get("training_sources", []))

    if not initial_sources or not initial_sources <= TRAINING_SOURCES:
        raise ValueError("Initialization requires Doc3D/UVDoc-only provenance")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(gpu_memory_fraction)
    torch.cuda.reset_peak_memory_stats()
    data_config = replace(initial.config, topology_output="dense-pitch")
    training = GridDataset(
        manifest,
        "train",
        data_config,
        augmentation_seed=seed,
        augmentation_kind="photometric",
    )
    validation = GridDataset(manifest, "validation", data_config)

    if not len(training) or not len(validation):
        raise ValueError(
            "Nonempty geometry-disjoint training and validation are required"
        )

    images = validation_images(validation)
    model = DenseIndexDetector(initial.config)
    model.initialize_trunk(initial)
    model.cuda()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=learning_rate * 0.05
    )
    loader = DataLoader(
        training,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        generator=torch.Generator().manual_seed(seed),
    )
    iterator = iter(loader)
    run = {
        "schema": INDEX_FIELD_SCHEMA,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "initial_checkpoint_sha256": hashlib.sha256(
            Path(initial_checkpoint).read_bytes()
        ).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "training_sources": sorted(sources),
        "train_geometries": sorted({e["geometry_id"] for e in training.entries}),
        "validation_geometries": sorted({e["geometry_id"] for e in validation.entries}),
        "train_samples": len(training),
        "validation_samples": len(validation),
        "device_name": torch.cuda.get_device_name(),
        "torch_version": str(torch.__version__),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "steps": steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "selection": "max(clean, degraded) native-input index_linf_p95",
        "inference_outputs": "normalized column and row fields; no RGB output",
    }
    output.mkdir()
    write_json(output / "configuration.json", run)
    best_score = float("inf")
    best_step = 0
    best_validation = None
    started = time.perf_counter()

    with (output / "training.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            field = model(batch["image"].cuda(non_blocking=True))
            xy = batch["pitch_xy"].cuda(non_blocking=True)
            mask = batch["pitch_mask"].all(dim=-1).cuda(non_blocking=True)
            loss, components = index_field_loss(
                field, xy, mask, model.config.image_size
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite inverse-index loss at step {step}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

            if step == 1 or step % 100 == 0:
                record = {"step": step, **components}
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)

            if step % evaluation_interval == 0 or step == steps:
                clean = evaluate_index_field(model, validation, images)
                degraded = evaluate_index_field(
                    model, validation, images, degraded=True
                )
                evaluation = {"step": step, "clean": clean, "degraded": degraded}
                score = max(clean["index_linf_p95"], degraded["index_linf_p95"])
                write_json(output / f"validation-{step}.json", evaluation)
                print(json.dumps(evaluation), flush=True)

                if score < best_score:
                    best_score = score
                    best_step = step
                    best_validation = evaluation
                    save_index_checkpoint(
                        output / "best.pt",
                        model,
                        {**run, "step": step, "validation": evaluation},
                    )

    save_index_checkpoint(output / "last.pt", model, {**run, "step": steps})
    report = {
        **run,
        "best_step": best_step,
        "best_validation": best_validation,
        "duration_seconds": time.perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    write_json(output / "run.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="UVDoc inverse-index field experiment")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--initial-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--evaluation-interval", type=int, default=1000)
    arguments = parser.parse_args()
    report = train_inverse_index(
        arguments.manifest,
        arguments.initial_checkpoint,
        arguments.output,
        steps=arguments.steps,
        evaluation_interval=arguments.evaluation_interval,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
