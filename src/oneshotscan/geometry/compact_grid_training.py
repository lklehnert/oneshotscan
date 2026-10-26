"""Doc3D/UVDoc supervision for the compact ordinary-RGB page-grid stage."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from oneshotscan.boundary.model import load_boundary_checkpoint, predict_boundary
from oneshotscan.geometry.compact_grid import (
    CompactGridConfig,
    CompactGridNet,
    GRID_HW,
    INPUT_SIZE,
    SCHEMA,
    canonical_shape,
    compact_grid_loss,
    load_compact_grid,
    prepare_page,
    transform_points,
    validate_input_size,
)
from oneshotscan.data.io import write_json
from oneshotscan.geometry.grid_reprojection import grid_training_loss
from oneshotscan.data.rgb_data import RGBPages


def resize_label(grid, grid_hw=GRID_HW):
    tensor = torch.from_numpy(
        np.asarray(grid, dtype=np.float32).transpose(2, 0, 1).copy()
    )[None]
    return F.interpolate(tensor, size=grid_hw, mode="bilinear", align_corners=True)[0]


def canonical_labels(xy, xyz):
    corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(axis=-1)))
    return np.rot90(xy, origin).copy(), canonical_shape(np.rot90(xyz, origin))


class GridPages(Dataset):
    def __init__(
        self,
        manifest,
        split,
        *,
        boundary_checkpoint=None,
        device="cpu",
        seed=131,
        input_size=INPUT_SIZE,
        grid_hw=GRID_HW,
    ):
        validate_input_size(input_size)
        self.input_size = input_size
        self.grid_hw = CompactGridConfig(
            grid_rows=grid_hw[0], grid_cols=grid_hw[1]
        ).grid_hw
        self.pages = RGBPages(manifest, split, seed=seed)
        self.split = split
        self.rng = np.random.default_rng(seed + 1)
        self.fixed = []
        self.rejections = []

        if split == "validation":
            if boundary_checkpoint is None:
                raise ValueError("Grid validation requires predicted RGB boundaries")

            boundary, _ = load_boundary_checkpoint(boundary_checkpoint)
            boundary.to(device).eval()

            for index, entry in enumerate(self.pages.entries):
                image, _, xy = self.pages.composition(index)
                xy, xyz = canonical_labels(xy, self.pages.samples[index]["xyz"])

                try:
                    predicted = predict_boundary(boundary, image)
                    self.fixed.append(self.item(image, predicted, xy, xyz))
                except ValueError as error:
                    self.rejections.append({"id": entry["id"], "reason": str(error)})

    def item(self, image, boundary, xy, xyz):
        prepared, homography = prepare_page(image, boundary, input_size=self.input_size)
        target = transform_points(xy, np.linalg.inv(homography))
        return {
            "image": torch.from_numpy(prepared.transpose(2, 0, 1).copy()),
            "xy": resize_label(target, self.grid_hw),
            "xyz": resize_label(xyz, self.grid_hw),
            "source_xy": resize_label(xy, self.grid_hw),
            "homography": torch.from_numpy(homography.astype(np.float32)),
        }

    def __len__(self):
        return len(self.fixed) if self.split == "validation" else len(self.pages)

    def __getitem__(self, index):
        if self.split == "validation":
            return self.fixed[index]

        image, mask, xy = self.pages.composition(index)
        xy, xyz = canonical_labels(xy, self.pages.samples[index]["xyz"])
        corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]].astype(np.float32)
        jitter = self.rng.normal(0, 1.25, corners.shape).astype(np.float32)
        candidate = corners + jitter

        if cv2.isContourConvex(candidate.reshape(4, 1, 2)):
            corners = candidate

        return self.item(image, {"mask": mask > 0.5, "corners_xy": corners}, xy, xyz)


def evaluate_compact(model, dataset, *, device):
    previous = model.training
    model.eval()
    errors = []
    shapes = []
    losses = []
    loader = DataLoader(dataset, batch_size=8, shuffle=False)

    with torch.no_grad():
        for batch in loader:
            xy, xyz = model(batch["image"].to(device))
            loss, _ = compact_grid_loss(
                (xy, xyz), batch["xy"].to(device), batch["xyz"].to(device)
            )
            losses.append(float(loss))
            # Compare every architecture at the same material coordinates.
            # A denser output must not change the scoring distribution.
            nominal = (
                F.interpolate(xy, size=GRID_HW, mode="bilinear", align_corners=True)
                .cpu()
                .numpy()
                .transpose(0, 2, 3, 1)
            )
            truth = (
                F.interpolate(
                    batch["source_xy"],
                    size=GRID_HW,
                    mode="bilinear",
                    align_corners=True,
                )
                .numpy()
                .transpose(0, 2, 3, 1)
            )

            for predicted, expected, homography in zip(
                nominal, truth, batch["homography"].numpy(), strict=True
            ):
                mapped = transform_points(predicted, homography)
                errors.extend(np.linalg.norm(mapped - expected, axis=-1).ravel())

            shapes.extend((xyz.cpu() - batch["xyz"]).abs().numpy().ravel())

    model.train(previous)
    accepted_errors = np.asarray(errors, dtype=float)
    total = len(dataset.pages) * int(np.prod(GRID_HW))
    failures = total - len(accepted_errors)
    all_errors = np.r_[accepted_errors, np.full(failures, 320.0)]
    return {
        "captures": len(dataset.pages),
        "boundary_rejected": len(dataset.rejections),
        "evaluated_captures": len(dataset),
        "boundary_rejections": dataset.rejections,
        "source_pixel_median": float(np.median(all_errors)),
        "source_pixel_p95": float(np.quantile(all_errors, 0.95)),
        "all_node_recall_3px": float((all_errors <= 3).mean()),
        "relative_shape_mae": float(np.mean(shapes)) if shapes else None,
        "mean_batch_loss": float(np.mean(losses)) if losses else None,
        "metric_frame": "320-square RGB composition pixels",
        "metric_grid_hw": list(GRID_HW),
        "prediction_grid_hw": list(model.config.grid_hw),
        "boundary_input": "predicted from ordinary RGB; never annotation boundary",
        "rejected_node_error_for_selection_px": 320,
    }


def initialize_compact_training(
    model,
    checkpoint_path,
    manifest_hash,
    boundary_hash,
    *,
    allow_spatial_transfer=False,
):
    """Transfer matched weights, optionally regenerating spatial-only buffers."""
    initial, metadata = load_compact_grid(checkpoint_path)
    sources = set(metadata.get("training_sources", []))

    if not sources or not sources <= {"doc3d", "uvdoc", "uvdoc-raw"}:
        raise ValueError("Grid initialization needs Doc3D/UVDoc-only provenance")

    initial_config = initial.config.to_dict()
    target_config = model.config.to_dict()

    if allow_spatial_transfer:
        for name in ("input_size", "grid_rows", "grid_cols"):
            initial_config[name] = target_config[name]

    if (
        initial_config != target_config
        or metadata.get("manifest_sha256") != manifest_hash
        or metadata.get("boundary_checkpoint_sha256") != boundary_hash
    ):
        raise ValueError(
            "Grid initialization must match architecture, corpus and boundary"
        )

    model.load_state_dict(initial.state_dict(), strict=True)
    return hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest()


def train_compact(
    manifest,
    boundary_checkpoint,
    output,
    *,
    steps=8000,
    seed=131,
    width=24,
    detail=False,
    input_size=INPUT_SIZE,
    global_context=False,
    grid_rows=GRID_HW[0],
    grid_cols=GRID_HW[1],
    initial_checkpoint=None,
    allow_spatial_transfer=False,
    learning_rate=0.001,
    reprojection_weight=0.0,
):
    output = Path(output)
    config = CompactGridConfig(
        width=width,
        detail=detail,
        input_size=input_size,
        global_context=global_context,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
    )

    if output.exists() or output.is_symlink():
        raise FileExistsError("Compact grid training requires a fresh run directory")

    if (
        not isinstance(steps, int)
        or isinstance(steps, bool)
        or steps < 1
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
        or not math.isfinite(reprojection_weight)
        or reprojection_weight < 0
    ):
        raise ValueError(
            "Grid steps and learning rate must be positive; loss weight nonnegative"
        )

    if not isinstance(allow_spatial_transfer, bool):
        raise ValueError("Spatial transfer must be a boolean")

    if allow_spatial_transfer and initial_checkpoint is None:
        raise ValueError("Spatial transfer requires an initial checkpoint")

    if not torch.cuda.is_available():
        raise ValueError("Compact grid training needs CUDA")

    manifest_hash = hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
    boundary_hash = hashlib.sha256(Path(boundary_checkpoint).read_bytes()).hexdigest()
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.cuda.reset_peak_memory_stats()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    training = GridPages(
        manifest, "train", seed=seed, input_size=input_size, grid_hw=config.grid_hw
    )
    validation = GridPages(
        manifest,
        "validation",
        boundary_checkpoint=boundary_checkpoint,
        device="cuda",
        seed=seed,
        input_size=input_size,
        grid_hw=config.grid_hw,
    )
    model = CompactGridNet(config).cuda()
    initial_hash = (
        initialize_compact_training(
            model,
            initial_checkpoint,
            manifest_hash,
            boundary_hash,
            allow_spatial_transfer=allow_spatial_transfer,
        )
        if initial_checkpoint is not None
        else None
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=learning_rate * 0.05
    )
    loader = DataLoader(
        training,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    iterator = iter(loader)
    metadata = {
        "schema": SCHEMA,
        "config": config.to_dict(),
        "training_sources": sorted(
            {entry["source_dataset"] for entry in training.pages.entries}
        ),
        "manifest_sha256": manifest_hash,
        "boundary_checkpoint_sha256": boundary_hash,
        "initial_checkpoint_sha256": initial_hash,
        "allow_spatial_transfer": allow_spatial_transfer,
        "initialization": (
            "matched weights; fresh optimizer" if initial_hash else "from scratch"
        ),
        "learning_rate": learning_rate,
        "reprojection_weight": reprojection_weight,
        "reprojection_support": "target grid inside unit image and target paper mask >= .99",
        "reprojection_scales": [1, 2, 4],
        "reprojection_dense_hw": [89, 61],
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__),
                Path(__file__).with_name("compact_grid.py"),
                Path(__file__).with_name("grid_reprojection.py"),
                (Path(__file__).resolve().parents[1] / "markers/model.py"),
            )
        },
        "train_geometries": [entry["geometry_id"] for entry in training.pages.entries],
        "validation_geometries": [
            entry["geometry_id"] for entry in validation.pages.entries
        ],
        "train_samples": len(training),
        "validation_samples": len(validation.pages),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "steps": steps,
        "seed": seed,
        "device_name": torch.cuda.get_device_name(),
        "selection": "all-node source-pixel p95 with predicted boundary; rejected nodes penalized",
    }
    output.mkdir(parents=True)
    write_json(output / "configuration.json", metadata)
    best = float("inf")
    best_step = 0
    best_validation = None
    start = time.perf_counter()

    with (output / "training.jsonl").open("w") as log:
        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            prepared = batch["image"].cuda()
            loss, components = grid_training_loss(
                model(prepared),
                batch["xy"].cuda(),
                batch["xyz"].cuda(),
                prepared,
                weight=reprojection_weight,
            )

            if not torch.isfinite(loss):
                raise FloatingPointError("Compact grid loss is nonfinite")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            scheduler.step()

            if step == 1 or step % 100 == 0:
                record = {"step": step, "loss": float(loss.detach()), **components}
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)

            if step % 1000 == 0 or step == steps:
                evaluation = evaluate_compact(model, validation, device="cuda")
                write_json(output / f"validation-{step}.json", evaluation)
                print(json.dumps({"step": step, "validation": evaluation}), flush=True)

                if evaluation["source_pixel_p95"] < best:
                    best = evaluation["source_pixel_p95"]
                    best_step = step
                    best_validation = evaluation
                    torch.save(
                        {
                            "schema": SCHEMA,
                            "config": config.to_dict(),
                            "state_dict": model.state_dict(),
                            "metadata": {
                                **metadata,
                                "step": step,
                                "validation": evaluation,
                            },
                        },
                        output / "best.pt",
                    )

    torch.save(
        {
            "schema": SCHEMA,
            "config": config.to_dict(),
            "state_dict": model.state_dict(),
            "metadata": {**metadata, "step": steps},
        },
        output / "last.pt",
    )
    report = {
        **metadata,
        "best_step": best_step,
        "best_validation": best_validation,
        "duration_seconds": time.perf_counter() - start,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    write_json(output / "run.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--boundary-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=131)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--global-context", action="store_true")
    parser.add_argument("--input-size", type=int, default=INPUT_SIZE)
    parser.add_argument("--grid-rows", type=int, default=GRID_HW[0])
    parser.add_argument("--grid-cols", type=int, default=GRID_HW[1])
    parser.add_argument("--initial-checkpoint")
    parser.add_argument("--allow-spatial-transfer", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--reprojection-weight", type=float, default=0.0)
    arguments = parser.parse_args()
    report = train_compact(**vars(arguments))
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "best_step",
                    "best_validation",
                    "parameters",
                    "duration_seconds",
                    "cuda_peak_allocated_bytes",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
