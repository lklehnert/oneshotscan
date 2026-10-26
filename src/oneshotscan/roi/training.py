"""Train the foreground ROI model on Doc3D/UVDoc geometry proxies."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from oneshotscan.data.foreground import ForegroundPages, collate_foregrounds
from oneshotscan.data.io import write_json
from oneshotscan.data.training_state import BatchOrder, restore_progress, save_progress
from oneshotscan.roi.model import ForegroundROINet, ROIConfig, save_roi_checkpoint
from oneshotscan.roi.folds import fold_importance_target
from oneshotscan.roi.supervision import importance_target, roi_loss


class ImportancePages(ForegroundPages):
    def __init__(self, *args, target_mode="coordinate", **kwargs):
        if target_mode not in {"coordinate", "normal-turn"}:
            raise ValueError("Unknown ROI supervision target")

        self.target_mode = target_mode
        super().__init__(*args, **kwargs)

    def item(self, index):
        item = super().item(index)

        if item["rejected"]:
            return item

        try:
            arguments = (
                item["material_uv"].permute(1, 2, 0).numpy(),
                item["label_support"][0].numpy(),
                item["mask"][0].numpy(),
            )

            if self.target_mode == "normal-turn":
                target, valid = fold_importance_target(
                    *arguments, item["canonical_xyz"].numpy()
                )
            else:
                target, valid = importance_target(*arguments)
        except ValueError as error:
            return {"id": item["id"], "rejected": True, "reason": str(error)}

        return {
            **item,
            "roi_target": torch.from_numpy(target[None]),
            "roi_valid": torch.from_numpy(valid[None]),
        }


def evaluate_roi(model, dataset):
    model.eval()
    records = []
    device = next(model.parameters()).device

    for batch, rejected in DataLoader(
        dataset, batch_size=8, num_workers=0, collate_fn=collate_foregrounds
    ):
        records.extend({**item, "kl": 12.0, "mse": 1.0} for item in rejected)

        if batch is None:
            continue

        with torch.inference_mode():
            prediction = model(batch["image"].to(device), batch["mask"].to(device))
            target = batch["roi_target"].to(device)
            valid = batch["roi_valid"].to(device)
            _, metrics = roi_loss(prediction, target, valid)
            _, uniform = roi_loss(batch["mask"].to(device).float(), target, valid)

        for number, identifier in enumerate(batch["id"]):
            records.append(
                {
                    "id": identifier,
                    "rejected": False,
                    "kl": float(metrics["kl"][number]),
                    "mse": float(metrics["mse"][number]),
                    "uniform_kl": float(uniform["kl"][number]),
                }
            )

    accepted = [record for record in records if not record["rejected"]]
    return {
        "captures": len(dataset),
        "evaluated_captures": len(accepted),
        "rejected_captures": len(records) - len(accepted),
        "mean_kl_including_rejections": float(np.mean([r["kl"] for r in records])),
        "mean_mse_including_rejections": float(np.mean([r["mse"] for r in records])),
        "accepted_uniform_kl": float(np.mean([r["uniform_kl"] for r in accepted])),
        "boundary_input": "predicted from ordinary RGB",
        "target": dataset.target_mode,
        "target_role": "annotation supervision only; prediction uses foreground RGB",
        "records": records,
    }


def train_roi(
    manifest,
    boundary_checkpoint,
    output,
    *,
    steps=4000,
    seed=131,
    resume=False,
    target_mode="coordinate",
    smoothing_kernel=7,
    width=12,
    input_size=256,
):
    output = Path(output)
    config = ROIConfig(
        input_size=input_size, width=width, smoothing_kernel=smoothing_kernel
    )

    if not resume and (output.exists() or output.is_symlink()):
        raise FileExistsError("ROI training needs a fresh output directory")

    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("ROI training needs a positive step count")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    if not torch.cuda.is_available():
        raise RuntimeError("ROI training requires CUDA; CPU fallback is disabled")

    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.cuda.reset_peak_memory_stats()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    training = ImportancePages(
        manifest,
        "train",
        seed=seed,
        target_mode=target_mode,
        input_size=config.input_size,
    )
    validation = ImportancePages(
        manifest,
        "validation",
        seed=seed,
        boundary_checkpoint=boundary_checkpoint,
        target_mode=target_mode,
        input_size=config.input_size,
    )
    model = ForegroundROINet(config).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=5e-5
    )
    order = BatchOrder(len(training), 8, seed)
    source_root = Path(__file__).resolve().parents[1]
    source_paths = [
        Path(__file__),
        source_root / "roi/model.py",
        source_root / "roi/supervision.py",
        source_root / "roi/folds.py",
        source_root / "roi/sampling.py",
        source_root / "data/foreground.py",
        source_root / "data/training_state.py",
        source_root / "data/rgb_data.py",
        source_root / "geometry/foreground.py",
    ]
    metadata = {
        "schema": "oneshotscan-roi-training-v1",
        "seed": seed,
        "steps": steps,
        "target_mode": target_mode,
        "input_size": config.input_size,
        "smoothing_kernel": smoothing_kernel,
        "width": width,
        "manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
        "boundary_checkpoint_sha256": hashlib.sha256(
            Path(boundary_checkpoint).read_bytes()
        ).hexdigest(),
        "training_sources": sorted(
            {e["source_dataset"] for e in training.pages.entries}
        ),
        "train_geometries": sorted({e["geometry_id"] for e in training.pages.entries}),
        "validation_geometries": sorted(
            {e["geometry_id"] for e in validation.pages.entries}
        ),
        "train_samples": len(training),
        "validation_samples": len(validation),
        "inference_inputs": ["isolated foreground RGB", "predicted foreground mask"],
        "selection": "all-capture validation KL; rejected captures cost 12 nats",
        "parameters": sum(p.numel() for p in model.parameters()),
        "source_sha256": {
            str(p.relative_to(source_root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source_paths
        },
    }
    if not resume:
        output.mkdir(parents=True)
        write_json(output / "configuration.json", metadata)

        for path in source_paths:
            snapshot = output / "source" / path.relative_to(source_root)
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes(path.read_bytes())

    best = float("inf")
    best_metrics = None
    best_step = 0
    pages_seen = 0
    training_rejections = []
    completed_steps = 0
    elapsed_before = 0.0

    if resume:
        completed_steps, recovered = restore_progress(
            output / "latest.pt",
            metadata=metadata,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            order=order,
            dataset_rng=training.pages.rng,
        )
        best = recovered["best"]
        best_step = recovered["best_step"]
        best_metrics = recovered["best_metrics"]
        pages_seen = recovered["pages_seen"]
        training_rejections = recovered["rejections"]
        elapsed_before = recovered["elapsed_seconds"]

    started = time.perf_counter()

    with (output / "training.jsonl").open("a" if resume else "w") as log:
        for step in range(completed_steps + 1, steps + 1):
            batch, rejected = collate_foregrounds(
                [training[index] for index in order.next_indices()]
            )

            training_rejections.extend({"step": step, **item} for item in rejected)

            if batch is None:
                raise RuntimeError("All captures rejected in a training batch")

            model.train()
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch["image"].cuda(), batch["mask"].cuda())
            loss, metrics = roi_loss(
                prediction, batch["roi_target"].cuda(), batch["roi_valid"].cuda()
            )

            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite ROI training loss")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            scheduler.step()
            pages_seen += len(batch["image"])

            if step == 1 or step % 100 == 0:
                record = {"step": step, "loss": float(loss.detach())}
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()

            if step % 1000 == 0 or step == steps:
                result = evaluate_roi(model, validation)
                write_json(output / f"validation-{step}.json", result)
                selection = result["mean_kl_including_rejections"]

                if selection < best:
                    best, best_step, best_metrics = selection, step, result
                    save_roi_checkpoint(
                        output / "best.pt", model, {**metadata, "step": step}
                    )

                print(
                    json.dumps({"step": step, "validation_kl": selection}), flush=True
                )

            if step % 100 == 0 or step == steps:
                save_progress(
                    output / "latest.pt",
                    metadata=metadata,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    order=order,
                    dataset_rng=training.pages.rng,
                    step=step,
                    summary={
                        "best": best,
                        "best_step": best_step,
                        "best_metrics": best_metrics,
                        "pages_seen": pages_seen,
                        "rejections": training_rejections,
                        "elapsed_seconds": elapsed_before
                        + time.perf_counter()
                        - started,
                    },
                )

    result = {
        "best_step": best_step,
        "best_validation": best_metrics,
        "duration_seconds": elapsed_before + time.perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "page_compositions_seen": pages_seen,
        "training_rejections": training_rejections,
        "parameters": metadata["parameters"],
    }
    write_json(output / "run.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--boundary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--target-mode", choices=("coordinate", "normal-turn"), default="coordinate"
    )
    parser.add_argument("--smoothing-kernel", type=int, default=7)
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument(
        "--input-size", type=int, choices=(128, 256, 384, 512), default=256
    )
    args = parser.parse_args()
    result = train_roi(
        args.manifest,
        args.boundary,
        args.output,
        steps=args.steps,
        resume=args.resume,
        target_mode=args.target_mode,
        smoothing_kernel=args.smoothing_kernel,
        width=args.width,
        input_size=args.input_size,
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "best_validation"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
