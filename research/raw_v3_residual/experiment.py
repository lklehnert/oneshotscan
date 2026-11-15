"""Receipted anchor cache, fixed-chart scoring, loss and resumable CUDA training."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.geometry.rgb_grid import RGBGridPredictor, UPSTREAM_CHECKPOINT_SHA256
from oneshotscan.pipeline.raw_scan import check_grid
from research.raw_v3_learning.data import INPUT_HW
from research.raw_v3_residual.data import NativeTrainingCorpus, augment_training
from research.raw_v3_residual.model import (
    NativeResidual,
    ResidualConfig,
    guard_proposal,
    pixel_maps,
    resize_map,
    supported_nodes,
)


PROTOCOL = Path("docs/raw-v3-residual-protocol.md")
MANIFEST_SHA256 = "35bfb05f9380d9c796aeb6ab61713ccf3a218e848e3d276b3729f93937b2e927"
SELECTION_SHA256 = "995584cfea8a98c6bdc50c54a7edaaa42acb87a2c17618b6a4206dffca16cf57"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_hashes():
    paths = sorted(Path("research/raw_v3_residual").glob("*.py")) + [
        Path("scripts/train_raw_v3_residual.py"),
        PROTOCOL,
        Path("research/raw_v3_learning/data.py"),
        Path("scripts/fetch_raw_v3_training.py"),
        Path("src/oneshotscan/geometry/rgb_grid.py"),
        Path("src/oneshotscan/_vendor/uvdoc.py"),
        Path("src/oneshotscan/data/io.py"),
        Path("src/oneshotscan/pipeline/raw_scan.py"),
        Path("src/oneshotscan/geometry/boundary_refinement.py"),
    ]
    return {str(path): sha256(path) for path in paths}


def corpus_identity(corpus):
    return {
        "manifest_sha256": corpus.manifest_sha256,
        "selection_sha256": corpus.manifest["selection_sha256"],
        "anchor_sha256": UPSTREAM_CHECKPOINT_SHA256,
        "chart": "fixed native material chart; endpoints; no C4 selection",
    }


def validate_corpus(corpus):
    identity = corpus_identity(corpus)
    if (
        identity["manifest_sha256"] != MANIFEST_SHA256
        or identity["selection_sha256"] != SELECTION_SHA256
        or len(corpus.train) != 512
        or len(corpus.development) != 64
    ):
        raise ValueError("Residual experiment requires the pinned 512/64 corpus")


def prepare_anchors(corpus, checkpoint, cache):
    """GPU-only RGB inference. Never call target/native_target or open MAT labels."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Validated CUDA required for anchor inference; no CPU fallback"
        )

    torch.set_num_threads(2)
    validate_corpus(corpus)
    if sha256(checkpoint) != UPSTREAM_CHECKPOINT_SHA256:
        raise ValueError("Published anchor checkpoint changed")

    cache = Path(cache)
    if cache.exists():
        return load_anchors(corpus, cache)

    cache.mkdir(parents=True, exist_ok=False)
    predictor = RGBGridPredictor(checkpoint, device="cuda")
    records = corpus.train + corpus.development
    maps = []

    with torch.inference_mode():
        for index, record in enumerate(records):
            grid, _ = predictor.model(corpus.rgb(record)[None].cuda())
            maps.append(grid[0].cpu().numpy())
            if (index + 1) % 64 == 0:
                print(json.dumps({"anchor_completed": index + 1}), flush=True)

    maps = np.stack(maps)
    if maps.shape != (576, 2, 45, 31) or not np.isfinite(maps).all():
        raise ValueError("Published anchor returned malformed maps")

    np.savez_compressed(
        cache / "anchors.npz",
        ids=np.asarray([x["id"] for x in records]),
        normalized_xy=maps,
    )
    write_json(
        cache / "receipt.json",
        {
            **corpus_identity(corpus),
            "predictions_sha256": sha256(cache / "anchors.npz"),
            "rgb_only": True,
            "count": len(records),
        },
    )
    return load_anchors(corpus, cache)


def load_anchors(corpus, cache):
    cache = Path(cache)
    receipt = json.loads((cache / "receipt.json").read_text())
    if any(receipt.get(key) != value for key, value in corpus_identity(corpus).items()):
        raise ValueError("Anchor cache source identity changed")

    if receipt.get("rgb_only") is not True or receipt.get("count") != 576:
        raise ValueError("Incomplete or unsupported anchor receipt")

    if sha256(cache / "anchors.npz") != receipt["predictions_sha256"]:
        raise ValueError("Frozen anchor predictions changed")

    with np.load(cache / "anchors.npz", allow_pickle=False) as saved:
        ids, maps = saved["ids"], saved["normalized_xy"]
    records = corpus.train + corpus.development
    if (
        ids.tolist() != [x["id"] for x in records]
        or maps.shape != (576, 2, 45, 31)
        or not np.isfinite(maps).all()
    ):
        raise ValueError("Anchor cache IDs, shape or finiteness changed")
    return {
        str(key): torch.from_numpy(value.copy())
        for key, value in zip(ids, maps, strict=True)
    }


def determinants(xy):
    top = xy[:, :, :-1, 1:] - xy[:, :, :-1, :-1]
    bottom = xy[:, :, 1:, 1:] - xy[:, :, 1:, :-1]
    left = xy[:, :, 1:, :-1] - xy[:, :, :-1, :-1]
    right = xy[:, :, 1:, 1:] - xy[:, :, :-1, 1:]

    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    return torch.stack(
        [
            cross(top, left),
            cross(top, right),
            cross(bottom, left),
            cross(bottom, right),
        ],
        dim=1,
    )


def residual_loss(prediction, target, anchor):
    if prediction.shape != target.shape or not torch.isfinite(target).all():
        raise ValueError("Invalid native supervision")

    anchor = resize_map(anchor, target.shape[-2:])
    scale = prediction.new_tensor([487, 711])[None, :, None, None] / 2
    predicted_px, target_px = prediction * scale, target * scale
    coordinates = F.smooth_l1_loss(predicted_px, target_px, beta=1)

    derivatives = (
        sum(
            (torch.diff(predicted_px, dim=axis) - torch.diff(target_px, dim=axis))
            .abs()
            .mean()
            for axis in (-2, -1)
        )
        / 2
    )

    correction_px = (prediction - anchor) * scale
    curvature = (
        sum(torch.diff(correction_px, n=2, dim=axis).abs().mean() for axis in (-2, -1))
        / 2
    )

    ratio = determinants(prediction) / determinants(anchor).clamp_min(1e-8)
    folds = F.relu(0.25 - ratio).mean()

    supported = (anchor.abs() <= 1).all(dim=1, keepdim=True).to(prediction.dtype)
    outside = (F.relu(prediction.abs() - 1) * scale * supported).mean()

    return coordinates + 0.1 * derivatives + 0.02 * curvature + 2 * folds + 2 * outside


def fixed_errors(prediction, target, source_hw=INPUT_HW):
    """All native nodes retained, no per-reference orientation or gauge search."""
    if target.shape != prediction.shape or not np.isfinite(target).all():
        raise ValueError("Invalid native reference geometry")

    penalty = float(np.hypot(*source_hw))
    try:
        check_grid(prediction)
    except ValueError as error:
        return np.full(target.shape[:2], penalty), str(error)

    errors = np.linalg.norm(prediction - target, axis=-1)
    errors[~supported_nodes(prediction, source_hw)] = penalty
    return errors, None


def model_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def summarize(errors):
    values = np.stack(errors)
    return {
        "median_px": float(np.median(values)),
        "p95_px": float(np.quantile(values, 0.95)),
        "maximum_px": float(values.max()),
        "mean_capture_median_px": float(np.median(values, axis=(1, 2)).mean()),
    }


def evaluate(model, corpus, anchors, output, step, *, device):
    """One immutable all-capture prediction receipt BEFORE any development labels."""
    directory = Path(output) / f"development-{step:05d}"
    weight_hash = model_hash(model)
    if directory.exists():
        if (directory / "report.json").is_file():
            report = json.loads((directory / "report.json").read_text())
            receipt = json.loads((directory / "receipt.json").read_text())
            if (
                receipt["model_sha256"] != weight_hash
                or sha256(directory / "predictions.npz")
                != receipt["predictions_sha256"]
                or sha256(directory / "errors.npz") != report["errors_sha256"]
                or receipt["ids"] != [x["id"] for x in corpus.development]
            ):
                raise ValueError("Completed development evidence changed on replay")
            return report
        # Preserve partial evidence instead of silently overwriting an interrupted pass.
        directory.rename(
            directory.with_name(directory.name + f".interrupted-{time.time_ns()}")
        )

    directory.mkdir(parents=True, exist_ok=False)
    baseline, raw, accepted, reasons = [], [], [], []
    model.eval()

    with torch.inference_mode():
        for record in corpus.development:
            anchor = anchors[record["id"]][None].to(device)
            rgb = corpus.rgb(record)[None].to(device)
            original = pixel_maps(resize_map(anchor, model.config.grid_hw)[0], INPUT_HW)
            proposal = pixel_maps(model(rgb, anchor)[0], INPUT_HW)

            try:
                result, reason = guard_proposal(
                    original, proposal, INPUT_HW, model.config
                )
            except ValueError as error:
                result, reason = original.copy(), "invalid-anchor: " + str(error)

            baseline.append(original)
            raw.append(proposal)
            accepted.append(result)
            reasons.append(reason or "")

    ids = [x["id"] for x in corpus.development]
    path = directory / "predictions.npz"
    np.savez_compressed(
        path,
        ids=np.asarray(ids),
        anchor_xy=np.stack(baseline),
        raw_xy=np.stack(raw),
        accepted_xy=np.stack(accepted),
        rejection=np.asarray(reasons),
    )
    receipt = {
        "model_sha256": weight_hash,
        "predictions_sha256": sha256(path),
        "ids": ids,
        "all_predictions_before_labels": True,
        "grid_alignment": "endpoints",
        "chart": "fixed native; no C4",
    }
    write_json(directory / "receipt.json", receipt)
    if sha256(path) != receipt["predictions_sha256"]:
        raise ValueError("Predictions changed before label access")

    # Score the persisted values, not a potentially different in-memory forward.
    with np.load(path, allow_pickle=False) as saved:
        baseline, accepted, reasons = (
            saved["anchor_xy"],
            saved["accepted_xy"],
            saved["rejection"],
        )

    base_errors, candidate_errors, selection, rows = [], [], [], []
    for index, record in enumerate(corpus.development):
        target = pixel_maps(corpus.native_target(record), INPUT_HW)
        old, base_failure = fixed_errors(baseline[index], target)
        new, failure = fixed_errors(accepted[index], target)
        base_errors.append(old)
        candidate_errors.append(new)
        selection.append(
            float(np.hypot(*INPUT_HW)) if reasons[index] else float(np.median(new))
        )
        rows.append(
            {
                "id": record["id"],
                "anchor_median_px": float(np.median(old)),
                "median_px": float(np.median(new)),
                "p95_px": float(np.quantile(new, 0.95)),
                "delta_median_px": float(np.median(new) - np.median(old)),
                "raw_rejection": str(reasons[index]) or None,
                "failure": failure,
                "anchor_failure": base_failure,
                "anchor_unsupported_nodes": int(
                    (~supported_nodes(baseline[index], INPUT_HW)).sum()
                ),
                "unsupported_nodes": int(
                    (~supported_nodes(accepted[index], INPUT_HW)).sum()
                ),
            }
        )

    np.savez_compressed(
        directory / "errors.npz",
        ids=np.asarray(ids),
        anchor_errors=np.stack(base_errors),
        candidate_errors=np.stack(candidate_errors),
    )

    report = {
        "step": step,
        "anchor": summarize(base_errors),
        "candidate": summarize(candidate_errors),
        "selection_score": float(np.mean(selection)),
        "raw_rejected": int(sum(bool(x) for x in reasons)),
        "per_capture": rows,
        "anchor_unsupported_nodes": sum(
            row["anchor_unsupported_nodes"] for row in rows
        ),
        "candidate_unsupported_nodes": sum(row["unsupported_nodes"] for row in rows),
        "chart": "Fixed native89x61 material chart; no target-driven orientation",
        "warning": "Consumed additional-training development; overlaps original pretraining, not independent evidence.",
        "errors_sha256": sha256(directory / "errors.npz"),
    }
    write_json(directory / "report.json", report)
    return report


def save_checkpoint(path, model, optimizer, step, config, best):
    path = Path(path)
    temporary = path.with_suffix(".part")
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "step": step,
            "config": config,
            "best": best,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            ),
        },
        temporary,
    )
    temporary.replace(path)
    write_json(path.with_suffix(".sha256.json"), {"sha256": sha256(path), "step": step})


def load_checkpoint(path, model, optimizer, config, *, device):
    path = Path(path)
    receipt = json.loads(path.with_suffix(".sha256.json").read_text())
    if sha256(path) != receipt["sha256"]:
        raise ValueError("Checkpoint hash mismatch")

    payload = torch.load(path, map_location=device, weights_only=True)
    if payload["config"] != config or payload["step"] != receipt["step"]:
        raise ValueError("Resume config/data/source identity changed")

    model.load_state_dict(payload["model_state"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state"])
    torch.set_rng_state(payload["torch_rng"].cpu())
    if payload["cuda_rng"]:
        torch.cuda.set_rng_state_all([state.cpu() for state in payload["cuda_rng"]])
    return payload["step"], payload["best"]


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Actual validated CUDA required; no CPU training fallback")

    torch.set_num_threads(2)
    torch.manual_seed(20261115)
    torch.cuda.manual_seed_all(20261115)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    corpus = NativeTrainingCorpus(args.data)
    validate_corpus(corpus)
    if sha256(args.checkpoint) != UPSTREAM_CHECKPOINT_SHA256:
        raise ValueError("Published anchor checkpoint changed")

    anchors = load_anchors(corpus, args.cache)

    model = NativeResidual().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    steps, interval = (4, 4) if args.smoke else (2000, 250)

    config = {
        **corpus_identity(corpus),
        "network": model.config.to_dict(),
        "sources": source_hashes(),
        "anchor_cache_sha256": sha256(Path(args.cache) / "anchors.npz"),
        "steps": steps,
        "eval_every": interval,
        "batch_size": 4,
        "seed": 20261115,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "gradient_clip": 10,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
    }

    output = Path(args.output)
    if args.resume:
        if json.loads((output / "config.json").read_text()) != config:
            raise ValueError("Frozen run configuration changed")
        start, best = load_checkpoint(
            output / "last.pt", model, optimizer, config, device="cuda"
        )
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "config.json", config)
        (output / "protocol.md").write_bytes(PROTOCOL.read_bytes())
        initial = evaluate(model, corpus, anchors, output, 0, device="cuda")
        start, best = 0, {"step": 0, "score": initial["selection_score"]}
        save_checkpoint(output / "step-00000.pt", model, optimizer, 0, config, best)
        save_checkpoint(output / "last.pt", model, optimizer, 0, config, best)

    print(json.dumps(config), flush=True)
    clock = time.monotonic()

    with (output / "training.jsonl").open("a") as log:
        for step in range(start + 1, steps + 1):
            batch = [
                corpus.train[i] for i in torch.randint(len(corpus.train), (4,)).tolist()
            ]
            images = torch.stack([corpus.rgb(record) for record in batch]).cuda()
            anchor = torch.stack([anchors[record["id"]] for record in batch]).cuda()
            target = torch.stack(
                [corpus.native_target(record) for record in batch]
            ).cuda()
            images, anchor, target = augment_training(images, anchor, target)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            predicted = model(images, anchor)
            loss = residual_loss(predicted, target, anchor)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite native residual loss")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 10, error_if_nonfinite=True
            )
            optimizer.step()

            if step == 1 or step % 20 == 0 or step == steps:
                row = {
                    "step": step,
                    "loss_px": float(loss.detach()),
                    "elapsed_s": time.monotonic() - clock,
                    "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
                }
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)

            if step % interval == 0 or step == steps:
                if source_hashes() != config["sources"]:
                    raise ValueError("Frozen experiment source changed during training")
                report = evaluate(model, corpus, anchors, output, step, device="cuda")
                if report["selection_score"] < best["score"]:
                    best = {"step": step, "score": report["selection_score"]}
                save_checkpoint(
                    output / f"step-{step:05d}.pt", model, optimizer, step, config, best
                )
                print(
                    json.dumps(
                        {
                            "development_step": step,
                            "score": report["selection_score"],
                            "best": best,
                        }
                    ),
                    flush=True,
                )

            if step % 25 == 0 or step % interval == 0 or step == steps:
                save_checkpoint(
                    output / "last.pt", model, optimizer, step, config, best
                )

    write_json(
        output / "completed.json",
        {
            "step": steps,
            "best": best,
            "selected_checkpoint": f"step-{best['step']:05d}.pt",
            "selected_sha256": sha256(output / f"step-{best['step']:05d}.pt"),
            "sources_unchanged": source_hashes() == config["sources"],
        },
    )
