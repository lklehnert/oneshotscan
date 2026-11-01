"""Matched fresh training arms for material-appearance interventions."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import torch

from oneshotscan.data.counterfactual_rgb import CounterfactualPairs
from oneshotscan.geometry.appearance_invariant_map import (
    AppearanceInvariantMap,
    AppearanceMapConfig,
    appearance_checkpoint,
    state_fingerprint,
)


ARMS = ("natural-control", "texture-intervention", "paired-invariance")
CHECKPOINT_INTERVAL = 500


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def source_hashes():
    package = Path(__file__).resolve().parents[1]
    return {
        str(path.relative_to(package)): sha256(path)
        for path in sorted(package.rglob("*.py"))
    }


def capacity_indices(entries, seed):
    selected = []
    rng = np.random.default_rng(seed)

    for source in ("doc3d", "uvdoc-raw"):
        candidates = [
            index
            for index, entry in enumerate(entries)
            if entry["source_dataset"] == source
        ]

        if len(candidates) < 4:
            raise ValueError("Capacity control needs four training captures per source")

        selected.extend(map(int, rng.choice(candidates, 4, replace=False)))

    return selected


def scheduled_indices(indices, step, groups, seed):
    selected = []

    for slot in range(groups):
        ordinal = (step - 1) * groups + slot
        epoch, position = divmod(ordinal, len(indices))
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 79]))
        selected.append(indices[int(rng.permutation(len(indices))[position])])

    return selected


def pair_loss(predicted, log_aspect, target, target_aspect, *, edge, consistency):
    groups, channels, rows, columns = target.shape
    paired = predicted.reshape(groups, 2, channels, rows, columns)
    paired_aspect = log_aspect.reshape(groups, 2)
    residual = (paired - target[:, None]) * edge
    errors = (residual.square().sum(dim=2) + 1e-8).sqrt()
    mean_error = errors.mean()
    flat = errors.flatten()
    tail = flat.topk(max(1, flat.numel() // 10)).values.mean()
    perimeter = torch.cat(
        (errors[..., 0, :], errors[..., -1, :], errors[..., :, 0], errors[..., :, -1]),
        dim=-1,
    ).mean()
    aspect_error = (paired_aspect - target_aspect[:, None]).abs().mean()
    disagreement = ((paired[:, 0] - paired[:, 1]) * edge).square().sum(dim=1)
    disagreement = (disagreement + 1e-8).sqrt().mean()
    aspect_disagreement = (paired_aspect[:, 0] - paired_aspect[:, 1]).abs().mean()
    supervised = mean_error + 0.25 * tail + 0.25 * perimeter + 10 * aspect_error
    loss = supervised + consistency * (disagreement + 10 * aspect_disagreement)
    terms = {
        "mean_analysis_px": mean_error,
        "tail10_analysis_px": tail,
        "perimeter_analysis_px": perimeter,
        "absolute_log_aspect": aspect_error,
        "pair_disagreement_analysis_px": disagreement,
        "pair_log_aspect_disagreement": aspect_disagreement,
    }
    return loss, terms, errors


def tensor_batch(records, device):
    pixels = np.concatenate([record["rgb"] for record in records])
    target = np.stack([record["xy_unit"] for record in records])
    aspect = np.array([record["log_aspect"] for record in records], dtype=np.float32)
    return (
        torch.from_numpy(pixels).to(device),
        torch.from_numpy(target).to(device),
        torch.from_numpy(aspect).to(device),
    )


def error_summary(errors):
    flat = errors.detach().float().flatten()
    return {
        "median": float(flat.median()),
        "p95": float(torch.quantile(flat, 0.95)),
        "maximum": float(flat.max()),
    }


def train(
    manifest,
    output,
    *,
    arm,
    steps=50000,
    groups=2,
    seed=10403,
    edge=640,
    device="cuda",
    fixed_eight=False,
    resume=False,
    geometry_regime="original",
):
    from oneshotscan.data.rgb_data import RGBPages, load_rgb_manifest

    if arm not in ARMS or steps < 1 or groups < 1:
        raise ValueError(
            "Training requires a valid matched arm and positive work sizes"
        )

    if geometry_regime not in ("original", "flat-render", "physical-bend"):
        raise ValueError("Unknown training geometry regime")

    if geometry_regime != "original" and arm != "natural-control":
        raise ValueError("Physical geometry controls use natural appearance only")

    output = Path(output)

    if output.exists() != resume:
        raise ValueError(
            "Inspect existing training output and request resume explicitly"
        )

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(seed)
    payload = load_rgb_manifest(manifest)
    training_ids = {
        entry["id"] for entry in payload["samples"] if entry["split"] == "train"
    }
    development_ids = {
        entry["id"] for entry in payload["samples"] if entry["split"] == "validation"
    }

    if training_ids & development_ids:
        raise ValueError("Capture IDs overlap the fixed development split")

    config = AppearanceMapConfig(input_edge=edge)
    model = AppearanceInvariantMap(config).to(device)
    initial_fingerprint = state_fingerprint(model)
    identity = {
        "schema": "oneshotscan-appearance-invariance-v1",
        "arm": arm,
        "architecture": "shared fresh spatial-mixing RGB CNN",
        "configuration": asdict(config),
        "manifest_sha256": sha256(manifest),
        "source_sha256": source_hashes(),
        "seed": seed,
        "steps": steps,
        "geometry_groups_per_update": groups,
        "rgb_views_per_group": 2,
        "fixed_eight": fixed_eight,
        "initial_state_sha256": initial_fingerprint,
        "consistency_weight": 0.5 if arm == "paired-invariance" else 0.0,
        "intervention": arm != "natural-control",
        "analysis_frame": "isotropic native-proportion letterbox; pixel-center affine",
        "pretrained_weights": False,
        "ground_truth_in_inference": False,
        "checkpoint_selection": "final prescribed update; no development selection",
        "torch_version": str(torch.__version__),
        "device_type": torch.device(device).type,
    }

    if geometry_regime != "original":
        identity["physical_geometry_regime"] = geometry_regime
        identity["natural_view_probability"] = 0.5
        identity["rendering"] = (
            "perspective-correct, piecewise-developable parallel-crease sheet; "
            "bilinear training-chart lookup and original source RGB resampling"
        )
        identity["lighting_limit"] = (
            "source RGB lighting retained; scalar gain only; "
            "no physically identified relighting"
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
    start_step = 0
    seen = set()
    geometry_views = {}

    if resume:
        state = torch.load(output / "last.pt", map_location="cpu", weights_only=True)

        if state["identity"] != identity or state["step"] >= steps:
            raise ValueError("Resume identity differs or training is already complete")

        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng_cpu"])

        if device.startswith("cuda"):
            torch.cuda.set_rng_state(state["rng_cuda"], device)

        start_step = state["step"]
        seen.update(state["seen_training_ids"])
        geometry_views.update(state.get("geometry_views", {}))
    else:
        output.mkdir(parents=True)
        (output / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")

    pages = RGBPages(manifest, "train", seed=seed)

    if geometry_regime == "original":
        pairs = CounterfactualPairs(pages, edge=edge, seed=seed, grid_hw=config.grid_hw)
    else:
        from oneshotscan.data.physical_rebend import PhysicalBendPairs

        pairs = PhysicalBendPairs(
            pages,
            edge=edge,
            seed=seed,
            grid_hw=config.grid_hw,
            geometry_regime=geometry_regime,
        )

    indices = (
        capacity_indices(pages.entries, seed)
        if fixed_eight
        else list(range(len(pages)))
    )
    frozen = (
        {
            index: pairs.pair(index, 0, intervene=identity["intervention"])
            for index in indices
        }
        if fixed_eight
        else {}
    )
    started = time.perf_counter()
    history = []

    for step in range(start_step + 1, steps + 1):
        selected = scheduled_indices(indices, step, groups, seed)
        records = [
            (
                frozen[index]
                if fixed_eight
                else pairs.pair(index, step, intervene=identity["intervention"])
            )
            for index in selected
        ]
        seen.update(record["id"] for record in records)

        for record in records:
            view = record.get("geometry_view", "original")
            geometry_views[view] = geometry_views.get(view, 0) + 1

        pixels, target, target_aspect = tensor_batch(records, device)
        warmup = min(500, max(1, steps // 10))
        progress = max(0, step - warmup) / max(1, steps - warmup)
        learning_rate = 0.00002 + 0.00028 * (1 + math.cos(math.pi * progress)) / 2
        learning_rate *= min(1, step / warmup)

        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate

        optimizer.zero_grad(set_to_none=True)
        predicted, log_aspect = model(pixels)
        loss, terms, errors = pair_loss(
            predicted,
            log_aspect,
            target,
            target_aspect,
            edge=edge,
            consistency=identity["consistency_weight"],
        )

        if not torch.isfinite(loss):
            raise ValueError("The geometry training objective became non-finite")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
        optimizer.step()

        if step % 100 == 0 or step == steps:
            record = {
                "step": step,
                "loss": float(loss.detach()),
                "terms": {name: float(value.detach()) for name, value in terms.items()},
                "mapping_training_analysis_px": error_summary(errors),
                "seen_training_ids": len(seen),
                "geometry_groups_presented": step * groups,
                "rgb_views_presented": step * groups * 2,
                "learning_rate": learning_rate,
                "segment_wall_seconds": time.perf_counter() - started,
            }
            history.append(record)
            print(json.dumps(record), flush=True)

        if step % CHECKPOINT_INTERVAL == 0 or step == steps:
            state = appearance_checkpoint(
                model,
                identity,
                step=step,
                optimizer=optimizer.state_dict(),
                rng_cpu=torch.get_rng_state(),
                rng_cuda=(
                    torch.cuda.get_rng_state(device)
                    if device.startswith("cuda")
                    else None
                ),
                seen_training_ids=sorted(seen),
                geometry_views=geometry_views,
            )
            temporary = output / "last.pt.tmp"
            torch.save(state, temporary)
            temporary.replace(output / "last.pt")

    fixed_errors = []

    if fixed_eight:
        model.eval()

        with torch.no_grad():
            for index in indices:
                pixels, target, target_aspect = tensor_batch([frozen[index]], device)
                predicted, log_aspect = model(pixels)
                _, _, errors = pair_loss(
                    predicted,
                    log_aspect,
                    target,
                    target_aspect,
                    edge=edge,
                    consistency=identity["consistency_weight"],
                )
                fixed_errors.append(errors.flatten().cpu())

    summary = {
        "identity": identity,
        "complete": True,
        "completed_steps": steps,
        "history": history,
        "seen_training_ids": sorted(seen),
        "geometry_views": geometry_views,
        "checkpoint_sha256": sha256(output / "last.pt"),
        "final_parameter_sha256": state_fingerprint(model),
        "fixed_training_analysis_px": (
            error_summary(torch.cat(fixed_errors)) if fixed_errors else None
        ),
        "qualifies_native_scanner_accuracy": False,
        "resources": {
            "device": (
                torch.cuda.get_device_name(device)
                if device.startswith("cuda")
                else "cpu"
            ),
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated(device)
                if device.startswith("cuda")
                else 0
            ),
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "segment_wall_seconds": time.perf_counter() - started,
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY", output / "summary.json", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--seed", type=int, default=10403)
    parser.add_argument("--edge", type=int, default=640)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fixed-eight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--geometry-regime",
        default="original",
        choices=("original", "flat-render", "physical-bend"),
    )
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
