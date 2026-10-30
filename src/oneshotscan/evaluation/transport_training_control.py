"""Fixed-training-capture learnability control for joint paper transport."""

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
from torch.nn import functional as F

from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import RGBPages, file_hash, load_rgb_manifest, safe_path
from oneshotscan.geometry.new_method_data import geometry_training_batch
from oneshotscan.geometry.paper_transport import (
    PaperTransport,
    PaperTransportConfig,
    assignment_loss,
    marginal_errors,
)


MANIFEST_SHA256 = "358b232406a60e994ae7599886152eb9a54a2e46d822d716e25223d3bdace294"


def fixed_training_manifest(manifest, destination, *, seed=1733):
    manifest, destination = Path(manifest), Path(destination)

    if destination.parent.resolve() != manifest.parent.resolve():
        raise ValueError("A subset manifest must retain the original dataset root")

    if destination.exists():
        raise FileExistsError("The selected-capture manifest already exists")

    payload = load_rgb_manifest(manifest)
    rng = np.random.default_rng(seed)
    selected = []

    for dataset in ("doc3d", "uvdoc-raw"):
        candidates = [
            entry
            for entry in payload["samples"]
            if entry["split"] == "train" and entry["source_dataset"] == dataset
        ]

        if len(candidates) < 4:
            raise ValueError(
                "The fixed control requires four captures from each source"
            )

        chosen = rng.choice(len(candidates), 4, replace=False)
        selected.extend(candidates[index].copy() for index in chosen)

    validation_ids = {
        entry["id"] for entry in payload["samples"] if entry["split"] == "validation"
    }

    if {entry["id"] for entry in selected} & validation_ids:
        raise ValueError("Training and development identifiers overlap")

    for entry in selected:
        safe_path(manifest.parent, entry["path"])

    subset = dict(payload)
    subset["samples"] = selected
    subset["textures"] = [
        entry for entry in payload["textures"] if entry["split"] == "train"
    ]
    write_json(destination, subset)
    return selected


def distribution(values):
    values = values.detach().float().cpu().numpy().ravel()
    return {
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "maximum": float(values.max()),
    }


def mapping_errors(predicted, reference, *, cache_side=640):
    if predicted.shape != reference.shape:
        predicted = F.interpolate(
            predicted, size=reference.shape[-2:], mode="bilinear", align_corners=True
        )

    return distribution((predicted - reference).norm(dim=1) * ((cache_side - 1) / 2))


def _atomic_checkpoint(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train_control(
    manifest,
    output,
    *,
    steps=2500,
    input_size=256,
    paper_rows=33,
    paper_cols=25,
    batch_size=4,
    seed=1733,
    resume=False,
):
    manifest, output = Path(manifest), Path(output)

    if file_hash(manifest) != MANIFEST_SHA256:
        raise ValueError("Transport training requires the fixed provenance manifest")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "The transport learnability control requires an approved GPU"
        )

    if min(steps, batch_size) < 1 or batch_size > 8:
        raise ValueError("The fixed control requires positive steps and batch <= eight")

    if output.exists() != resume or (output / "summary.json").exists():
        raise FileExistsError(
            "Use a new output or explicitly resume an incomplete control"
        )

    config = PaperTransportConfig(
        input_size=input_size, paper_rows=paper_rows, paper_cols=paper_cols
    )
    source_paths = (
        Path(__file__),
        Path(__file__).parents[1] / "geometry/paper_transport.py",
        Path(__file__).parents[1] / "geometry/new_method_data.py",
        Path(__file__).parents[1] / "geometry/flow_matching.py",
    )
    source_hashes = {str(path): file_hash(path) for path in source_paths}
    identity = {
        "method": "from-scratch globally coupled paper-area transport",
        "config": asdict(config),
        "steps": steps,
        "batch_size": batch_size,
        "seed": seed,
        "manifest_sha256": MANIFEST_SHA256,
        "source_hashes": source_hashes,
        "training_scope": "fixed four Doc3D plus four UVDoc training compositions",
        "objectives": "joint assignment KL + source-area KL + 0.1 aspect SmoothL1",
        "coordinate_loss_used": False,
        "prior_checkpoint_used": False,
    }
    identity_hash = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    output.mkdir(exist_ok=resume)
    device = torch.device("cuda")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = PaperTransport(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    generator = torch.Generator().manual_seed(seed + 1)

    if resume:
        saved = torch.load(output / "last.pt", map_location="cpu", weights_only=False)

        if saved["identity_sha256"] != identity_hash:
            raise ValueError("Resume configuration or frozen source differs")

        cached = torch.load(
            output / "fixed-batch.pt", map_location="cpu", weights_only=False
        )
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_cpu_rng"].cpu())
        torch.cuda.set_rng_state_all([value.cpu() for value in saved["cuda_rng"]])
        generator.set_state(saved["batch_rng"].cpu())
        start_step = saved["step"]
        history = saved["history"]
        print("VERIFIED_RESUME", start_step, file_hash(output / "last.pt"), flush=True)

    else:
        # This small provenance artifact keeps paths beneath the audited corpus root.
        # Moving it to scratch would invalidate RGBPages' containment checks.
        subset_path = manifest.parent / f"{output.name}-manifest.json"
        selected = fixed_training_manifest(manifest, subset_path, seed=seed)
        pages = RGBPages(subset_path, "train", seed=seed)
        batch = geometry_training_batch(
            pages, list(range(8)), input_size=input_size, grid_hw=(177, 121)
        )
        cached = {
            "photo": batch.photo,
            "dense_xy": batch.xy,
            "log_aspect": batch.log_aspect,
            "identifiers": batch.identifiers,
            "prepared_frame_hw": list(pages.input_hw),
            "entries": selected,
            "selected_manifest": str(subset_path),
            "selected_manifest_sha256": file_hash(subset_path),
        }
        torch.save(cached, output / "fixed-batch.pt")

        history = []
        start_step = 0
        write_json(output / "identity.json", {**identity, "sha256": identity_hash})

    if cached["prepared_frame_hw"] != [640, 640]:
        raise ValueError(
            "Training-control pixel diagnostics require the 640 cache frame"
        )

    rgb = cached["photo"].to(device)
    dense_xy = cached["dense_xy"].to(device)
    target_xy = F.interpolate(
        dense_xy, size=config.paper_hw, mode="bilinear", align_corners=True
    )
    target_aspect = cached["log_aspect"].to(device)
    representation_floors = {}

    for grid_hw in ((9, 7), (17, 13), (33, 25), (65, 49), (89, 61)):
        coarse = F.interpolate(
            dense_xy, size=grid_hw, mode="bilinear", align_corners=True
        )
        representation_floors[str(grid_hw)] = mapping_errors(coarse, dense_xy)

    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    for step in range(start_step + 1, steps + 1):
        model.train()
        indices = torch.randperm(8, generator=generator)[:batch_size].to(device)
        learning_rate = 5e-5 + 0.00095 * (1 + math.cos(math.pi * step / steps)) / 2

        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        optimizer.zero_grad(set_to_none=True)
        prediction = model(rgb[indices])
        loss, terms = assignment_loss(
            prediction, target_xy[indices], target_aspect[indices], config.source_hw
        )

        if not loss.isfinite():
            raise FloatingPointError("The assignment likelihood became non-finite")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()

        if step % 100 == 0 or step == steps:
            model.eval()

            with torch.no_grad():
                predictions = [model(rgb[index : index + 1]) for index in range(8)]
                maps = torch.cat([item["xy"] for item in predictions])
                node_errors = mapping_errors(maps, target_xy)
                dense_errors = mapping_errors(maps, dense_xy)
                marginal_error = max(
                    float(value)
                    for item in predictions
                    for value in marginal_errors(
                        item["log_plan"], item["log_paper"], item["log_source"]
                    ).values()
                )

            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach()),
                    "terms": {
                        key: float(value.detach()) for key, value in terms.items()
                    },
                    "query_error_prepared640_px": node_errors,
                    "dense_error_prepared640_px": dense_errors,
                    "marginal_max_abs": marginal_error,
                }
            )
            _atomic_checkpoint(
                output / "last.pt",
                {
                    "identity_sha256": identity_hash,
                    "config": asdict(config),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "torch_cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all(),
                    "batch_rng": generator.get_state(),
                    "step": step,
                    "history": history,
                },
            )
            write_json(output / "progress.json", history[-1])

    if any(file_hash(path) != digest for path, digest in source_hashes.items()):
        raise RuntimeError("Transport source changed during the training control")

    summary = {
        **identity,
        "identity_sha256": identity_hash,
        "qualifying_scanner_result": False,
        "evaluation_scope": "memorized training captures; no development inference",
        "pixel_frame": "640 x 640 prepared-composition coordinates, not native photo pixels",
        "identifiers": list(cached["identifiers"]),
        "selected_manifest": cached["selected_manifest"],
        "selected_manifest_sha256": cached["selected_manifest_sha256"],
        "fixed_batch_sha256": file_hash(output / "fixed-batch.pt"),
        "final_checkpoint_sha256": file_hash(output / "last.pt"),
        "representation_floor_prepared640_px": representation_floors,
        "final": history[-1],
        "history": history,
        "resources": {
            "device": torch.cuda.get_device_name(),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "current_segment_wall_seconds": time.monotonic() - started,
        },
    }
    write_json(output / "summary.json", summary)
    print("SUMMARY", output / "summary.json", flush=True)
    print("SUMMARY_SHA256", file_hash(output / "summary.json"), flush=True)
    print("TRAINING_ONLY_FINAL", summary["final"], flush=True)
    print("RESOURCES", summary["resources"], flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--input-size", type=int, default=256)
    parser.add_argument("--paper-rows", type=int, default=33)
    parser.add_argument("--paper-cols", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1733)
    parser.add_argument("--resume", action="store_true")
    train_control(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
