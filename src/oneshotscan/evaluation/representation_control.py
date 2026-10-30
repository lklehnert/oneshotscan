"""Training-only controls for analytic programs and source-function operators."""

import argparse
from dataclasses import asdict
from hashlib import sha256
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
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.data.fixed_training import (
    MANIFEST_SHA256,
    fixed_training_manifest,
)
from oneshotscan.geometry.analytic_warp_program import (
    AnalyticProgramNet,
    WarpProgramConfig,
    execute_program,
    initial_program,
)
from oneshotscan.geometry.function_transport import (
    FunctionTransportConfig,
    FunctionTransportNet,
    algebra_residuals,
    function_transport_loss,
    material_grid,
    recover_coordinates,
)
from oneshotscan.geometry.new_method_data import geometry_training_batch


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def numeric_distribution(values):
    values = values.detach().double().cpu().numpy().ravel()

    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("A numeric distribution needs finite nonempty values")

    return {
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "maximum": float(values.max()),
    }


def prepared_errors(actual, expected):
    return numeric_distribution((actual - expected).norm(dim=1) * (639 / 2))


def prepare(manifest, output, *, seed=4547, input_size=384):
    manifest, output = Path(manifest), Path(output)

    if file_hash(manifest) != MANIFEST_SHA256:
        raise ValueError("The expanded manifest identity changed")

    if output.exists():
        raise FileExistsError("Training-control data require an exclusive output path")

    subset = manifest.parent / f"{output.name}-manifest.json"
    selected = fixed_training_manifest(manifest, subset, seed=seed)
    pages = RGBPages(subset, "train", seed=seed)
    batch = geometry_training_batch(
        pages, list(range(8)), input_size=input_size, grid_hw=(177, 121)
    )

    if tuple(pages.input_hw) != (640, 640):
        raise ValueError("The fixed control requires the repaired 640 corpus")

    payload = {
        "photo": batch.photo,
        "dense_xy": batch.xy,
        "log_aspect": batch.log_aspect,
        "identifiers": list(batch.identifiers),
        "prepared_frame_hw": [640, 640],
        "manifest_sha256": MANIFEST_SHA256,
        "subset_manifest": str(subset),
        "subset_manifest_sha256": file_hash(subset),
        "seed": seed,
    }
    output.mkdir()
    torch.save(payload, output / "fixed-batch.pt")
    write_json(
        output / "receipt.json",
        {
            "schema": "oneshotscan-program-function-training8-v1",
            "training_only": True,
            "identifiers": payload["identifiers"],
            "sources": [entry["source_dataset"] for entry in selected],
            "manifest_sha256": MANIFEST_SHA256,
            "subset_manifest_sha256": file_hash(subset),
            "fixed_batch_sha256": file_hash(output / "fixed-batch.pt"),
            "prepared_frame_hw": [640, 640],
            "rgb_input_hw": list(batch.photo.shape[-2:]),
        },
    )
    print("PREPARED", output, flush=True)


def load_data(data, device):
    data = Path(data)
    receipt = json.loads((data / "receipt.json").read_text())

    if receipt["fixed_batch_sha256"] != file_hash(data / "fixed-batch.pt"):
        raise ValueError("Fixed training data identity changed")

    batch = torch.load(data / "fixed-batch.pt", map_location=device, weights_only=True)

    if batch["prepared_frame_hw"] != [640, 640] or len(batch["identifiers"]) != 8:
        raise ValueError("The fixed control requires eight 640-frame training captures")

    if batch["manifest_sha256"] != MANIFEST_SHA256:
        raise ValueError("Training data originate from a different manifest")

    return batch, receipt


def configure(device, seed):
    device = torch.device(device)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    return device


def resources(device, started):
    return {
        "device": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        ),
        "peak_cuda_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        ),
        "peak_process_ram_bytes": int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        ),
        "segment_wall_seconds": time.monotonic() - started,
    }


def source_identity():
    from oneshotscan.geometry import analytic_warp_program, function_transport

    return {
        Path(path).name: file_hash(path)
        for path in (
            __file__,
            analytic_warp_program.__file__,
            function_transport.__file__,
        )
    }


def save_checkpoint(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def decode_prediction(prediction, output_hw):
    if "operator" in prediction:
        values = F.interpolate(
            prediction["operator"], size=output_hw, mode="bilinear", align_corners=True
        )
        return recover_coordinates(values)

    return F.interpolate(
        prediction["xy"], size=output_hw, mode="bilinear", align_corners=True
    )


def train(
    data, output, *, kind="operator", steps=2500, seed=4547, device="cuda", resume=False
):
    device = configure(device, seed)
    output = Path(output)
    cached, receipt = load_data(data, device)
    config = (
        WarpProgramConfig()
        if kind == "program"
        else FunctionTransportConfig(coordinate_control=kind == "coordinate")
    )
    model = (
        AnalyticProgramNet(config)
        if kind == "program"
        else FunctionTransportNet(config)
    )
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    dense_xy = cached["dense_xy"]
    grid_hw = (89, 61) if kind == "program" else config.material_hw
    target_xy = F.interpolate(
        dense_xy, size=grid_hw, mode="bilinear", align_corners=True
    )
    identity = {
        "schema": "oneshotscan-program-function-training8-v1",
        "kind": kind,
        "config": asdict(config),
        "seed": seed,
        "steps": steps,
        "batch_size": 4,
        "data_receipt": receipt,
        "source_sha256": source_identity(),
        "prior_checkpoint_used": False,
        "training_scope": "four Doc3D and four UVDoc fixed training compositions",
        "score_frame": "prepared 640x640 cache pixels; training only",
        "inference_inputs": ["RGB photograph"],
    }
    identity_hash = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    history = []
    first_step = 0
    generator = torch.Generator().manual_seed(seed + 1)

    if resume:
        saved = torch.load(output / "last.pt", map_location="cpu", weights_only=True)

        if saved["identity_sha256"] != identity_hash:
            raise ValueError("Resume code, data or training configuration differs")

        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        generator.set_state(saved["batch_rng"])

        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])

        history = saved["history"]
        first_step = saved["step"]
        print("VERIFIED_RESUME", first_step, file_hash(output / "last.pt"), flush=True)
    else:
        output.mkdir()
        write_json(output / "identity.json", {**identity, "sha256": identity_hash})

    started = time.monotonic()

    for step in range(first_step + 1, steps + 1):
        model.train()
        indices = torch.randperm(8, generator=generator)[:4].to(device)
        learning_rate = 3e-5 + 0.00097 * (1 + math.cos(math.pi * step / steps)) / 2

        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        optimizer.zero_grad(set_to_none=True)

        if kind == "program":
            prediction = model(cached["photo"][indices], grid_hw=grid_hw)
            fit = F.mse_loss(prediction["xy"], target_xy[indices])
            aspect = F.smooth_l1_loss(
                prediction["log_aspect"], cached["log_aspect"][indices]
            )
            loss = fit + 0.1 * aspect
            terms = {"coordinate_fit": fit, "aspect": aspect}
        else:
            prediction = model(cached["photo"][indices])
            loss, terms = function_transport_loss(
                prediction, target_xy[indices], cached["log_aspect"][indices]
            )

        if not torch.isfinite(loss):
            raise FloatingPointError("Training loss became non-finite")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()

        if step % 100 == 0 or step == steps:
            model.eval()

            with torch.no_grad():
                prediction = (
                    model(cached["photo"], grid_hw=(177, 121))
                    if kind == "program"
                    else model(cached["photo"])
                )
                actual = decode_prediction(prediction, dense_xy.shape[-2:])
                entry = {
                    "step": step,
                    "loss": float(loss),
                    "terms": {
                        name: float(value.detach()) for name, value in terms.items()
                    },
                    "mapping_prepared640_px": prepared_errors(actual, dense_xy),
                    "aspect_relative_error": numeric_distribution(
                        (prediction["log_aspect"] - cached["log_aspect"])
                        .exp()
                        .sub(1)
                        .abs()
                    ),
                }

                if "operator" in prediction:
                    entry["algebra_residual"] = numeric_distribution(
                        algebra_residuals(prediction["operator"]).abs()
                    )

            history.append(entry)
            print(json.dumps(entry, sort_keys=True), flush=True)
            save_checkpoint(
                output / "last.pt",
                {
                    "identity": identity,
                    "identity_sha256": identity_hash,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "history": history,
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": (
                        torch.cuda.get_rng_state_all() if device.type == "cuda" else []
                    ),
                    "batch_rng": generator.get_state(),
                },
            )

    summary = {
        "identity": identity,
        "identity_sha256": identity_hash,
        "checkpoint_sha256": file_hash(output / "last.pt"),
        "history": history,
        "final": history[-1],
        "resources": resources(device, started),
        "qualifies_native_target": False,
    }
    write_json(output / "summary.json", summary)
    print("SUMMARY", output / "summary.json", flush=True)
    print(
        "TRAINING_ONLY_FINAL", json.dumps(summary["final"], sort_keys=True), flush=True
    )


def fit_program(data, output, *, steps=2000, seed=4547, device="cuda"):
    device = configure(device, seed)
    output = Path(output)
    cached, receipt = load_data(data, device)
    config = WarpProgramConfig()
    parameters = initial_program(config, 8, device=device)
    target = cached["dense_xy"]
    points = material_grid(target.shape[-2:], device=device)
    design = torch.cat(
        (points[0].flatten(1).T, torch.ones(points.numel() // 2, 1, device=device)),
        dim=1,
    )
    # An annotation-assisted affine start isolates grammar capacity from RGB prediction.
    batched_design = design[None].expand(len(target), -1, -1).contiguous()
    affine = torch.linalg.lstsq(
        batched_design, target.flatten(2).transpose(1, 2), driver="gels"
    ).solution
    parameters[:, :6] = affine.transpose(1, 2).reshape(8, 6)
    parameters = torch.nn.Parameter(parameters)
    optimizer = torch.optim.Adam([parameters], lr=0.015)
    output.mkdir()
    started = time.monotonic()
    history = []

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        actual = execute_program(parameters, config, points)
        loss = (actual - target).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([parameters], 10, error_if_nonfinite=True)
        optimizer.step()

        for group in optimizer.param_groups:
            group["lr"] = 0.0005 + 0.0145 * (1 + math.cos(math.pi * step / steps)) / 2

        if step % 100 == 0 or step == steps:
            with torch.no_grad():
                actual = execute_program(parameters, config, points)
                entry = {
                    "step": step,
                    "mapping_prepared640_px": prepared_errors(actual, target),
                }

            history.append(entry)
            print(json.dumps(entry), flush=True)
            save_checkpoint(
                output / "last.pt",
                {
                    "parameters": parameters.detach(),
                    "step": step,
                    "history": history,
                    "config": asdict(config),
                    "data_receipt": receipt,
                },
            )

    write_json(
        output / "summary.json",
        {
            "annotation_assisted": True,
            "training_only": True,
            "qualifies_native_target": False,
            "config": asdict(config),
            "history": history,
            "final": history[-1],
            "resources": resources(device, started),
            "source_sha256": source_identity(),
        },
    )
    print("SUMMARY", output / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--manifest", required=True)
    prepare_parser.add_argument("--output", required=True)
    prepare_parser.add_argument("--input-size", type=int, default=384)
    prepare_parser.add_argument("--seed", type=int, default=4547)

    for name in ("train", "fit-program"):
        command_parser = commands.add_parser(name)
        command_parser.add_argument("--data", required=True)
        command_parser.add_argument("--output", required=True)
        command_parser.add_argument(
            "--steps", type=int, default=2500 if name == "train" else 2000
        )
        command_parser.add_argument("--seed", type=int, default=4547)
        command_parser.add_argument("--device", default="cuda")

        if name == "train":
            command_parser.add_argument(
                "--kind",
                choices=("operator", "coordinate", "program"),
                default="operator",
            )
            command_parser.add_argument("--resume", action="store_true")

    args = vars(parser.parse_args())
    command = args.pop("command")

    if command == "prepare":
        prepare(**args)
    elif command == "train":
        train(**args)
    else:
        fit_program(**args)


if __name__ == "__main__":
    main()
