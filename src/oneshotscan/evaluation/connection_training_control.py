"""Training-only RGB learnability control for mapping-connection targets."""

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

from oneshotscan.data.fixed_training import canonical_target
from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import file_hash
from oneshotscan.evaluation.mapping_connection_control import errors_with_support
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.connection_rgb import (
    ConnectionRGB,
    ConnectionRGBConfig,
    initial_feature_hash,
    save_connection_rgb,
)
from oneshotscan.geometry.mapping_connection import (
    connection_targets,
    gauge_indices,
    reconstruct_connection,
)


NATIVE_MANIFEST_SHA256 = (
    "24d17eb7f91e2f7fc3500551670b21705062931f742eb02315fef44278107286"
)
FIXED_DATA_SHA256 = "f7476cdc1ed773a993933ee205ddbd35baea7835abe49a08af85beebd840a341"
ANALYSIS_EDGE = 640


def source_identity():
    root = Path(__file__).resolve().parents[1]
    names = (
        "geometry/mapping_connection.py",
        "geometry/connection_rgb.py",
        "evaluation/mapping_connection_control.py",
        "evaluation/connection_training_control.py",
        "data/fixed_training.py",
    )
    return {name: file_hash(root / name) for name in names}


def encode_targets(mapping, config):
    field = sample_grid(mapping, unit_lattice(config.grid_hw))
    coefficients = connection_targets(field)
    encoded = np.arcsinh(coefficients / config.coefficient_scale)
    anchors = field.reshape(-1, 2)[gauge_indices(config.grid_hw)]
    return field, encoded, anchors


def load_fixed_training(data, manifest, config):
    data, manifest = Path(data), Path(manifest)
    path = data / "fixed-compositions.npz"

    if file_hash(path) != FIXED_DATA_SHA256:
        raise ValueError("The previously frozen eight-capture data identity changed")

    if file_hash(manifest) != NATIVE_MANIFEST_SHA256:
        raise ValueError("The provenance-checked native-frame manifest changed")

    payload = json.loads(manifest.read_text())
    entries = {entry["id"]: entry for entry in payload["samples"]}
    images, fields, encoded, anchors, aspects, references = [], [], [], [], [], []

    with np.load(path, allow_pickle=False) as arrays:
        identifiers = arrays["ids"].tolist()

        if len(identifiers) != 8 or len(set(identifiers)) != 8:
            raise ValueError(
                "The learnability control needs eight unique training captures"
            )

        counts = {"doc3d": 0, "uvdoc-raw": 0}

        for index, identifier in enumerate(identifiers):
            entry = entries[identifier]

            if entry["split"] != "train" or entry["source_dataset"] not in counts:
                raise ValueError(
                    "Control images must belong to the allowed training sources"
                )

            counts[entry["source_dataset"]] += 1
            image = arrays["images"][index]
            reference, aspect = canonical_target(
                arrays[f"xy_{index}"], arrays[f"xyz_{index}"]
            )
            reference = reference.astype(np.float64) / (ANALYSIS_EDGE - 1)
            field, values, gauge = encode_targets(reference, config)
            overview = cv2.resize(
                image,
                (config.input_edge, config.input_edge),
                interpolation=cv2.INTER_AREA,
            )
            images.append(overview.transpose(2, 0, 1))
            fields.append(field)
            encoded.append(values)
            anchors.append(gauge)
            aspects.append(math.log(aspect))
            references.append(reference)

    if counts != {"doc3d": 4, "uvdoc-raw": 4}:
        raise ValueError("The fixed control must contain four captures per source")

    tensors = {
        "images": torch.tensor(np.asarray(images), dtype=torch.float32),
        "fields": torch.tensor(np.asarray(fields), dtype=torch.float32),
        "encoded": torch.tensor(np.asarray(encoded), dtype=torch.float32),
        "anchors": torch.tensor(np.asarray(anchors), dtype=torch.float32),
        "aspect": torch.tensor(np.asarray(aspects), dtype=torch.float32),
    }
    return tensors, references, identifiers, counts


def objective(outputs, tensors, config):
    geometry, anchors, aspect = outputs
    anchor_error = torch.linalg.vector_norm(
        (anchors - tensors["anchors"]) * (ANALYSIS_EDGE - 1), dim=-1
    ).mean()
    aspect_error = (aspect - tensors["aspect"]).abs().mean()

    if config.mode == "connection":
        geometry_loss = 10 * F.mse_loss(geometry, tensors["encoded"])
    else:
        geometry_loss = torch.linalg.vector_norm(
            (geometry - tensors["fields"]) * (ANALYSIS_EDGE - 1), dim=-1
        ).mean()

    terms = {
        "geometry_objective": geometry_loss,
        "gauge_mean_analysis_px": anchor_error,
        "absolute_log_aspect": aspect_error,
    }
    return geometry_loss + anchor_error + aspect_error, terms


def evaluate_predictions(outputs, tensors, references, config):
    geometry, anchors, aspect = [value.detach().cpu().numpy() for value in outputs]
    true_encoded = tensors["encoded"].detach().cpu().numpy()
    true_anchors = tensors["anchors"].detach().cpu().numpy()
    source_penalty = float(np.hypot(ANALYSIS_EDGE, ANALYSIS_EDGE))
    pooled, per_capture = {}, []

    for index, reference in enumerate(references):
        expected = sample_grid(reference, unit_lattice((177, 121))) * (
            ANALYSIS_EDGE - 1
        )
        variants = {}

        if config.mode == "connection":
            predicted = config.coefficient_scale * np.sinh(
                geometry[index].astype(float)
            )
            truth = config.coefficient_scale * np.sinh(
                true_encoded[index].astype(float)
            )
            variants = {
                "free_running_rgb": (predicted, anchors[index]),
                "diagnostic_true_connection_predicted_gauge": (truth, anchors[index]),
                "diagnostic_predicted_connection_true_gauge": (
                    predicted,
                    true_anchors[index],
                ),
            }
        else:
            variants["free_running_rgb"] = geometry[index]

        record = {}

        for name, supplied in variants.items():
            failure = None

            try:
                field = (
                    reconstruct_connection(*supplied).mapping
                    if config.mode == "connection"
                    else supplied
                )
                predicted_map = sample_grid(field, unit_lattice((177, 121))) * (
                    ANALYSIS_EDGE - 1
                )
                errors, _, supported = errors_with_support(
                    predicted_map, expected, (ANALYSIS_EDGE, ANALYSIS_EDGE)
                )
            except ValueError as error:
                errors = np.full((177, 121), source_penalty)
                supported = np.zeros((177, 121), dtype=bool)
                failure = str(error)

            pooled.setdefault(name, []).append(errors.ravel())
            record[name] = {
                "mapping_analysis640_px": distribution(errors.ravel()),
                "supported_fraction": float(supported.mean()),
                "failure": failure,
            }

        per_capture.append(record)

    return {
        "scope": "eight frozen training captures; square640 source-coordinate pixels",
        "qualifies_scanner_accuracy": False,
        "mapping_analysis640_px": {
            name: distribution(np.concatenate(values))
            for name, values in pooled.items()
        },
        "aspect_relative_error": distribution(
            np.abs(np.exp(aspect - tensors["aspect"].detach().cpu().numpy()) - 1)
        ),
        "per_capture": per_capture,
    }


def train(
    data,
    manifest,
    output,
    *,
    mode="connection",
    steps=25000,
    input_edge=384,
    device="cuda",
    seed=30217,
    resume=False,
):
    output = Path(output)
    config = ConnectionRGBConfig(mode=mode, input_edge=input_edge)

    if type(steps) is not int or not 1 <= steps <= 100000:
        raise ValueError("Control steps must be a positive bounded integer")

    if output.exists() != resume:
        raise FileExistsError("Use a new output or explicitly resume a verified trial")

    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    tensors, references, identifiers, counts = load_fixed_training(
        data, manifest, config
    )
    tensors = {name: value.to(device) for name, value in tensors.items()}
    model = ConnectionRGB(config).to(device)
    feature_hash = initial_feature_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0)
    identity = {
        "schema": "oneshotscan-mapping-connection-training-control-v1",
        "configuration": asdict(config),
        "steps": steps,
        "seed": seed,
        "device_type": torch.device(device).type,
        "fixed_data_sha256": FIXED_DATA_SHA256,
        "manifest_sha256": NATIVE_MANIFEST_SHA256,
        "sources": source_identity(),
        "initial_feature_sha256": feature_hash,
        "training_ids": identifiers,
    }
    start = 0

    if resume:
        checkpoint = torch.load(
            output / "last.pt", map_location=device, weights_only=True
        )

        if checkpoint["identity"] != identity:
            raise ValueError("The resume checkpoint belongs to a different control")

        start = checkpoint["step"]

        if not 0 < start < steps:
            raise ValueError("Only incomplete checkpoint steps can be resumed")

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
    else:
        output.mkdir()
        write_json(output / "identity.json", identity)

    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    started = time.monotonic()
    last_evaluation = None

    with (output / "training.jsonl").open("a" if resume else "x") as journal:
        for step in range(start + 1, steps + 1):
            progress = step / steps
            learning_rate = 1e-5 + 0.5 * (3e-4 - 1e-5) * (
                1 + math.cos(math.pi * progress)
            )

            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            optimizer.zero_grad(set_to_none=True)
            outputs = model(tensors["images"])
            loss, terms = objective(outputs, tensors, config)

            if not torch.isfinite(loss):
                raise ValueError("The new control developed a nonfinite training loss")

            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 10, error_if_nonfinite=True
            )
            optimizer.step()

            if step % 500 == 0 or step in (1, steps):
                model.eval()

                with torch.no_grad():
                    evaluated = model(tensors["images"])

                last_evaluation = evaluate_predictions(
                    evaluated, tensors, references, config
                )
                model.train()
                record = {
                    "step": step,
                    "loss": float(loss.detach()),
                    "terms": {
                        name: float(value.detach()) for name, value in terms.items()
                    },
                    "gradient_norm_before_clip": float(gradient),
                    "learning_rate": learning_rate,
                    "training_only_evaluation": last_evaluation,
                    "segment_wall_seconds": time.monotonic() - started,
                }
                journal.write(json.dumps(record) + "\n")
                journal.flush()
                print(
                    json.dumps(
                        {
                            "step": step,
                            "loss": record["loss"],
                            "mapping_analysis640_px": last_evaluation[
                                "mapping_analysis640_px"
                            ],
                        }
                    ),
                    flush=True,
                )
                temporary = output / "last.pt.tmp"
                torch.save(
                    {
                        "identity": identity,
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                    },
                    temporary,
                )
                temporary.replace(output / "last.pt")

    save_connection_rgb(output / "model.pt", model)
    summary = {
        "identity": identity,
        "complete": True,
        "completed_steps": steps,
        "qualifies_scanner_accuracy": False,
        "training_captures_by_source": counts,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "final_training_only_evaluation": last_evaluation,
        "model_sha256": file_hash(output / "model.pt"),
        "resources": {
            "device": (
                torch.cuda.get_device_name()
                if torch.device(device).type == "cuda"
                else "cpu"
            ),
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated()
                if torch.device(device).type == "cuda"
                else 0
            ),
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "segment_wall_seconds": time.monotonic() - started,
        },
    }
    write_json(output / "summary.json", summary)
    print(
        "SUMMARY",
        output / "summary.json",
        file_hash(output / "summary.json"),
        flush=True,
    )
    print(
        "TRAINING_ONLY",
        json.dumps(last_evaluation["mapping_analysis640_px"]),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--mode", choices=("connection", "coordinate-control"), default="connection"
    )
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--input-edge", type=int, default=384)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=30217)
    parser.add_argument("--resume", action="store_true")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
