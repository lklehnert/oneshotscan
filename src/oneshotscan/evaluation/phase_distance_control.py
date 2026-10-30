"""Training-only controls for periodic fields and nonlocal material distances."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import torch

from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    material_dimensions,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.distance_embedding import (
    align_rigid,
    reconstruct_distances,
)
from oneshotscan.geometry.periodic_coordinates import decode_periodic
from oneshotscan.geometry.phase_distance_models import (
    PairwiseDistanceModel,
    PeriodicCoordinateModel,
    pairwise_distance_loss,
    periodic_field_loss,
)


MANIFEST_HASH = "358b232406a60e994ae7599886152eb9a54a2e46d822d716e25223d3bdace294"
DATASETS = ("doc3d", "uvdoc-raw")


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def source_hashes():
    package = Path(__file__).resolve().parents[1]
    return {
        str(path.relative_to(package)): sha256(path)
        for path in sorted(package.rglob("*.py"))
    }


def select_training_controls(entries, seed):
    if any(entry["split"] != "train" for entry in entries):
        raise ValueError("The control accepts training captures only")

    if any(entry["source_dataset"] not in DATASETS for entry in entries):
        raise ValueError("The control accepts Doc3D and raw UVDoc only")

    if len({entry["id"] for entry in entries}) != len(entries):
        raise ValueError("Training capture IDs must be unique")

    generator = np.random.default_rng(seed)
    selected = []

    for dataset in DATASETS:
        candidates = [
            index
            for index, entry in enumerate(entries)
            if entry["source_dataset"] == dataset
        ]

        if len(candidates) < 4:
            raise ValueError(
                "The control needs four training captures from each dataset"
            )

        selected.extend(sorted(generator.choice(candidates, 4, replace=False).tolist()))

    return selected


def rotate_material_coordinates(material_uv, turns):
    material_uv = np.asarray(material_uv)

    if type(turns) is not int or not 0 <= turns <= 3 or material_uv.shape[-1] != 2:
        raise ValueError("Material rotation requires coordinate pairs and 0..3 turns")

    u, v = material_uv[..., 0], material_uv[..., 1]

    if turns == 0:
        result = (u, v)
    elif turns == 1:
        result = (v, 1 - u)
    elif turns == 2:
        result = (1 - u, 1 - v)
    else:
        result = (1 - v, u)

    return np.stack(result, axis=-1)


def canonical_frame(xy, xyz, material_uv):
    corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    turns = int(np.argmin(corners.sum(axis=-1)))
    reference = np.rot90(xy, turns)
    width, height = material_dimensions(np.rot90(xyz, turns))
    return (
        reference,
        float(width / height),
        rotate_material_coordinates(material_uv, turns),
    )


def prepare(manifest, output, *, seed=3181, model_side=256):
    manifest, output = Path(manifest), Path(output)

    if output.exists():
        raise FileExistsError("Prepare the new control in a fresh directory")

    if sha256(manifest) != MANIFEST_HASH:
        raise ValueError("The expanded training manifest changed")

    if type(model_side) is not int or not 128 <= model_side <= 640:
        raise ValueError("The model RGB side must be an integer in 128..640")

    pages = RGBPages(manifest, "train", seed=seed)

    if len(pages) != 2111:
        raise ValueError("The expanded corpus must contain all 2,111 training captures")

    selected = select_training_controls(pages.entries, seed)
    images, uv_fields, supports, ratios = [], [], [], []
    phase_queries, distance_queries = [], []
    arrays = {}
    phase_material = unit_lattice((33, 25)).reshape(-1, 2)
    distance_material = unit_lattice((9, 9)).reshape(-1, 2)

    for case, index in enumerate(selected):
        image, mask, xy, geometry = pages.composition(
            index, return_geometry=True, isotropic_augmentation=True
        )
        reference, ratio, material_uv = canonical_frame(
            xy, pages.samples[index]["xyz"], geometry["material_uv"]
        )
        support = geometry["support"] & (mask >= 1 - 1e-6)
        support &= np.isfinite(material_uv).all(axis=-1)
        support &= (material_uv >= -1e-5).all(axis=-1)
        support &= (material_uv <= 1 + 1e-5).all(axis=-1)

        if support.mean() < 0.05:
            raise ValueError(
                "A selected training page has insufficient valid phase labels"
            )

        material_uv = np.where(support[..., None], np.clip(material_uv, 0, 1), 0)
        model_rgb = cv2.resize(
            image, (model_side, model_side), interpolation=cv2.INTER_AREA
        )
        images.append(model_rgb.transpose(2, 0, 1))
        uv_fields.append(material_uv.astype(np.float32))
        supports.append(support)
        ratios.append(ratio)
        source_scale = np.asarray(pages.input_hw[::-1], dtype=float)
        phase_queries.append(
            (sample_grid(reference, phase_material) + 0.5) / source_scale
        )
        distance_queries.append(
            (sample_grid(reference, distance_material) + 0.5) / source_scale
        )
        arrays[f"reference_xy_{case}"] = reference

    arrays.update(
        rgb_chw=np.ascontiguousarray(np.stack(images), dtype=np.float32),
        material_uv=np.stack(uv_fields),
        foreground=np.stack(supports),
        ratio=np.asarray(ratios, dtype=np.float32),
        phase_queries=np.asarray(phase_queries, dtype=np.float32),
        distance_queries=np.asarray(distance_queries, dtype=np.float32),
        phase_material_uv=phase_material.astype(np.float32),
        distance_material_uv=distance_material.astype(np.float32),
    )
    output.mkdir()
    np.savez_compressed(output / "arrays.npz", **arrays)
    metadata = {
        "schema": "oneshotscan-phase-distance-fixed-training-v1",
        "role": "eight fixed TRAINING captures; no native-development qualification",
        "manifest_sha256": MANIFEST_HASH,
        "arrays_sha256": sha256(output / "arrays.npz"),
        "seed": seed,
        "model_rgb_hw": [model_side, model_side],
        "prepared_source_hw": list(pages.input_hw),
        "selected_entries": [pages.entries[index] for index in selected],
        "query_coordinates": "pixel-edge fractions: source_xy = query * source_wh - 0.5",
        "phase_labels": "original prepared-frame material UV, not downsampled labels",
        "diagnostic_query_role": "annotation-selected training queries; excluded from scanner qualification",
        "preparation_source_sha256": source_hashes(),
        "preparation_peak_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
    }
    write_json(output / "metadata.json", metadata)
    print("CONTROL_DATA", output, flush=True)
    print("ARRAYS_SHA256", metadata["arrays_sha256"], flush=True)
    print(
        "SELECTED_TRAIN_IDS",
        [entry["id"] for entry in metadata["selected_entries"]],
        flush=True,
    )
    return metadata


def read_control(manifest, data):
    data = Path(data)
    metadata = json.loads((data / "metadata.json").read_text())

    if metadata["schema"] != "oneshotscan-phase-distance-fixed-training-v1":
        raise ValueError("The control-data schema changed")

    if (
        metadata["manifest_sha256"] != MANIFEST_HASH
        or sha256(manifest) != MANIFEST_HASH
    ):
        raise ValueError("The expanded training manifest changed")

    if sha256(data / "arrays.npz") != metadata["arrays_sha256"]:
        raise ValueError("The fixed training arrays changed")

    entries = metadata["selected_entries"]

    if (
        len(entries) != 8
        or len(select_training_controls(entries, metadata["seed"])) != 8
    ):
        raise ValueError("The fixed control requires eight unique training captures")

    with np.load(data / "arrays.npz", allow_pickle=False) as stored:
        arrays = {name: stored[name].copy() for name in stored.files}

    if arrays["rgb_chw"].shape[0] != 8 or arrays["material_uv"].shape[-1] != 2:
        raise ValueError("The control array shapes changed")

    return metadata, arrays


def state_hash(model):
    digest = hashlib.sha256()

    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())

    return digest.hexdigest()


def source_linearized_errors(reference, material_uv, delta_uv):
    across = np.gradient(reference, axis=1) * (reference.shape[1] - 1)
    down = np.gradient(reference, axis=0) * (reference.shape[0] - 1)
    delta = sample_grid(across, material_uv) * delta_uv[:, :1]
    delta += sample_grid(down, material_uv) * delta_uv[:, 1:]
    return np.linalg.norm(delta, axis=-1)


@torch.inference_mode()
def score_control(model, kind, arrays, prepared_hw, *, shuffled=False):
    device = next(model.parameters()).device
    image = torch.from_numpy(arrays["rgb_chw"]).to(device)

    if shuffled:
        image = image.roll(1, dims=0)

    key = "phase" if kind == "periodic" else "distance"
    queries = torch.from_numpy(arrays[f"{key}_queries"]).to(device)
    prediction = model(image, queries)
    material = arrays[f"{key}_material_uv"]
    records, errors, decoded_records = [], [], []

    for case in range(8):
        reference = arrays[f"reference_xy_{case}"]

        if kind == "periodic":
            decoded = decode_periodic(prediction["codes"][case].cpu().numpy())
            foreground = prediction["foreground_logit"][case].sigmoid().cpu().numpy()
            valid = decoded.valid & (foreground >= 0.5)
            delta = decoded.material_uv - material
            error = source_linearized_errors(reference, material, delta)
            error[~valid] = float(np.hypot(*prepared_hw))
            record = {
                "valid_fraction": float(valid.mean()),
                "circular_residual": distribution(decoded.circular_residual.ravel()),
                "absolute_material_coordinate_error": distribution(
                    np.linalg.norm(delta, axis=-1)
                ),
                "relative_aspect_error": abs(
                    float(prediction["log_ratio"][case].exp()) / arrays["ratio"][case]
                    - 1
                ),
            }
            decoded_records.append(decoded.material_uv)
        else:
            distances = (
                prediction["squared_distances"][case].cpu().numpy().astype(float)
            )
            sigma = prediction["sigma"][case].cpu().numpy().astype(float)
            distances = (distances + distances.T) / 2
            weights = 1 / (sigma**2 + 1e-4)
            np.fill_diagonal(weights, 0)
            embedding = reconstruct_distances(
                distances, weights=weights, refinement_steps=20
            )
            ratio = float(arrays["ratio"][case])
            dimensions = np.array([min(1, ratio), min(1, 1 / ratio)])
            expected = material * dimensions
            aligned = align_rigid(embedding.points, expected)
            inferred_uv = aligned / dimensions
            delta = inferred_uv - material
            error = source_linearized_errors(reference, material, delta)
            record = {
                "rigid_alignment_uses_training_annotations": True,
                "scale_fitted_during_alignment": False,
                "negative_spectral_fraction": embedding.negative_spectral_fraction,
                "discarded_positive_fraction": embedding.discarded_positive_fraction,
                "initial_stress": embedding.initial_stress,
                "final_stress": embedding.final_stress,
                "absolute_material_coordinate_error": distribution(
                    np.linalg.norm(delta, axis=-1)
                ),
            }
            decoded_records.append(inferred_uv)

        record["first_order_prepared_source_error_px"] = distribution(error)
        records.append(record)
        errors.append(error)

    return {
        "role": "training-only geometry diagnostic with annotation-selected queries",
        "metric_frame": "first-order annotation-Jacobian conversion to prepared source pixels",
        "does_not_test": [
            "native development generalization",
            "RGB-only query selection",
            "full-page inverse-map coverage",
        ],
        "first_order_prepared_source_error_px": distribution(np.concatenate(errors)),
        "per_capture": records,
    }, np.stack(decoded_records)


def train(
    manifest, data, output, *, kind, steps=2500, device="cuda", seed=3181, resume=False
):
    output = Path(output)

    if kind not in {"periodic", "distance"} or type(steps) is not int or steps < 1:
        raise ValueError("A supported formulation and positive step count are required")

    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        raise ValueError("This training control requires an approved CUDA device")

    if type(resume) is not bool or (output.exists() and not resume):
        raise FileExistsError("Inspect an existing trial before explicitly resuming")

    metadata, arrays = read_control(manifest, data)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    model = PeriodicCoordinateModel() if kind == "periodic" else PairwiseDistanceModel()
    initial_state = state_hash(model)
    configuration = {
        "schema": "oneshotscan-phase-distance-training-v1",
        "kind": kind,
        "role": metadata["role"],
        "manifest_sha256": MANIFEST_HASH,
        "arrays_sha256": metadata["arrays_sha256"],
        "selected_entries": metadata["selected_entries"],
        "seed": seed,
        "steps": steps,
        "batch_size": 4,
        "phase_queries_per_step": 2048,
        "model_configuration": model.configuration,
        "initial_state_sha256": initial_state,
        "source_sha256": source_hashes(),
        "torch_version": str(torch.__version__),
        "training_precision": "float32",
        "uses_previous_mapper": False,
        "uses_pretrained_weights": False,
        "diagnostic_gauge": "distance-only rigid alignment uses training annotations; no scale fitting",
    }
    identity = hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode()
    ).hexdigest()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    generator = np.random.default_rng(seed)
    history, first_step = [], 1

    if resume:
        checkpoint = torch.load(
            output / "last.pt", map_location="cpu", weights_only=True
        )

        if (
            checkpoint["identity"] != identity
            or checkpoint["configuration"] != configuration
        ):
            raise ValueError("The checkpoint source, data or training identity changed")

        if checkpoint["step"] >= steps:
            raise ValueError("Training is complete; inspect the existing summary")

        model.load_state_dict(checkpoint["weights"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.bit_generator.state = checkpoint["numpy_rng"]
        torch.set_rng_state(checkpoint["torch_rng"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        history = checkpoint["history"]
        first_step = checkpoint["step"] + 1
    else:
        output.mkdir()
        write_json(output / "configuration.json", configuration)

    images = torch.from_numpy(arrays["rgb_chw"]).to(device)
    ratios = torch.from_numpy(arrays["ratio"]).to(device)
    uv_fields = torch.from_numpy(arrays["material_uv"]).to(device)
    foreground = torch.from_numpy(arrays["foreground"]).to(device)
    distance_queries = torch.from_numpy(arrays["distance_queries"]).to(device)
    distance_material = torch.from_numpy(arrays["distance_material_uv"]).to(device)
    source_height, source_width = metadata["prepared_source_hw"]
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()

    for step in range(first_step, steps + 1):
        model.train()
        batch = generator.integers(0, 8, size=4)
        batch_tensor = torch.as_tensor(batch, device=device)
        optimizer.zero_grad(set_to_none=True)

        if kind == "periodic":
            indices = torch.randint(
                source_height * source_width, (4, 2048), device=device
            )
            rows = indices // source_width
            columns = indices % source_width
            queries = torch.stack(
                ((columns + 0.5) / source_width, (rows + 0.5) / source_height), dim=-1
            )
            targets = uv_fields[batch_tensor[:, None], rows, columns]
            visible = foreground[batch_tensor[:, None], rows, columns]
            prediction = model(images[batch], queries)
            loss, terms = periodic_field_loss(
                prediction, targets, visible, ratios[batch]
            )
        else:
            order = torch.stack(
                [
                    torch.randperm(distance_material.shape[0], device=device)
                    for _ in range(4)
                ]
            )
            queries = distance_queries[batch_tensor[:, None], order]
            targets = distance_material[order]
            prediction = model(images[batch], queries)
            loss, terms = pairwise_distance_loss(prediction, targets, ratios[batch])

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        rate = 2e-5 + (5e-4 - 2e-5) * 0.5 * (1 + np.cos(np.pi * step / steps))

        for group in optimizer.param_groups:
            group["lr"] = rate

        if step % 250 == 0 or step == steps:
            record = {
                "step": step,
                "loss": float(loss.detach()),
                "terms": {name: float(value) for name, value in terms.items()},
            }
            history.append(record)
            checkpoint = {
                "schema": configuration["schema"],
                "kind": kind,
                "step": step,
                "identity": identity,
                "configuration": configuration,
                "model_configuration": model.configuration,
                "weights": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "numpy_rng": generator.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "history": history,
            }
            temporary = output / "last.pt.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(output / "last.pt")
            write_json(output / "history.json", history)
            print(json.dumps({"step": step, "loss": record["loss"]}), flush=True)

    model.eval()
    measured, decoded = score_control(
        model, kind, arrays, metadata["prepared_source_hw"]
    )
    shuffled, _ = score_control(
        model, kind, arrays, metadata["prepared_source_hw"], shuffled=True
    )
    np.savez_compressed(output / "decoded-training-queries.npz", material_uv=decoded)
    summary = {
        "role": metadata["role"],
        "qualifies_rgb_only_native_scanner": False,
        "kind": kind,
        "captures": 8,
        "identity": identity,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint_sha256": sha256(output / "last.pt"),
        "initial_state_sha256": initial_state,
        "measured": measured,
        "shuffled_rgb": shuffled,
        "resources": {
            "device": torch.cuda.get_device_name(device),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "current_segment_wall_seconds": time.monotonic() - started,
        },
    }
    write_json(output / "summary.json", summary)
    print("SUMMARY", output / "summary.json", flush=True)
    print(
        "TRAINING_DIAGNOSTIC_ONLY",
        json.dumps(measured["first_order_prepared_source_error_px"]),
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--manifest", type=Path, required=True)
    prepare_parser.add_argument("--output", type=Path, required=True)
    prepare_parser.add_argument("--seed", type=int, default=3181)
    prepare_parser.add_argument("--model-side", type=int, default=256)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--manifest", type=Path, required=True)
    train_parser.add_argument("--data", type=Path, required=True)
    train_parser.add_argument("--output", type=Path, required=True)
    train_parser.add_argument("--kind", choices=("periodic", "distance"), required=True)
    train_parser.add_argument("--steps", type=int, default=2500)
    train_parser.add_argument("--device", default="cuda")
    train_parser.add_argument("--seed", type=int, default=3181)
    train_parser.add_argument("--resume", action="store_true")
    arguments = vars(parser.parse_args())
    operation = arguments.pop("operation")

    if operation == "prepare":
        prepare(**arguments)
    else:
        train(**arguments)


if __name__ == "__main__":
    main()
