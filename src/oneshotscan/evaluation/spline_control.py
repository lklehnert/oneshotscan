"""Training-only capacity controls for a new RGB-conditioned spline bijection."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
from time import perf_counter

import cv2
import numpy as np
import torch

from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import RGBPages, load_rgb_manifest
from oneshotscan.geometry.spline_bijection import RGBSplineBijection


def file_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def select_training_entries(payload, *, per_source=4, seed=4231):
    rng = np.random.default_rng(seed)
    selected = []
    validation_ids = {
        entry["id"] for entry in payload["samples"] if entry["split"] == "validation"
    }
    validation_geometries = {
        entry["geometry_id"]
        for entry in payload["samples"]
        if entry["split"] == "validation"
    }

    for source in ("doc3d", "uvdoc-raw"):
        candidates = sorted(
            (
                entry
                for entry in payload["samples"]
                if entry["split"] == "train" and entry["source_dataset"] == source
            ),
            key=lambda entry: entry["id"],
        )
        order = rng.permutation(len(candidates))
        ordered = [candidates[int(index)] for index in order]

        for entry in ordered:
            if (
                entry["id"] in validation_ids
                or entry["geometry_id"] in validation_geometries
            ):
                raise ValueError("Training control intersects development captures")

        geometries = set()
        identifiers = set()
        image_hashes = set()
        chosen = []

        # Doc3D uses conservative shard-wide split groups. Prefer separate
        # groups when available, then fill with distinct captures in a group.
        for require_new_group in (True, False):
            for entry in ordered:
                image_hash = (
                    entry.get("native_rgb_sha256")
                    or entry.get("source_rgb_sha256")
                    or entry.get("sha256")
                    or entry["id"]
                )

                if (
                    entry["id"] in identifiers
                    or image_hash in image_hashes
                    or (require_new_group and entry["geometry_id"] in geometries)
                ):
                    continue

                geometries.add(entry["geometry_id"])
                identifiers.add(entry["id"])
                image_hashes.add(image_hash)
                chosen.append(entry)

                if len(chosen) == per_source:
                    break

            if len(chosen) == per_source:
                break

        if len(chosen) != per_source:
            raise ValueError("Not enough distinct training captures per source")

        selected.extend(chosen)

    return selected


def physical_ratio(xyz):
    xyz = np.asarray(xyz, dtype=float)

    if xyz.ndim != 3 or xyz.shape[-1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Physical aspect targets require finite material geometry")

    across = np.linalg.norm(np.diff(xyz, axis=1), axis=-1).sum(axis=1).mean()
    down = np.linalg.norm(np.diff(xyz, axis=0), axis=-1).sum(axis=0).mean()

    if min(across, down) <= 0:
        raise ValueError("Material geometry has no positive extent")

    return float(across / down)


def prepare(manifest, subset_manifest, output, *, seed=4231):
    manifest, subset_manifest, output = map(Path, (manifest, subset_manifest, output))

    if subset_manifest.parent.resolve() != manifest.parent.resolve():
        raise ValueError("Selection manifests must keep the original safe data root")

    if subset_manifest.exists() or output.exists():
        raise ValueError("Refusing to overwrite an existing data control")

    payload = load_rgb_manifest(manifest)

    if tuple(payload.get("input_hw", ())) != (640, 640):
        raise ValueError("This capacity protocol requires the prepared 640-pixel frame")

    selected = select_training_entries(payload, seed=seed)
    subset = {
        **payload,
        "samples": selected,
        "parent_manifest_sha256": file_sha256(manifest),
    }
    write_json(subset_manifest, subset)
    pages = RGBPages(subset_manifest, "train", seed=seed)
    output.mkdir()
    images, coordinates, ratios, records = [], [], [], []

    for index, entry in enumerate(pages.entries):
        image, _, xy = pages.composition(index, isotropic_augmentation=True)
        images.append(cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA))
        coordinates.append(
            xy / np.array([pages.input_hw[1] - 1, pages.input_hw[0] - 1])
        )
        ratios.append(physical_ratio(pages.samples[index]["xyz"]))
        records.append(
            {
                "id": entry["id"],
                "source_dataset": entry["source_dataset"],
                "split": entry["split"],
                "geometry_id": entry["geometry_id"],
                "array_sha256": entry["sha256"],
            }
        )

    arrays = output / "fixed-training.npz"
    np.savez_compressed(
        arrays,
        rgb=np.stack(images).astype(np.float32),
        xy=np.stack(coordinates).astype(np.float32),
        ratio=np.asarray(ratios, dtype=np.float32),
    )
    write_json(
        output / "receipt.json",
        {
            "role": "eight fixed training compositions; no development qualification",
            "geometry_group_policy": (
                "original conservative split groups retained; distinct captures do not "
                "establish independent physical shape identities"
            ),
            "records": records,
            "seed": seed,
            "manifest": str(manifest.resolve()),
            "manifest_sha256": file_sha256(manifest),
            "selection_manifest_sha256": file_sha256(subset_manifest),
            "arrays_sha256": file_sha256(arrays),
            "prepared_hw": list(pages.input_hw),
            "input_hw": [256, 256],
            "ordinary_rgb_inputs_only": True,
            "annotations": "supervised targets and post-inference scoring only",
        },
    )
    print("DATA", arrays, file_sha256(arrays), flush=True)


def supervision(grid, queries):
    batch, rows, columns, _ = grid.shape
    scaled = queries * queries.new_tensor([columns - 1, rows - 1])
    cell = torch.minimum(
        scaled.floor().long(), scaled.new_tensor([columns - 2, rows - 2]).long()
    ).clamp_min(0)
    fraction = scaled - cell
    x, y = cell.unbind(dim=-1)
    a, b = fraction.unbind(dim=-1)
    flat = grid.reshape(batch, rows * columns, 2)

    def gather(dx, dy):
        index = (y + dy) * columns + x + dx
        return flat.gather(1, index[..., None].expand(-1, -1, 2))

    p00, p10 = gather(0, 0), gather(1, 0)
    p01, p11 = gather(0, 1), gather(1, 1)
    value = (
        ((1 - a) * (1 - b))[..., None] * p00
        + (a * (1 - b))[..., None] * p10
        + ((1 - a) * b)[..., None] * p01
        + (a * b)[..., None] * p11
    )
    du = ((1 - b)[..., None] * (p10 - p00) + b[..., None] * (p11 - p01)) * (columns - 1)
    dv = ((1 - a)[..., None] * (p01 - p00) + a[..., None] * (p11 - p10)) * (rows - 1)
    determinant = du[..., 0] * dv[..., 1] - du[..., 1] * dv[..., 0]
    return value, determinant


def lattice(device, rows, columns):
    v, u = torch.meshgrid(
        torch.linspace(0, 1, rows, device=device),
        torch.linspace(0, 1, columns, device=device),
        indexing="ij",
    )
    return torch.stack((u, v), dim=-1).reshape(1, -1, 2)


def draw_queries(batch, count, generator, device):
    interior = torch.rand(batch, count, 2, generator=generator, device=device)
    edge = torch.rand(batch, 32, generator=generator, device=device)
    zero, one = torch.zeros_like(edge), torch.ones_like(edge)
    boundary = torch.cat(
        (
            torch.stack((edge, zero), dim=-1),
            torch.stack((one, edge), dim=-1),
            torch.stack((edge, one), dim=-1),
            torch.stack((zero, edge), dim=-1),
        ),
        dim=1,
    )
    corners = interior.new_tensor([[0, 0], [1, 0], [1, 1], [0, 1]])
    return torch.cat((interior, boundary, corners[None].expand(batch, -1, -1)), dim=1)


def distribution(values):
    values = np.asarray(values, dtype=float).ravel()
    return {
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "maximum": float(np.max(values)),
    }


@torch.no_grad()
def assess(model, rgb, xy, ratios, *, output=None, step=None):
    model.eval()
    queries = lattice(rgb.device, 89, 61)
    predictions, shuffled_predictions, errors, shuffled_errors = [], [], [], []
    roundtrip, log_determinants = [], []
    predicted_ratios = []
    source_scale = xy.new_tensor([639, 639])

    for index in range(len(rgb)):
        encoded = model.encode(rgb[index : index + 1])
        shuffled = model.encode(
            rgb[(index + 1) % len(rgb) : (index + 1) % len(rgb) + 1]
        )
        mapped_parts, wrong_parts, log_parts = [], [], []

        for query in queries.split(1024, dim=1):
            mapped, logdet = model.transform(query, encoded)
            wrong, _ = model.transform(query, shuffled)
            recovered, _ = model.transform(mapped, encoded, inverse=True)
            roundtrip.extend(
                torch.linalg.vector_norm(recovered - query, dim=-1)
                .cpu()
                .ravel()
                .tolist()
            )
            mapped_parts.append(mapped)
            wrong_parts.append(wrong)
            log_parts.append(logdet)

        mapped = torch.cat(mapped_parts, dim=1)
        wrong = torch.cat(wrong_parts, dim=1)
        target, _ = supervision(xy[index : index + 1], queries)
        errors.extend(
            torch.linalg.vector_norm((mapped - target) * source_scale, dim=-1)
            .cpu()
            .ravel()
            .tolist()
        )
        shuffled_errors.extend(
            torch.linalg.vector_norm((wrong - target) * source_scale, dim=-1)
            .cpu()
            .ravel()
            .tolist()
        )
        predictions.append(mapped[0].cpu().numpy())
        shuffled_predictions.append(wrong[0].cpu().numpy())
        log_determinants.extend(torch.cat(log_parts, dim=1).cpu().ravel().tolist())
        predicted_ratios.append(float(encoded["ratio"][0]))

    model.train()
    result = {
        "step": step,
        "scope": "fixed training captures; prepared 640-pixel frame, not native development",
        "decoded_map_error_prepared640_px": distribution(errors),
        "rgb_shuffled_map_error_prepared640_px": distribution(shuffled_errors),
        "inverse_roundtrip_material_units": distribution(roundtrip),
        "analytic_log_determinant": distribution(log_determinants),
        "relative_aspect_error": distribution(
            np.abs(np.asarray(predicted_ratios) / ratios.cpu().numpy() - 1)
        ),
        "predicted_ratio": predicted_ratios,
    }

    if output is not None:
        np.savez_compressed(
            Path(output) / "predictions.npz",
            material_uv=queries[0].cpu().numpy(),
            predicted_source_xy=np.stack(predictions),
            rgb_shuffled_predicted_source_xy=np.stack(shuffled_predictions),
            target_source_xy=xy.cpu().numpy(),
        )

    return result


def train(data, output, *, steps=2500, device="cuda", seed=4231, resume=None):
    data, output = Path(data), Path(output)
    receipt = json.loads((data / "receipt.json").read_text())
    arrays_path = data / "fixed-training.npz"

    if receipt["arrays_sha256"] != file_sha256(arrays_path):
        raise ValueError("The fixed training arrays changed")

    if any(record["split"] != "train" for record in receipt["records"]):
        raise ValueError("A development capture entered the capacity control")

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    model = RGBSplineBijection().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    source = Path(__file__).resolve()
    model_source = source.parents[1] / "geometry/spline_bijection.py"
    configuration = {
        "schema": "oneshotscan-spline-fixed-training-control-v1",
        "steps": steps,
        "seed": seed,
        "device": device,
        "batch_size": 4,
        "interior_queries": 512,
        "edge_queries": 128,
        "model": model.configuration,
        "data_sha256": file_sha256(arrays_path),
        "data_receipt_sha256": file_sha256(data / "receipt.json"),
        "source_sha256": file_sha256(source),
        "model_source_sha256": file_sha256(model_source),
        "objective": {
            "source_pseudo_huber_px": 1.0,
            "inverse_material640_pseudo_huber": 0.25,
            "log_local_area": 0.1,
            "log_aspect": 10.0,
        },
        "pretrained_or_frozen_geometry_branches": 0,
    }
    identity = hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode()
    ).hexdigest()
    start_step = 0
    previous_seconds = 0.0
    history = []

    if resume is None:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Refusing to overwrite an existing capacity trial")

        output.mkdir(exist_ok=True)
        write_json(
            output / "configuration.json", {**configuration, "identity": identity}
        )
    else:
        saved = torch.load(resume, map_location=device, weights_only=True)

        if saved["identity"] != identity or saved["step"] >= steps:
            raise ValueError("Resume requires an incomplete matching trial")

        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["generator_state"].cpu())
        start_step = saved["step"]
        previous_seconds = saved["training_seconds"]
        history = json.loads((output / "history.json").read_text())

    with np.load(arrays_path, allow_pickle=False) as arrays:
        rgb = torch.from_numpy(arrays["rgb"]).permute(0, 3, 1, 2).to(device)
        xy = torch.from_numpy(arrays["xy"]).to(device)
        ratios = torch.from_numpy(arrays["ratio"]).to(device)

    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    started = perf_counter()
    source_scale = xy.new_tensor([639, 639])

    def robust_norm(delta):
        return (delta.square().sum(dim=-1) + 1.0).sqrt() - 1.0

    for step in range(start_step + 1, steps + 1):
        learning_rate = float(
            3e-4 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        )

        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        indices = torch.randperm(len(rgb), generator=generator, device=device)[:4]
        query = draw_queries(len(indices), 512, generator, device)
        target, target_det = supervision(xy[indices], query)
        encoded = model.encode(rgb[indices])
        predicted, logdet = model.transform(query, encoded)
        inverted, _ = model.transform(target, encoded, inverse=True)
        forward_loss = robust_norm((predicted - target) * source_scale).mean()
        inverse_loss = robust_norm((inverted - query) * 640).mean()
        positive = target_det > 1e-6
        area_residual = (logdet - target_det.clamp_min(1e-6).log()).abs()
        area_loss = (area_residual * positive).sum() / positive.sum().clamp_min(1)
        aspect_loss = (encoded["ratio"].log() - ratios[indices].log()).abs().mean()
        loss = forward_loss + 0.25 * inverse_loss + 0.1 * area_loss + 10 * aspect_loss

        if not torch.isfinite(loss):
            raise ValueError("The spline objective became nonfinite")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()

        if step % 250 == 0 or step == steps:
            record = {
                "step": step,
                "loss": float(loss.detach()),
                "source_loss_prepared640_px": float(forward_loss.detach()),
                "inverse_loss_material640": float(inverse_loss.detach()),
                "log_area_loss": float(area_loss.detach()),
                "log_aspect_loss": float(aspect_loss.detach()),
                "nonpositive_target_jacobian_fraction": float(
                    (~positive).float().mean()
                ),
                "learning_rate": learning_rate,
            }
            history.append(record)
            write_json(output / "history.json", history)
            checkpoint = {
                "identity": identity,
                "configuration": configuration,
                "step": step,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "generator_state": generator.get_state(),
                "training_seconds": float(previous_seconds + perf_counter() - started),
            }
            temporary = output / "last.pt.tmp"
            torch.save(checkpoint, temporary)
            os.replace(temporary, output / "last.pt")
            print(json.dumps(record), flush=True)

    final = assess(model, rgb, xy, ratios, output=output, step=steps)
    summary = {
        "identity": identity,
        "configuration": configuration,
        "data": receipt,
        "final_training_only": final,
        "checkpoint_sha256": file_sha256(output / "last.pt"),
        "resources": {
            "device": (
                torch.cuda.get_device_name()
                if str(device).startswith("cuda")
                else "cpu"
            ),
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated()
                if str(device).startswith("cuda")
                else 0
            ),
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "training_seconds": float(previous_seconds + perf_counter() - started),
        },
    }
    write_json(output / "summary.json", summary)
    print("SUMMARY", output / "summary.json", flush=True)
    print("TRAINING_ONLY", json.dumps(final), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparing = commands.add_parser("prepare")
    preparing.add_argument("--manifest", type=Path, required=True)
    preparing.add_argument("--subset-manifest", type=Path, required=True)
    preparing.add_argument("--output", type=Path, required=True)
    preparing.add_argument("--seed", type=int, default=4231)
    training = commands.add_parser("train")
    training.add_argument("--data", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--steps", type=int, default=2500)
    training.add_argument("--device", default="cuda")
    training.add_argument("--seed", type=int, default=4231)
    training.add_argument("--resume", type=Path)
    arguments = vars(parser.parse_args())
    command = arguments.pop("command")

    if command == "prepare":
        prepare(**arguments)
    else:
        train(**arguments)


if __name__ == "__main__":
    main()
