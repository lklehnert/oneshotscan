"""Fit training-only deformation dictionaries and an RGB categorical decoder."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import (
    RGBPages,
    file_hash,
    load_rgb_manifest,
    safe_path,
)
from oneshotscan.geometry.deformation_tokens import (
    DeformationCodec,
    RGBDeformationTokens,
    TokenConfig,
)


SCHEMA = "oneshotscan-deformation-tokens-v1"


def source_hashes():
    package = Path(__file__).resolve().parents[1]
    return {
        str(path.relative_to(package)): file_hash(path)
        for path in sorted(package.rglob("*.py"))
    }


def atomic_save(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def configure(seed, device):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if str(device).startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("The requested CUDA runtime is unavailable")

        torch.cuda.reset_peak_memory_stats()


def resources(start, device):
    cuda = str(device).startswith("cuda")
    return {
        "device": torch.cuda.get_device_name() if cuda else "cpu",
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else 0,
        "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
        "segment_wall_seconds": time.perf_counter() - start,
    }


def canonical_target(xy, xyz, photo_hw, grid_hw=(89, 61)):
    """Training target uses the same material origin as the native scorer."""
    corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(-1)))
    reference = np.rot90(xy, origin).copy()
    shape = np.rot90(xyz, origin).copy()
    width, height = material_dimensions(shape)
    # OpenCV remap rounds interpolation fractions; explicit tensor interpolation
    # retains the exact align-corners convention used by the geometry lattice.
    field = torch.from_numpy(reference.astype(np.float32)).permute(2, 0, 1)
    field = F.interpolate(
        field[None], size=grid_hw, mode="bilinear", align_corners=True
    )[0]
    scale = torch.tensor(photo_hw[::-1], dtype=field.dtype)[:, None, None]
    normalized = 2 * (field + 0.5) / scale - 1
    return normalized, float(np.log(width / height))


def dictionary_provenance(entries, sample_count, per_capture):
    """Record contributors after the sequential patch pool is truncated."""
    if (
        not entries
        or type(sample_count) is not int
        or type(per_capture) is not int
        or sample_count < 1
        or per_capture < 1
        or sample_count > len(entries) * per_capture
    ):
        raise ValueError("Invalid dictionary sampling provenance")

    count = (sample_count + per_capture - 1) // per_capture
    contributors = entries[:count]
    return {
        "candidate_training_ids": [entry["id"] for entry in entries],
        "training_ids": [entry["id"] for entry in contributors],
        "training_geometries": [entry["geometry_id"] for entry in contributors],
        "training_sources": dict(
            Counter(entry["source_dataset"] for entry in contributors)
        ),
        "sampled_patches_per_candidate": per_capture,
        "sampling_order": "manifest training order, then truncate the patch pool",
    }


def fit_centers(vectors, vocabulary, iterations, generator):
    selection = torch.randperm(len(vectors), generator=generator)[:vocabulary]
    centers = vectors[selection.to(vectors.device)].clone()

    for _ in range(iterations):
        chosen = DeformationCodec.nearest(vectors, centers)
        # Assignment matrix multiplication avoids nondeterministic scatter_add.
        assignment = F.one_hot(chosen, vocabulary).to(vectors.dtype)
        count = assignment.sum(0)
        total = assignment.T @ vectors
        replacement = vectors[
            torch.randperm(len(vectors), generator=generator)[:vocabulary].to(
                vectors.device
            )
        ]
        centers = torch.where(
            (count > 0)[:, None], total / count.clamp_min(1)[:, None], replacement
        )

    return centers


def fit_codec(
    manifest, output, *, device, seed, samples, iterations, stages, vocabulary
):
    configure(seed, device)
    start = time.perf_counter()
    manifest, output = Path(manifest), Path(output)

    if output.exists():
        raise FileExistsError("A codec fit requires a fresh output directory")

    payload = load_rgb_manifest(manifest)
    entries = [entry for entry in payload["samples"] if entry["split"] == "train"]
    validation = {
        entry["geometry_id"]
        for entry in payload["samples"]
        if entry["split"] == "validation"
    }

    if any(entry["geometry_id"] in validation for entry in entries):
        raise ValueError("Dictionary training geometries overlap development")

    config = TokenConfig(stages=stages, vocabulary=vocabulary)
    codec = DeformationCodec(config)
    rng = np.random.default_rng(seed)
    patches = []
    photo_hw = tuple(payload["input_hw"])
    per_capture = max(1, int(np.ceil(samples / len(entries))))

    for entry in entries:
        path = safe_path(manifest.parent, entry["path"])

        if file_hash(path) != entry["sha256"]:
            raise ValueError("Geometry asset hash differs from the manifest")

        with np.load(path, allow_pickle=False) as arrays:
            xy, xyz = arrays["xy"].copy(), arrays["xyz"].copy()

        # Random photo orientation and scale are label transformations only.
        turns = int(rng.integers(4))

        for _ in range(turns):
            xy = np.stack((xy[..., 1], photo_hw[1] - 1 - xy[..., 0]), -1)

        xy = (xy + 0.5 - np.array(photo_hw[::-1]) / 2) * rng.uniform(0.65, 1.02, 2)
        xy += np.array(photo_hw[::-1]) / 2 - 0.5
        target, _ = canonical_target(xy, xyz, photo_hw, config.grid_hw)
        _, residual = codec.split_affine(target[None])
        candidates = codec.patches(residual)[0]
        selected = rng.integers(len(candidates), size=per_capture)
        selected = candidates[selected].clone()
        # A small pose-error component gives the first dictionary tolerance to
        # an RGB pose estimate that has not yet converged.
        noise = rng.normal(0, 0.004, size=(per_capture, 2, 1, 1))
        selected += (
            torch.tensor(noise, dtype=selected.dtype)
            .expand(-1, -1, 9, 9)
            .reshape(per_capture, -1)
        )
        patches.append(selected)

    vectors = torch.cat(patches)[:samples].to(device)
    remaining = vectors.clone()
    generator = torch.Generator().manual_seed(seed)
    books, history = [], []

    for stage in range(stages):
        centers = fit_centers(remaining, vocabulary, iterations, generator)
        chosen = DeformationCodec.nearest(remaining, centers)
        remaining = remaining - centers[chosen]
        books.append(centers.cpu())
        record = {
            "stage": stage + 1,
            "training_patch_rms_normalized": float(remaining.square().mean().sqrt()),
            "used_entries": int(chosen.unique().numel()),
        }
        history.append(record)
        print(json.dumps(record), flush=True)

    output.mkdir(parents=True)
    identity = {
        "schema": SCHEMA,
        "manifest_sha256": file_hash(manifest),
        "source_sha256": source_hashes(),
        **dictionary_provenance(entries, len(vectors), per_capture),
        "validation_geometry_overlap": False,
        "seed": seed,
        "samples": len(vectors),
        "iterations": iterations,
        "config": config.payload(),
    }
    atomic_save(
        output / "codec.pt", {"identity": identity, "books": torch.stack(books)}
    )
    summary = {
        "identity": identity,
        "history": history,
        "codec_sha256": file_hash(output / "codec.pt"),
        "resources": resources(start, device),
    }
    write_json(output / "summary.json", summary)
    return summary


def codec_floor(codec_path, manifest, native_rgb_root, output, *, device):
    from oneshotscan.data.native_rgb_data import native_validation_composition
    from oneshotscan.evaluation.photo_geometry import (
        METRIC_HW,
        distribution,
        sample_grid,
        unit_lattice,
    )

    configure(31, device)
    output = Path(output)

    if output.exists():
        raise FileExistsError("A diagnostic requires fresh output")

    payload = torch.load(codec_path, map_location="cpu", weights_only=True)
    config = TokenConfig(**payload["identity"]["config"])
    codec = DeformationCodec(config, payload["books"]).to(device)
    pages = RGBPages(manifest, "validation")

    if len(pages) != 126:
        raise ValueError("The complete diagnostic requires 126 captures")

    output.mkdir(parents=True)
    records, pooled = [], []
    material = unit_lattice(METRIC_HW)

    for index, entry in enumerate(pages.entries):
        photo, _, xy, _ = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        xyz = pages.samples[index]["xyz"]
        target, _ = canonical_target(xy, xyz, photo.shape[:2], config.grid_hw)

        with torch.no_grad():
            target = target[None].to(device)
            affine, residual = codec.split_affine(target)
            _, reconstructed = codec.encode(residual)
            reconstructed = codec.affine_grid(affine) + reconstructed
            normalized = reconstructed[0].permute(1, 2, 0).cpu().numpy()

        predicted = (normalized + 1) * np.array(photo.shape[1::-1]) / 2 - 0.5
        origin = int(np.argmin(xy[[0, 0, -1, -1], [0, -1, -1, 0]].sum(-1)))
        reference = np.rot90(xy, origin)
        errors = np.linalg.norm(
            sample_grid(predicted, material) - sample_grid(reference, material), axis=-1
        ).ravel()
        pooled.extend(errors.tolist())
        records.append({"id": entry["id"], "error_source_px": distribution(errors)})

    report = {
        "role": "annotation-assisted representation floor; no RGB prediction or rendering",
        "qualifying_scanner_result": False,
        "captures": len(records),
        "codec_sha256": file_hash(codec_path),
        "codec_training_manifest_sha256": payload["identity"]["manifest_sha256"],
        "native_rgb_root": str(native_rgb_root),
        "source_sha256": source_hashes(),
        "error_source_px": distribution(pooled),
        "per_sample": records,
    }
    write_json(output / "report.json", report)
    print(
        json.dumps({key: report[key] for key in ("captures", "error_source_px")}),
        flush=True,
    )
    return report


def training_batch(pages, indices, config, device):
    images, targets, aspects = [], [], []

    for index in indices:
        image, _, xy = pages.composition(int(index), isotropic_augmentation=True)
        target, aspect = canonical_target(
            xy, pages.samples[int(index)]["xyz"], pages.input_hw, config.grid_hw
        )
        image = cv2.resize(
            image, (config.image_edge,) * 2, interpolation=cv2.INTER_AREA
        )
        images.append(torch.from_numpy(image.transpose(2, 0, 1).copy()))
        targets.append(target)
        aspects.append(aspect)

    return (
        torch.stack(images).to(device),
        torch.stack(targets).to(device),
        torch.tensor(aspects, dtype=torch.float32, device=device),
    )


def train(
    manifest,
    codec_path,
    output,
    *,
    device,
    seed,
    steps,
    batch_size,
    fixed_eight=False,
    resume=False,
    stable_codes=False,
    width=None,
    layers=None,
    pose_grid=None,
):
    configure(seed, device)
    start = time.perf_counter()
    manifest, codec_path, output = map(Path, (manifest, codec_path, output))
    codec_payload = torch.load(codec_path, map_location="cpu", weights_only=True)

    if codec_payload["identity"]["manifest_sha256"] != file_hash(manifest):
        raise ValueError("RGB and codebook training manifests differ")

    model_config = dict(codec_payload["identity"]["config"])

    for name, value in (("width", width), ("layers", layers), ("pose_grid", pose_grid)):
        if value is not None:
            model_config[name] = value

    config = TokenConfig(**model_config)
    model = RGBDeformationTokens(config, codec_payload["books"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    identity = {
        "schema": SCHEMA,
        "config": config.payload(),
        "manifest_sha256": file_hash(manifest),
        "codec_sha256": file_hash(codec_path),
        "source_sha256": source_hashes(),
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "fixed_eight": fixed_eight,
        "code_target_mode": (
            "fixed-target-affine" if stable_codes else "adaptive-predicted-affine"
        ),
        "input_contract": "ordinary unmarked RGB photograph only",
        "boundary": "decoded map perimeter; no supplied geometry",
        "normalization": "pixel centers: 2*(xy+0.5)/photo_wh-1",
        "loss": "categorical residual stages + hard decoded map + pose + log aspect",
    }
    identity_text = json.dumps(identity, sort_keys=True)
    identity_hash = hashlib.sha256(identity_text.encode()).hexdigest()
    checkpoint = None

    if resume:
        checkpoint = torch.load(
            output / "last.pt", map_location="cpu", weights_only=True
        )

        if checkpoint["identity"] != identity:
            raise ValueError("Resume identity differs from the verified experiment")

        if checkpoint["step"] >= steps or (output / "summary.json").exists():
            raise ValueError("The trial is already complete")
    elif output.exists():
        raise FileExistsError("A new RGB trial requires fresh output")

    pages = RGBPages(manifest, "train", seed=seed)
    groups = {
        source: [
            i
            for i, entry in enumerate(pages.entries)
            if entry["source_dataset"] == source
        ]
        for source in sorted({entry["source_dataset"] for entry in pages.entries})
    }

    if set(groups) != {"doc3d", "uvdoc-raw"}:
        raise ValueError("The trial requires the expanded matched Doc3D/UVDoc corpus")

    rng = np.random.default_rng(seed + 1)
    source_names = sorted(groups)
    fixed = None
    selected = []

    if fixed_eight:
        selected = [index for name in source_names for index in groups[name][:4]]
        fixed = training_batch(pages, selected, config, device)

    history, seen, first = [], set(), 0

    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        pages.rng.bit_generator.state = checkpoint["composition_rng"]
        rng.bit_generator.state = checkpoint["batch_rng"]
        torch.set_rng_state(checkpoint["torch_rng"])

        if str(device).startswith("cuda"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])

        history = checkpoint["history"]
        seen = set(checkpoint["seen_ids"])
        first = checkpoint["step"]
    else:
        output.mkdir(parents=True)
        write_json(
            output / "identity.json", {"identity": identity, "sha256": identity_hash}
        )

    model.train()

    for step in range(first + 1, steps + 1):
        if fixed_eight:
            positions = rng.integers(0, 8, batch_size)
            image, target, aspect = (value[positions] for value in fixed)
            indices = [selected[int(position)] for position in positions]
        else:
            indices = [
                int(
                    rng.choice(
                        groups[
                            source_names[
                                (step * batch_size + offset) % len(source_names)
                            ]
                        ]
                    )
                )
                for offset in range(batch_size)
            ]
            image, target, aspect = training_batch(pages, indices, config, device)

        seen.update(pages.entries[index]["id"] for index in indices)
        learning_rate = 3e-5 + 0.5 * (3e-4 - 3e-5) * (
            1 + np.cos(np.pi * (step - 1) / steps)
        )

        for group in optimizer.param_groups:
            group["lr"] = float(learning_rate)

        prediction = model(image, target=target, stable_codes=stable_codes)
        affine_target, _ = model.codec.split_affine(target)
        pose_loss = 160 * F.l1_loss(
            model.codec.affine_grid(prediction["affine"]),
            model.codec.affine_grid(affine_target),
        )
        geometry_loss = 160 * F.l1_loss(prediction["grid"], target)
        aspect_loss = F.mse_loss(prediction["log_aspect"], aspect)
        ramp = min(1.0, step / 500)
        loss = prediction["classification_loss"] + pose_loss
        loss = loss + ramp * geometry_loss + aspect_loss

        if not torch.isfinite(loss):
            raise RuntimeError("A nonfinite training loss must not advance the trial")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        if step == 1 or step % 100 == 0 or step == steps:
            with torch.no_grad():
                error = (
                    (prediction["grid"] - target).square().sum(1).sqrt()
                    * pages.input_hw[0]
                    / 2
                )
                record = {
                    "step": step,
                    "loss": float(loss.detach()),
                    "classification": float(prediction["classification_loss"].detach()),
                    "pose_l1_320eq": float(pose_loss.detach()),
                    "hard_map_training_prepared_px": {
                        "median": float(error.median()),
                        "p95": float(torch.quantile(error.flatten(), 0.95)),
                    },
                    "seen_training_ids": len(seen),
                }

            history.append(record)
            write_json(output / "history.json", history)
            print(json.dumps(record), flush=True)

        if step % 500 == 0 or step == steps:
            atomic_save(
                output / "last.pt",
                {
                    "identity": identity,
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "composition_rng": pages.rng.bit_generator.state,
                    "batch_rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": (
                        torch.cuda.get_rng_state_all()
                        if str(device).startswith("cuda")
                        else []
                    ),
                    "history": history,
                    "seen_ids": sorted(seen),
                },
            )

    summary = {
        "identity": identity,
        "checkpoint_sha256": file_hash(output / "last.pt"),
        "final": history[-1],
        "unique_training_ids": len(seen),
        "training_source_counts": {
            name: len(indices) for name, indices in groups.items()
        },
        "fixed_training_ids": [pages.entries[index]["id"] for index in selected],
        "resources": resources(start, device),
        "qualification": "training diagnostics only; requires full native126 evaluation",
    }
    write_json(output / "summary.json", summary)
    print("SUMMARY", output / "summary.json", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("codec")
    fit.add_argument("--manifest", required=True)
    fit.add_argument("--output", required=True)
    fit.add_argument("--device", default="cuda")
    fit.add_argument("--seed", type=int, default=5303)
    fit.add_argument("--samples", type=int, default=40000)
    fit.add_argument("--iterations", type=int, default=12)
    fit.add_argument("--stages", type=int, default=8)
    fit.add_argument("--vocabulary", type=int, default=512)
    floor = commands.add_parser("floor")
    floor.add_argument("--codec-path", required=True)
    floor.add_argument("--manifest", required=True)
    floor.add_argument("--native-rgb-root", required=True)
    floor.add_argument("--output", required=True)
    floor.add_argument("--device", default="cuda")
    training = commands.add_parser("train")
    training.add_argument("--manifest", required=True)
    training.add_argument("--codec-path", required=True)
    training.add_argument("--output", required=True)
    training.add_argument("--device", default="cuda")
    training.add_argument("--seed", type=int, default=5303)
    training.add_argument("--steps", type=int, default=25000)
    training.add_argument("--batch-size", type=int, default=4)
    training.add_argument("--fixed-eight", action="store_true")
    training.add_argument("--resume", action="store_true")
    training.add_argument("--stable-codes", action="store_true")
    training.add_argument("--width", type=int)
    training.add_argument("--layers", type=int)
    training.add_argument("--pose-grid", type=int)
    arguments = vars(parser.parse_args())
    command = arguments.pop("command")
    {"codec": fit_codec, "floor": codec_floor, "train": train}[command](**arguments)


if __name__ == "__main__":
    main()
