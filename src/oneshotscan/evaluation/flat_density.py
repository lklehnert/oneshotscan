"""Train positive-only patch densities and test their geometric usefulness."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import torch

from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.geometry.flat_patch_density import DensityConfig, FlatPatchDensity
from oneshotscan.geometry.material_patches import (
    sample_material_patches,
    smooth_source_displacement,
)


SCHEMA = "oneshotscan-flat-density-control-v1"
ALLOWED_SOURCES = {"doc3d", "uvdoc-raw"}


def file_hash(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def source_hashes():
    package = Path(__file__).resolve().parents[1]
    paths = (
        Path(__file__),
        package / "geometry/flat_patch_density.py",
        package / "geometry/material_patches.py",
        package / "geometry/resample.py",
        package / "data/rgb_data.py",
        package / "data/native_rgb_data.py",
    )
    return {str(path.relative_to(package)): file_hash(path) for path in paths}


def split_training_ids(entries, seed):
    """Hold out training capture IDs; the fixed development set is excluded."""
    train = [entry for entry in entries if entry["split"] == "train"]
    development = {entry["id"] for entry in entries if entry["split"] == "validation"}

    if (
        {entry["source_dataset"] for entry in train} != ALLOWED_SOURCES
        or len({entry["id"] for entry in train}) != len(train)
        or {entry["id"] for entry in train} & development
    ):
        raise ValueError("Density training requires disjoint approved capture IDs")

    rng = np.random.default_rng(seed)
    holdout = set()

    for source in sorted(ALLOWED_SOURCES):
        captures = sorted(
            entry["id"] for entry in train if entry["source_dataset"] == source
        )

        if len(captures) < 2:
            raise ValueError("Both sources need at least two training captures")

        indices = rng.permutation(len(captures))[: max(1, len(captures) // 5)]
        holdout.update(captures[int(index)] for index in indices)

    return holdout


def patch_centers(aspect, span, count, rng):
    half = np.array([span, span * aspect]) / 2

    if (half >= 0.45).any():
        raise ValueError("The patch footprint is too large for the material page")

    return rng.uniform(half + 0.03, 0.97 - half, size=(count, 2))


def prepare(manifest, output, *, seed=9401, repeats=2, patches_per_capture=16):
    from oneshotscan.data.rgb_data import RGBPages, load_rgb_manifest

    output = Path(output)

    if output.exists():
        raise ValueError("Inspect and preserve the existing density cache")

    if repeats < 1 or patches_per_capture < 1:
        raise ValueError("Density cache repetition and patch counts must be positive")

    payload = load_rgb_manifest(manifest)
    holdout = split_training_ids(payload["samples"], seed)
    pages = RGBPages(manifest, "train", seed=seed)
    output.mkdir(parents=True)
    patches = []
    held_out = []
    rows = []
    unsupported = 0

    for index, entry in enumerate(pages.entries):
        width, height = material_dimensions(pages.samples[index]["xyz"])
        aspect = float(width / height)
        accepted = 0

        for repeat in range(repeats):
            rng = np.random.default_rng(np.random.SeedSequence([seed, index, repeat]))
            pages.rng = rng
            photo, _, xy = pages.composition(index, isotropic_augmentation=True)
            span = float(rng.uniform(0.08, min(0.24, 0.7 / aspect)))
            centers = patch_centers(aspect, span, patches_per_capture, rng)

            sampled = sample_material_patches(photo, xy, centers, span, aspect)

            for patch in sampled:
                if patch is None:
                    unsupported += 1
                    continue

                patches.append(patch)
                held_out.append(entry["id"] in holdout)
                accepted += 1

        rows.append(
            {
                "id": entry["id"],
                "source_dataset": entry["source_dataset"],
                "prepared_sha256": entry["sha256"],
                "internal_holdout": entry["id"] in holdout,
                "patches": accepted,
            }
        )

        if (index + 1) % 250 == 0:
            print(
                json.dumps({"captures_prepared": index + 1, "patches": len(patches)}),
                flush=True,
            )

    array = np.stack(patches).astype(np.float16)
    holdout_mask = np.asarray(held_out, dtype=np.bool_)
    np.savez_compressed(output / "patches.npz", patches=array, holdout=holdout_mask)
    metadata = {
        "schema": SCHEMA,
        "manifest": str(Path(manifest).resolve()),
        "manifest_sha256": file_hash(manifest),
        "sources": source_hashes(),
        "seed": seed,
        "side": 24,
        "supersampling": 3,
        "repeats": repeats,
        "patches_per_capture": patches_per_capture,
        "positive_patches": len(array),
        "unsupported_patches": unsupported,
        "internal_holdout_patches": int(holdout_mask.sum()),
        "internal_split_unit": "training capture IDs; geometry groups are not separated",
        "development_used_for_training": False,
        "rows": rows,
        "patches_sha256": file_hash(output / "patches.npz"),
    }
    write_json(output / "metadata.json", metadata)
    print("CACHE", output, "PATCHES", len(array), flush=True)
    return metadata


def load_cache(cache):
    cache = Path(cache)
    metadata = json.loads((cache / "metadata.json").read_text())

    if (
        metadata["schema"] != SCHEMA
        or metadata["patches_sha256"] != file_hash(cache / "patches.npz")
        or metadata["sources"] != source_hashes()
        or metadata["development_used_for_training"] is not False
    ):
        raise ValueError("The positive-only density cache identity has changed")

    with np.load(cache / "patches.npz", allow_pickle=False) as data:
        pixels = data["patches"].astype(np.float32)
        holdout = data["holdout"]

    if (
        pixels.shape != (metadata["positive_patches"], 24, 24)
        or holdout.dtype != np.bool_
        or holdout.shape != (len(pixels),)
        or not holdout.any()
        or holdout.all()
        or not np.isfinite(pixels).all()
        or pixels.min() < 0
        or pixels.max() > 1
    ):
        raise ValueError("Invalid density pixels or internal split")

    return pixels, holdout, metadata


def average_nll(model, pixels, *, batch=128):
    values = []

    with torch.no_grad():
        for block in pixels.split(batch):
            values.append((-model(block) / block[0].numel()).cpu())

    return float(torch.cat(values).mean())


def train(
    cache, output, *, steps=8000, batch=128, seed=9401, device="cuda", resume=False
):
    if steps < 1 or batch < 1:
        raise ValueError("Density steps and batch must be positive")

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    pixels, holdout, metadata = load_cache(cache)
    config = DensityConfig()
    identity = {
        "schema": SCHEMA,
        "cache_sha256": metadata["patches_sha256"],
        "manifest_sha256": metadata["manifest_sha256"],
        "sources": source_hashes(),
        "config": asdict(config),
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "objective": "positive-only continuous grayscale patch likelihood",
    }
    output = Path(output)

    if output.exists() != resume:
        raise ValueError(
            "Inspect existing density output and specify resume explicitly"
        )

    model = FlatPatchDensity(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0002)
    start_step = 0
    best_nll = float("inf")

    if resume:
        state = torch.load(output / "last.pt", map_location="cpu", weights_only=True)

        if state["identity"] != identity or state["step"] >= steps:
            raise ValueError(
                "Density resume identity differs or training already completed"
            )

        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])

        if device.startswith("cuda"):
            torch.cuda.set_rng_state(state["cuda_rng"], device)

        start_step = state["step"]
        best_nll = state["best_nll"]
    else:
        output.mkdir(parents=True)
        write_json(output / "identity.json", identity)

    training = torch.from_numpy(pixels[~holdout, None]).to(device)
    validation = torch.from_numpy(pixels[holdout, None]).to(device)
    initial_nll = average_nll(model, validation[:1024])
    started = time.perf_counter()

    for step in range(start_step + 1, steps + 1):
        indices = torch.randint(len(training), (batch,), device=device)
        positive = training[indices]
        noise = (torch.rand_like(positive) - 0.5) / 255
        positive = (positive + noise).clamp(0, 1)
        optimizer.zero_grad(set_to_none=True)
        loss = -model(positive).mean() / (config.side * config.side)

        if not torch.isfinite(loss):
            raise ValueError("The density objective became non-finite")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
        optimizer.step()

        if step % 500 == 0 or step == steps:
            holdout_nll = average_nll(model, validation[:2048])
            improved = holdout_nll < best_nll
            best_nll = min(best_nll, holdout_nll)
            receipt = {
                "identity": identity,
                "step": step,
                "scope": "training-only appearance likelihood; no scanner accuracy",
                "internal_holdout_nll_per_pixel": holdout_nll,
            }

            if improved:
                best_temporary = output / "best.pt.tmp"
                model.save(best_temporary, receipt=receipt)
                best_temporary.replace(output / "best.pt")

            state = {
                "identity": identity,
                "step": step,
                "best_nll": best_nll,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng": torch.get_rng_state(),
                "cuda_rng": (
                    torch.cuda.get_rng_state(device)
                    if device.startswith("cuda")
                    else None
                ),
            }
            temporary = output / "last.pt.tmp"
            torch.save(state, temporary)
            temporary.replace(output / "last.pt")
            print(
                json.dumps(
                    {
                        "step": step,
                        "training_nll": float(loss.detach()),
                        "holdout_nll": holdout_nll,
                    }
                ),
                flush=True,
            )

    summary = {
        "identity": identity,
        "complete": True,
        "completed_steps": steps,
        "initial_internal_holdout_nll_per_pixel": initial_nll,
        "best_internal_holdout_nll_per_pixel": best_nll,
        "checkpoint_sha256": file_hash(output / "best.pt"),
        "scope": "positive-only appearance training; no RGB scanner accuracy",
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
    write_json(output / "summary.json", summary)
    print("SUMMARY", output / "summary.json", flush=True)
    return summary


def score_patches(model, patches, device):
    if not patches or any(patch is None for patch in patches):
        return None

    pixels = torch.from_numpy(np.stack(patches)[:, None]).to(device)

    with torch.no_grad():
        return (-model(pixels) / pixels[0].numel()).cpu().numpy()


def screen(manifest, native_rgb_root, checkpoint, output, *, device="cuda", limit=None):
    from oneshotscan.data.native_rgb_data import native_validation_composition
    from oneshotscan.data.rgb_data import RGBPages

    output = Path(output)

    if output.exists():
        raise ValueError("Inspect and preserve the existing likelihood screen")

    torch.set_num_threads(2)
    model, receipt = FlatPatchDensity.load(checkpoint, device=device)
    pages = RGBPages(manifest, "validation")

    if receipt["identity"]["manifest_sha256"] != file_hash(manifest):
        raise ValueError("Density screen manifest differs from training")

    output.mkdir(parents=True)
    records = []
    comparison_modes = ("native", "prepared640")
    amplitudes = (0.5, 2.0, 8.0, 32.0)
    count = len(pages.entries) if limit is None else min(limit, len(pages.entries))
    started = time.perf_counter()

    for index in range(count):
        photo, _, xy, _ = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        width, height = material_dimensions(pages.samples[index]["xyz"])
        aspect = float(width / height)
        span = min(0.16, 0.7 / aspect)
        centers = patch_centers(aspect, span, 12, np.random.default_rng(11000 + index))
        source_hw = np.array(photo.shape[1::-1], dtype=float)

        for resolution in comparison_modes:
            source = photo
            chart = xy
            scale = np.ones(2)

            if resolution == "prepared640":
                source = cv2.resize(photo, (640, 640), interpolation=cv2.INTER_AREA)
                scale = 640 / source_hw
                chart = (xy + 0.5) * scale - 0.5

            originals = sample_material_patches(source, chart, centers, span, aspect)
            base = score_patches(model, originals, device)
            informative = np.array(
                [
                    patch.std() > 0.04 if patch is not None else False
                    for patch in originals
                ]
            )
            controls = {}

            for name, controlled in (
                ("blurred", cv2.GaussianBlur(source, (5, 5), 1.0)),
                ("constant_mean", np.full_like(source, float(source.mean()))),
            ):
                samples = sample_material_patches(
                    controlled, chart, centers, span, aspect
                )
                scores = score_patches(model, samples, device)
                controls[name] = (
                    None
                    if scores is None or base is None
                    else float((scores - base).mean())
                )

            # Isotropic scale controls change the printed footprint deliberately.
            # They reveal nuisance preferences and are not correspondence errors.
            for footprint in (0.8, 1.2):
                samples = sample_material_patches(
                    source, chart, centers, span * footprint, aspect
                )
                scores = score_patches(model, samples, device)
                controls[f"footprint_{footprint}"] = (
                    None
                    if scores is None or base is None
                    else float((scores - base).mean())
                )

            for amplitude in amplitudes:
                for mode in range(6):
                    # Perturb in native units before anisotropic prepared resizing.
                    native_perturbation = xy.copy()
                    v, u = np.meshgrid(
                        np.linspace(0, 1, xy.shape[0]),
                        np.linspace(0, 1, xy.shape[1]),
                        indexing="ij",
                    )
                    native_perturbation += smooth_source_displacement(
                        np.stack((u, v), -1), amplitude, mode
                    )
                    candidate_chart = (native_perturbation + 0.5) * scale - 0.5
                    samples = sample_material_patches(
                        source, candidate_chart, centers, span, aspect
                    )
                    scores = score_patches(model, samples, device)
                    supported = base is not None and scores is not None
                    difference = scores - base if supported else None
                    records.append(
                        {
                            "id": pages.entries[index]["id"],
                            "resolution": resolution,
                            "native_amplitude_upper_bound_px": amplitude,
                            "mode": mode,
                            "supported": supported,
                            "correct_preferred": (
                                bool(difference.mean() > 0) if supported else False
                            ),
                            "nll_delta_mean": (
                                float(difference.mean()) if supported else None
                            ),
                            "informative_patches": int(informative.sum()),
                            "informative_correct_preferred": (
                                bool(difference[informative].mean() > 0)
                                if supported and informative.any()
                                else False
                            ),
                            "nuisance_nll_delta_mean": controls,
                        }
                    )

        if (index + 1) % 10 == 0:
            print(json.dumps({"captures_screened": index + 1}), flush=True)

    summary = {}

    for resolution in comparison_modes:
        summary[resolution] = {}

        for amplitude in amplitudes:
            selected = [
                record
                for record in records
                if record["resolution"] == resolution
                and record["native_amplitude_upper_bound_px"] == amplitude
            ]
            supported = [record for record in selected if record["supported"]]
            summary[resolution][str(amplitude)] = {
                "comparisons": len(selected),
                "supported": len(supported),
                "correct_preferred_all_fraction": float(
                    np.mean([record["correct_preferred"] for record in selected])
                ),
                "correct_preferred_supported_fraction": (
                    float(
                        np.mean([record["correct_preferred"] for record in supported])
                    )
                    if supported
                    else None
                ),
                "nll_delta_median": (
                    float(np.median([record["nll_delta_mean"] for record in supported]))
                    if supported
                    else None
                ),
            }

    report = {
        "schema": SCHEMA,
        "scope": "annotation-assisted appearance-objective falsification; not scanner accuracy",
        "qualifies_scanner_accuracy": False,
        "captures": count,
        "checkpoint": str(Path(checkpoint).resolve()),
        "checkpoint_sha256": file_hash(checkpoint),
        "sources": source_hashes(),
        "model_receipt": receipt,
        "summary": summary,
        "records": records,
        "wall_seconds": time.perf_counter() - started,
    }
    write_json(output / "report.json", report)
    print("REPORT", output / "report.json", flush=True)
    print("SUMMARY", json.dumps(summary), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--manifest", required=True)
    prepare_parser.add_argument("--output", required=True)
    prepare_parser.add_argument("--seed", type=int, default=9401)
    prepare_parser.add_argument("--repeats", type=int, default=2)
    prepare_parser.add_argument("--patches-per-capture", type=int, default=16)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--cache", required=True)
    train_parser.add_argument("--output", required=True)
    train_parser.add_argument("--steps", type=int, default=8000)
    train_parser.add_argument("--batch", type=int, default=128)
    train_parser.add_argument("--seed", type=int, default=9401)
    train_parser.add_argument("--device", default="cuda")
    train_parser.add_argument("--resume", action="store_true")
    screen_parser = commands.add_parser("screen")
    screen_parser.add_argument("--manifest", required=True)
    screen_parser.add_argument("--native-rgb-root", required=True)
    screen_parser.add_argument("--checkpoint", required=True)
    screen_parser.add_argument("--output", required=True)
    screen_parser.add_argument("--device", default="cuda")
    screen_parser.add_argument("--limit", type=int)
    arguments = vars(parser.parse_args())
    command = arguments.pop("command")
    {"prepare": prepare, "train": train, "screen": screen}[command](**arguments)


if __name__ == "__main__":
    main()
