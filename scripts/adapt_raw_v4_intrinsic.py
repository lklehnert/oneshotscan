"""Research-only adaptation from Kligler train groups, never any test pixels."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from oneshotscan.lighting.illumination import linear_to_srgb, srgb_to_linear
from research.raw_v4_methods.intrinsic import load_intrinsic
from research.raw_v4_methods.intrinsic_model import MAX_LOG_GAIN, training_objective
from scripts.evaluate_raw_v4_regional import EXTERNAL, _read, sha256
from scripts.train_raw_v4_intrinsic import batch, corpus, validate


VALIDATION_GROUPS = frozenset({"natiCHW04", "natiCHW05"})
FORBIDDEN_GROUPS = frozenset({"natiCHW01", "natiCHW02", "natiCHW03"})


def adapted_pair(image, target, shadow):
    source = srgb_to_linear(image)
    clean = srgb_to_linear(target)
    log_ratio = np.log(np.maximum(clean, 0.018)) - np.log(np.maximum(source, 0.018))
    unshadowed = ~shadow & (source.min(axis=-1) > 0.055) & (clean.min(axis=-1) > 0.055)
    base = (
        np.median(log_ratio[unshadowed], axis=0)
        if unshadowed.sum() >= 24
        else np.zeros(3)
    )
    tonal_reference = linear_to_srgb(np.clip(clean * np.exp(-base), 0, 1))

    # Blend ratios of reliable luminance rather than believing ratios of two
    # near-black JPEG pixels. Labels never become a network input.
    reliable = np.minimum(source.mean(axis=-1) / 0.10, 1.0)
    mass = cv2.GaussianBlur(reliable, (5, 5), 0.95)
    ratio = np.clip(log_ratio - base, 0, MAX_LOG_GAIN).astype(np.float32)
    normalized = cv2.GaussianBlur(
        ratio * reliable[..., None], (5, 5), 0.95
    ) / np.maximum(mass[..., None], 0.05)
    return tonal_reference, np.clip(normalized, 0, MAX_LOG_GAIN)


def training_data(path, edge):
    if sha256(path) != EXTERNAL["Kligler"][1]:
        raise ValueError("Expected the pinned Kligler archive")

    training, validation = [], []
    groups = set()
    with ZipFile(path) as archive:
        roles = {}
        for role in ("input", "target", "mask"):
            found = [
                n
                for n in archive.namelist()
                if n.startswith(f"Kligler/train/{role}/") and not n.endswith("/")
            ]
            roles[role] = {Path(n).stem: n for n in found}
            if len(found) != 272 or len(roles[role]) != 272:
                raise ValueError("Unexpected Kligler train set")

        for case, member in sorted(roles["input"].items()):
            group = case.rsplit("_", 1)[0]
            if group in FORBIDDEN_GROUPS:
                raise ValueError(f"Test document in training manifest: {case}")

            groups.add(group)
            image, orientation = _read(archive, member, "RGB")
            target, target_orientation = _read(archive, roles["target"][case], "RGB")
            mask, mask_orientation = _read(archive, roles["mask"][case], "L")
            if (
                image.shape != target.shape
                or mask.shape != image.shape[:2]
                or len({orientation, target_orientation, mask_orientation}) != 1
            ):
                raise ValueError(f"Unregistered training pair {case}")

            image = np.clip(
                cv2.resize(image, (edge, edge), interpolation=cv2.INTER_AREA), 0, 1
            )
            target = np.clip(
                cv2.resize(target, (edge, edge), interpolation=cv2.INTER_AREA), 0, 1
            )
            shadow = (
                cv2.resize(mask, (edge, edge), interpolation=cv2.INTER_NEAREST) >= 0.5
            )
            reference, gain = adapted_pair(image, target, shadow)
            group_data = validation if group in VALIDATION_GROUPS else training
            group_data.append((image, gain, reference))
            group_data.append((reference, np.zeros_like(gain), reference))

    def pack(data):
        x, log, r = (
            np.float32(a).transpose(0, 3, 1, 2) for a in zip(*data, strict=True)
        )
        mask = torch.ones((len(x), 1, edge, edge), device="cuda")
        return (
            torch.from_numpy(np.uint8(np.rint(x * 255))).cuda(),
            mask,
            torch.from_numpy(log.astype(np.float16)).cuda(),
            torch.from_numpy(np.uint8(np.rint(r * 255))).cuda(),
        )

    return pack(training), pack(validation), sorted(groups - VALIDATION_GROUPS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--archive", type=Path, default=Path("data/paired-shadow-research/kligler.zip")
    )
    parser.add_argument("--steps", type=int, default=1800)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")

    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(24921)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    model, edge, _ = load_intrinsic(args.initial, "cuda")
    print("Loading document-disjoint training pairs", flush=True)
    train, valid, groups = training_data(args.archive, edge)
    artificial = corpus(512, edge, 88013, "cuda")
    artificial_valid = corpus(80, edge, 61019, "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-4, weight_decay=4e-4)
    scaler = torch.amp.GradScaler("cuda")
    best = float("inf")
    for step in range(1, args.steps + 1):
        model.train()
        source = artificial if step % 3 == 0 else train
        ids = torch.randint(len(source[0]), (8,), device="cuda")
        image, mask, gain, target = batch(source, ids)

        if step % 2 == 0:
            image, mask, gain, target = (
                a.flip(-1) for a in (image, mask, gain, target)
            )

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            output = model(image, mask)

        loss = training_objective(output.float(), gain, image, target, mask)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(optimizer)
        scaler.update()

        if step % 200 == 0 or step == args.steps:
            real = validate(model, valid, True, 8)
            synthetic = validate(model, artificial_valid, True, 8)
            combined = 0.60 * real["loss"] + 0.40 * synthetic["loss"]
            print(
                json.dumps(
                    {
                        "step": step,
                        "real": real,
                        "synthetic": synthetic,
                        "criterion": combined,
                    }
                ),
                flush=True,
            )
            if combined < best:
                best = combined
                width = model.gain.in_channels
                torch.save(
                    {
                        "weights": model.state_dict(),
                        "width": width,
                        "edge": edge,
                        "mode": "paired",
                        "step": step,
                        "training_groups": groups,
                        "validation_groups": sorted(VALIDATION_GROUPS),
                        "initial_sha256": sha256(args.initial),
                        "archive_sha256": EXTERNAL["Kligler"][1],
                    },
                    args.output / "best.pt",
                )


if __name__ == "__main__":
    main()
