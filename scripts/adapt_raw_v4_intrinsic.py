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
from research.raw_v4_methods.intrinsic_model import (
    MAX_LOG_GAIN,
    training_objective,
    with_context,
)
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
    parser.add_argument("--recipe", choices=("paired", "relight"), default="paired")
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
    relight = args.recipe == "relight"
    family = "hybrid" if relight else "analytic"
    artificial = corpus(640 if relight else 512, edge, 88013, "cuda", family=family)
    artificial_valid = corpus(96 if relight else 80, edge, 61019, "cuda", family=family)
    relit, relit_valid = None, None
    if relight:
        print("Relighting clean training documents with procedural light", flush=True)

        def documents(dataset):
            return dataset[3][1::2].cpu().numpy().transpose(0, 2, 3, 1) / np.float32(
                255
            )

        relit = corpus(
            768, edge, 44737, "cuda", family=family, documents=documents(train)
        )
        relit_valid = corpus(
            96, edge, 44741, "cuda", family=family, documents=documents(valid)
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-4, weight_decay=4e-4)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=2e-5)
        if relight
        else None
    )
    scaler = torch.amp.GradScaler("cuda")
    clean_weight = 0.38 if relight else 0.17
    best = float("inf")
    for step in range(1, args.steps + 1):
        model.train()
        cycle = (train, artificial, relit) if relight else (artificial, train, train)
        source = cycle[step % 3]
        ids = torch.randint(len(source[0]), (8,), device="cuda")
        image, mask, gain, target = batch(source, ids)

        if step % 2 == 0:
            image, mask, gain, target = (
                a.flip(-1) for a in (image, mask, gain, target)
            )

        presented = with_context(image, mask, enabled=not relight or step % 5 != 0)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            output = model(presented, mask)

        detail_weight = 0.20 if relight and source is not train else 0
        loss = training_objective(
            output.float(),
            gain,
            image,
            target,
            mask,
            detail_weight=detail_weight,
            clean_weight=clean_weight,
        )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()

        if step % 200 == 0 or step == args.steps:
            real = validate(model, valid, True, 8, clean_weight=clean_weight)
            synthetic = validate(
                model, artificial_valid, True, 8, clean_weight=clean_weight
            )
            combined = 0.60 * real["loss"] + 0.40 * synthetic["loss"]
            record = {"step": step, "real": real, "synthetic": synthetic}
            if relit_valid is not None:
                relit_scores = validate(
                    model, relit_valid, True, 8, clean_weight=clean_weight
                )
                combined = 0.45 * real["loss"] + 0.30 * synthetic["loss"]
                combined += 0.25 * relit_scores["loss"]
                record["relit"] = relit_scores

            record["criterion"] = combined
            print(json.dumps(record), flush=True)
            with (args.output / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")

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
                        **({"recipe": args.recipe} if relight else {}),
                        "training_groups": groups,
                        "validation_groups": sorted(VALIDATION_GROUPS),
                        "initial_sha256": sha256(args.initial),
                        "archive_sha256": EXTERNAL["Kligler"][1],
                    },
                    args.output / "best.pt",
                )


if __name__ == "__main__":
    main()
