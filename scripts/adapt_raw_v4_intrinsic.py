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
from research.raw_v4_methods.light_equivariance import (
    attenuation_fields,
    context_view,
    crossed_loss,
    darken,
    differential_loss,
    difference_error,
    material_depth,
    material_view,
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

        cases = [
            (case, member, case.rsplit("_", 1)[0])
            for case, member in sorted(roles["input"].items())
        ]
        groups = {group for _, _, group in cases}
        if groups & FORBIDDEN_GROUPS:
            raise ValueError("A test document was found in the training manifest")

        def allocate(count):
            rgb_shape = (2 * count, 3, edge, edge)
            return (
                torch.empty(rgb_shape, dtype=torch.uint8, device="cuda"),
                torch.ones(
                    (2 * count, 1, edge, edge), dtype=torch.uint8, device="cuda"
                ),
                torch.empty(rgb_shape, dtype=torch.float16, device="cuda"),
                torch.empty(rgb_shape, dtype=torch.uint8, device="cuda"),
            )

        # Allocate the final compact tensors, rather than retaining and then
        # repacking every float32 image/label in the guest. At detail resolution
        # the latter can exceed guest RAM before the first training step.
        val_count = sum(group in VALIDATION_GROUPS for _, _, group in cases)
        packs = (allocate(len(cases) - val_count), allocate(val_count))
        positions = [0, 0]

        def quantize(rgb):
            return torch.from_numpy(np.uint8(np.rint(rgb.transpose(2, 0, 1) * 255)))

        for case, member, group in cases:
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
            split = int(group in VALIDATION_GROUPS)
            x, _, log_gain, target_rgb = packs[split]
            slot = positions[split]
            clean = quantize(reference)
            x[slot].copy_(quantize(image))
            x[slot + 1].copy_(clean)
            log_gain[slot].copy_(
                torch.from_numpy(gain.transpose(2, 0, 1).astype(np.float16))
            )
            log_gain[slot + 1].zero_()
            target_rgb[slot : slot + 2].copy_(clean.expand(2, -1, -1, -1))
            positions[split] += 2

    return packs[0], packs[1], sorted(groups - VALIDATION_GROUPS)


def document_replays(dataset):
    return dataset[3][1::2].cpu().numpy().transpose(0, 2, 3, 1) / np.float32(255)


@torch.inference_mode()
def validate_context_changes(model, data):
    model.eval()
    rng = torch.Generator().manual_seed(21893)
    sums = torch.zeros(2, device="cuda", dtype=torch.float64)
    mass = torch.zeros((), device="cuda", dtype=torch.float64)

    for start in range(0, len(data[0]), 8):
        photo, paper, _, _ = batch(data, slice(start, start + 8))
        field = attenuation_fields(
            len(photo), photo.shape[-1], generator=rng, device=photo.device
        )
        reliable = paper * (photo.mean(dim=1, keepdim=True) > 0.10)
        mass += reliable.sum()

        with torch.autocast("cuda"):
            base = model(photo, paper).float()
            for index, exterior in enumerate((False, True)):
                view, expected = context_view(
                    photo, paper, field, exterior_only=exterior
                )
                changed = model(view, paper).float()
                error = difference_error(base, changed, expected).mean(
                    dim=1, keepdim=True
                )
                sums[index] += (error * reliable).sum()

    shared, exterior = (sums / mass.clamp_min(1)).tolist()
    return {"shared_log_mae": shared, "exterior_log_mae": exterior}


@torch.inference_mode()
def validate_material_changes(model, data):
    model.eval()
    rng = torch.Generator().manual_seed(40481)
    totals = torch.zeros(2, device="cuda", dtype=torch.float64)
    counts = torch.zeros_like(totals)

    for start in range(0, len(data[0]), 8):
        photo, paper, _, _ = batch(data, slice(start, start + 8))
        depth = material_depth(paper, generator=rng)
        modified = material_view(photo, depth)
        with torch.autocast("cuda"):
            original = model(photo, paper).float()
            changed = model(modified, paper).float()

        error = (changed - original).abs().mean(dim=1, keepdim=True)
        readable = (paper > 0) & (modified.mean(dim=1, keepdim=True) > 0.10)
        altered = depth[:, :1] > 0
        for idx, region in enumerate((altered, ~altered)):
            eligible = readable & region
            totals[idx] += (error * eligible).sum()
            counts[idx] += eligible.sum()

    edited, untouched = (totals / counts.clamp_min(1)).tolist()
    return {"edited_log_mae": edited, "untouched_log_mae": untouched}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--archive", type=Path, default=Path("data/paired-shadow-research/kligler.zip")
    )
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument(
        "--recipe",
        choices=(
            "paired",
            "relight",
            "capture",
            "context",
            "material",
            "material-paired",
            "material-crossed",
        ),
        default="paired",
    )
    parser.add_argument(
        "--selection",
        choices=("recipe", "common"),
        default="recipe",
        help="Common selects all capture-based runs by the same dev objective",
    )
    parser.add_argument("--captures", type=Path)
    args = parser.parse_args()
    crossed_recipe = args.recipe == "material-crossed"
    augment_real_material = args.recipe in ("material-paired", "material-crossed")
    material_recipe = args.recipe == "material" or augment_real_material
    context_recipe = args.recipe == "context" or material_recipe
    captures_recipe = args.recipe == "capture" or context_recipe
    if captures_recipe != (args.captures is not None):
        parser.error(
            "Specify --captures for capture, context, and material recipes only"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")

    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(24921)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    model, edge, _ = load_intrinsic(args.initial, "cuda")
    print("Loading document-disjoint training pairs", flush=True)
    train, valid, groups = training_data(args.archive, edge)
    relight = args.recipe != "paired"
    family = "hybrid" if relight else "analytic"
    artificial = corpus(640 if relight else 512, edge, 88013, "cuda", family=family)
    artificial_valid = corpus(96 if relight else 80, edge, 61019, "cuda", family=family)
    relit, relit_valid = None, None
    if args.recipe == "relight":
        print("Relighting clean training documents with procedural light", flush=True)
        relit = corpus(
            768, edge, 44737, "cuda", family=family, documents=document_replays(train)
        )
        relit_valid = corpus(
            96, edge, 44741, "cuda", family=family, documents=document_replays(valid)
        )
    elif captures_recipe:
        from research.raw_v4_methods.capture_relighting import (
            capture_corpus,
            read_captures,
        )

        print(
            "Relighting clean documents with disjoint captured blank fields", flush=True
        )
        captures = read_captures(args.captures)
        relit = capture_corpus(
            captures["train"],
            edge,
            44737,
            "cuda",
            documents=document_replays(train),
            replays=8,
        )
        relit_valid = capture_corpus(
            captures["dev"],
            edge,
            44741,
            "cuda",
            documents=document_replays(valid),
            replays=4,
        )

    if context_recipe:
        intervention_rng = torch.Generator().manual_seed(21871)
    if material_recipe:
        material_rng = torch.Generator().manual_seed(40457)
    if augment_real_material:
        real_material_rng = torch.Generator().manual_seed(40501)
    if crossed_recipe:
        crossed_rng = torch.Generator().manual_seed(40523)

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
        if context_recipe and source is not train and step % 5 != 0:
            field = attenuation_fields(
                len(image), edge, generator=intervention_rng, device=image.device
            )
            exterior = step % 2 == 0
            view, depth = context_view(image, mask, field, exterior_only=exterior)
            with torch.autocast("cuda"):
                changed = model(view, mask).float()

            weight = 1.5 if exterior else 0.7
            loss += weight * differential_loss(
                output.float(), changed, depth, image, mask
            )

        material_step = step % 4 in (1, 2) and (
            (material_recipe and source is not train)
            or (augment_real_material and source is train)
        )
        if material_step:
            # On real pairs (including clean replays), a reflectance edit
            # must not alter the light ratio. Keep the synthetic RNG stream
            # unchanged for comparison with the original material recipe.
            generator = real_material_rng if source is train else material_rng
            depth = material_depth(mask, generator=generator)
            printed = material_view(presented, depth)
            target_printed = material_view(target, depth)
            if crossed_recipe and step % 8 in (1, 2):
                light = attenuation_fields(
                    len(image), edge, generator=crossed_rng, device=image.device
                )
                # Darken the originally presented context too. The clean
                # printed target retains the material edit but not the light.
                light_only = darken(presented, light)
                both = darken(printed, light)
                with torch.autocast("cuda"), torch.no_grad():
                    print_teacher = model(printed, mask).float()
                    light_teacher = model(light_only, mask).float()
                with torch.autocast("cuda"):
                    changed = model(both, mask).float()

                objective = training_objective(
                    changed,
                    (gain + light).clamp(max=MAX_LOG_GAIN),
                    both,
                    target_printed,
                    mask,
                    detail_weight=max(0.20, detail_weight),
                    clean_weight=clean_weight,
                )
                agreement = crossed_loss(
                    print_teacher, light_teacher, changed, light, depth, both, mask
                )
                loss += 0.60 * objective + 1.20 * agreement
            else:
                with torch.autocast("cuda"):
                    changed = model(printed, mask).float()

                objective = training_objective(
                    changed,
                    gain,
                    printed,
                    target_printed,
                    mask,
                    detail_weight=detail_weight,
                )
                invariant = differential_loss(
                    output.float(), changed, torch.zeros_like(mask), printed, mask
                )
                loss += 0.60 * objective + 1.20 * invariant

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

            record["common_criterion"] = combined
            if context_recipe:
                context_scores = validate_context_changes(model, relit_valid)
                record["context_changes"] = context_scores
                combined += 0.20 * context_scores["shared_log_mae"]
                combined += 0.32 * context_scores["exterior_log_mae"]

                material_scores = validate_material_changes(model, relit_valid)
                record["material_changes"] = material_scores
                if material_recipe:
                    combined += 0.20 * material_scores["edited_log_mae"]
                    combined += 0.10 * material_scores["untouched_log_mae"]

            record["recipe_criterion"] = combined
            if args.selection == "common":
                combined = record["common_criterion"]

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
                        "selection": args.selection,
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
