"""Measure reflectance restoration and exposure-independent spatial error."""

import argparse
import json
from pathlib import Path
import re
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.lighting.illumination import (
    linear_to_srgb,
    normalize_illumination,
    srgb_to_linear,
)
from oneshotscan.pipeline.raw_scan import output_size, render_raw
from research.raw_v4_followup.light import projected_paper
from research.raw_v4_methods.anchor_fusion import fuse_anchored
from research.raw_v4_methods.crease_ridge import ridge_residual
from research.raw_v4_methods.directional_crease import (
    compare_crease_detail,
    crease_detail,
)
from research.raw_v4_methods.envelope_refine import refine_envelope
from research.raw_v4_methods.glyph_light import refine_glyphs
from research.raw_v4_methods.intrinsic import (
    calibrate_relative,
    infer_field,
    load_intrinsic,
    project_field,
    render_field,
    uses_context,
    white_exposure,
)
from research.raw_v4_methods.intrinsic_scenes import KINDS, intrinsic_scene
from research.raw_v4_methods.regional import regional_variants
from research.raw_v4_methods.relative import relative_variants
from research.raw_v4_methods.paper_color import paper_color_arms, paper_color_scores
from research.raw_v4_methods.source_scenes import PROFILES, scene
from scripts.evaluate_raw_v4_fields import source_photo
from scripts.evaluate_raw_v4_interior import ARCHIVE, archive_rows, read_map
from scripts.evaluate_raw_v4_lighting import comparison
from scripts.evaluate_raw_v4_regional import EXTERNAL, _fit, _read, score, sha256


BASELINES = ("raw", "classical", "bounded-classical", "chroma-global")


def crease_arms(corrected, support, *, verify_contrast):
    if verify_contrast:
        shape, checked = compare_crease_detail(corrected, support)
        return {"directional": shape, "directional-contrast": checked}

    return {"directional": crease_detail(corrected, support)}


def restoration(
    photo,
    paper,
    raw,
    valid,
    support,
    xy,
    models,
    *,
    refine=False,
    glyphs=False,
    directional=False,
    verify_contrast=False,
    anchored=False,
    consensus=False,
):
    output, gains = {}, {}
    evidence = normalize_illumination(raw, support) if refine or anchored else None
    no_exterior = bool(np.all(paper))

    def add_crease(name, corrected, prior):
        for suffix, residual in crease_arms(
            corrected, support, verify_contrast=verify_contrast
        ).items():
            fitted = render_field(raw, support, prior + residual[..., None])
            output[f"{name}-{suffix}"] = fitted.corrected
            gains[f"{name}-{suffix}"] = fitted.requested_log_gain

    for name, (model, edge, mode) in models.items():
        context_modes = (True, False) if uses_context(mode) else (False,)
        for context in context_modes:
            arm = name if context or mode == "masked" else name + "-ablated"
            if not context and mode != "masked" and no_exterior:
                # Cropped pair datasets have no surrounding pixels to ablate.
                output[arm], gains[arm] = output[name], gains[name]
                continue

            field = infer_field(model, photo, paper, edge, context=context)
            log_gain = calibrate_relative(
                project_field(field, xy, photo.shape[:2], valid.shape)
            )
            restored = render_field(raw, support, log_gain)
            output[arm] = restored.corrected
            gains[arm] = restored.requested_log_gain
            if context:
                output[arm + "-white"] = white_exposure(
                    raw, restored.corrected, support, log_gain
                ).corrected

                if glyphs:
                    verified, _ = refine_glyphs(raw, support, log_gain)
                    fitted = render_field(raw, support, verified)
                    output[f"{arm}-glyphs"] = fitted.corrected
                    gains[f"{arm}-glyphs"] = fitted.requested_log_gain

                if directional or verify_contrast:
                    add_crease(arm, restored.corrected, log_gain)

                if anchored:
                    fused = fuse_anchored(raw, support, log_gain, evidence=evidence)
                    for suffix, prior in fused.items():
                        fitted = render_field(raw, support, prior)
                        output[f"{arm}-{suffix}"] = fitted.corrected
                        gains[f"{arm}-{suffix}"] = fitted.requested_log_gain

                    if directional or verify_contrast:
                        name_fused = f"{arm}-anchored-spatial"
                        add_crease(
                            name_fused, output[name_fused], fused["anchored-spatial"]
                        )

                if refine:
                    variants = refine_envelope(
                        raw, support, log_gain, paper_evidence=evidence
                    )
                    for suffix, refined in variants.items():
                        fitted = render_field(raw, support, refined)
                        output[f"{arm}-{suffix}"] = fitted.corrected
                        gains[f"{arm}-{suffix}"] = fitted.requested_log_gain

                    detail = output[f"{arm}-detail"]
                    ridge = ridge_residual(detail, support)
                    fitted = render_field(
                        raw, support, variants["detail"] + ridge[..., None]
                    )
                    output[f"{arm}-ridge"] = fitted.corrected
                    gains[f"{arm}-ridge"] = fitted.requested_log_gain

    if consensus:
        if len(models) != 3 or not all(
            uses_context(mode) for _, _, mode in models.values()
        ):
            raise ValueError("Consensus requires three source-photo models")

        fields = np.stack([gains[name] for name in models])
        average = np.mean(fields, axis=0)
        median = np.median(fields, axis=0)
        ensemble = {"consensus-mean": average, "consensus-median": median}
        if anchored:
            ensemble["consensus-median-anchored-gated"] = fuse_anchored(
                raw, support, median, evidence=evidence
            )["anchored-gated"]

        for name, field in ensemble.items():
            fitted = render_field(raw, support, field)
            output[name], gains[name] = fitted.corrected, fitted.requested_log_gain

    return output, gains


def evaluate_image(
    photo,
    mask,
    xy,
    raw_shape,
    models,
    *,
    full_rectangle=False,
    refine=False,
    glyphs=False,
    directional=False,
    verify_contrast=False,
    anchored=False,
    consensus=False,
    paper_color=False,
):
    if full_rectangle:
        raw, valid = photo, np.ones(photo.shape[:2], dtype=bool)
        paper = valid
    else:
        raw, valid = render_raw(photo, xy, raw_shape)
        paper = projected_paper(np.uint8(mask) * 255, xy, raw_shape)

    classical, _ = regional_variants(raw, valid, paper)
    compared = {name: classical[name] for name in BASELINES} | relative_variants(
        raw, valid, paper, methods=("relative-rgb-gated",)
    )
    support = valid & paper
    learned, fields = restoration(
        photo,
        mask,
        raw,
        valid,
        support,
        xy,
        models,
        refine=refine,
        glyphs=glyphs,
        directional=directional,
        verify_contrast=verify_contrast,
        anchored=anchored,
        consensus=consensus,
    )
    if paper_color:
        priors = {
            name: field
            for name, field in fields.items()
            if name in models or name.endswith("-anchored-gated")
        }
        for name, fitted in paper_color_arms(raw, support, priors).items():
            learned[name] = fitted.corrected
            fields[name] = fitted.requested_log_gain

    for restored in learned.values():
        np.testing.assert_array_equal(restored[~support], raw[~support])

    return compared | learned, fields, valid, support


def measures(images, target, eligible, shadow=None, *, paper_color=False):
    reference = target[eligible]
    truth = srgb_to_linear(reference)
    out = {}
    measured = {}

    for name, image in images.items():
        raster = id(image)
        if raster in measured:
            out[name] = measured[raster]
            continue

        entry = score(images["raw"], image, target, eligible, shadow)
        estimate = srgb_to_linear(image[eligible])
        # For analysis only: give every arm the same scalar exposure oracle,
        # estimated on bright nonclipped pixels. Does not adjust published RGB.
        credible = (truth.mean(axis=-1) > 0.1) & (estimate.mean(axis=-1) > 0.035)
        if credible.any():
            gain = np.exp(
                np.median(
                    np.log(truth[credible].mean(axis=-1))
                    - np.log(estimate[credible].mean(axis=-1))
                )
            )
            aligned = linear_to_srgb(np.clip(estimate * gain, 0, 1))
            entry["exposure_aligned_mae"] = float(
                np.abs(aligned - target[eligible]).mean()
            )
            entry["exposure_aligned_gain"] = float(gain)
        else:
            entry["exposure_aligned_mae"] = entry["exposure_aligned_gain"] = None

        if paper_color:
            entry.update(
                paper_color_scores(image[eligible], reference, truth, estimate)
            )

        out[name] = entry
        measured[raster] = entry

    return out


def audit_crop(reference, candidate, eligible):
    """Pick one worst sustained error patch for all arms, not a single pixel."""
    height, width = eligible.shape
    side = max(1, round(min(height, width) * 0.22)) | 1
    error = np.abs(candidate - reference).mean(axis=-1).astype(np.float32)
    coverage = cv2.boxFilter(
        eligible.astype(np.float32), -1, (side, side), borderType=cv2.BORDER_CONSTANT
    )
    mass = cv2.boxFilter(
        error * eligible, -1, (side, side), borderType=cv2.BORDER_CONSTANT
    )
    priority = np.where(coverage >= 0.8, mass / np.maximum(coverage, 0.1), -1)
    y, x = np.unravel_index(np.argmax(priority), eligible.shape)
    if priority[y, x] < 0:
        y, x = height // 2, width // 2

    y0 = int(np.clip(y - side // 2, 0, max(0, height - side)))
    x0 = int(np.clip(x - side // 2, 0, max(0, width - side)))
    return np.s_[y0 : y0 + side, x0 : x0 + side]


def write_audit(args, case, outputs, reference, eligible, *, clean=False):
    if case not in args.audit_case:
        return

    directory = args.output / "inspection"
    directory.mkdir(exist_ok=True)
    arms = args.audit_arms
    missing = set(arms) - outputs.keys()
    if missing:
        raise ValueError(f"Unavailable audit arms: {', '.join(sorted(missing))}")

    region = audit_crop(reference, outputs[arms[0]], eligible)
    suffix = "clean" if clean else "shadowed"
    panels = [("Reference", reference), ("Raw", outputs["raw"])]
    panels.extend((name.removeprefix("learned-"), outputs[name]) for name in arms)
    comparison(directory / f"{case}-{suffix}.png", panels, width=240)
    comparison(
        directory / f"{case}-{suffix}-detail.png",
        [(label, image[region]) for label, image in panels],
        width=240,
    )


def archive_cases(args, models):
    records = []
    if args.split == "uvdoc":
        blank_hashes = json.loads((args.blank / "receipt.json").read_text())["sha256"]

    for row in archive_rows():
        if row["dataset"] != args.split:
            continue

        case = row["id"]
        if args.audit_only and case not in args.audit_case:
            continue

        photo = source_photo(row, args.warpdoc, args.uvdoc)
        xy, _ = read_map(row, "localized")
        shape = output_size(xy, 760)
        source_mask = cv2.imread(
            str(ARCHIVE / args.split / case / "paper-mask.png"), cv2.IMREAD_GRAYSCALE
        )
        if source_mask is None or source_mask.shape != photo.shape[:2]:
            raise ValueError(f"Wrong source mask for {case}")

        outputs, fields, valid, support = evaluate_image(
            photo,
            source_mask >= 128,
            xy,
            shape,
            models,
            refine=args.refine_envelope,
            glyphs=args.refine_glyphs,
            directional=args.refine_crease,
            verify_contrast=args.verify_crease_contrast,
            anchored=args.fuse_anchor,
            consensus=args.fuse_consensus,
            paper_color=args.paper_color,
        )
        record = {
            "case": case,
            "source_sha256": row["file_sha256"],
            "gain_p90": {
                k: float(np.percentile(v[support], 90)) if support.any() else None
                for k, v in fields.items()
            },
        }
        if args.split == "uvdoc":
            names = json.loads(
                (args.uvdoc / "metadata_sample" / f"{case}.json").read_text()
            )
            path = args.blank / (names["geom_name"] + ".png")
            if sha256(path) != blank_hashes[path.name]:
                raise ValueError(f"Unexpected blank reference: {path}")

            flat, blank_valid = render_raw(read_rgb(path), xy, shape)
            eligible = (
                valid
                & blank_valid
                & (flat.min(axis=-1) > 0.08)
                & (flat.max(axis=-1) < 0.995)
            )
            target = np.clip(0.97 * outputs["raw"] / np.maximum(flat, 0.08), 0, 1)
            record.update(
                scores=measures(
                    outputs, target, eligible, paper_color=args.paper_color
                ),
                scored_fraction=float(eligible.mean()),
            )
            write_audit(args, case, outputs, target, eligible)

        if case in {
            "00015",
            "00041",
            "fold-0000",
            "fold-0001",
            "rotate-0000",
            "rotate-0001",
        }:
            chosen = [
                "raw",
                "bounded-classical",
                "relative-rgb-gated",
                *[k for k in models if k in outputs],
            ]
            comparison(
                args.output / f"{case}.png",
                [("Photo", photo), *[(k, outputs[k]) for k in chosen]],
                width=235,
            )

        records.append(record)
        print(case, flush=True)

    return records


def paired_brighten_bound(raw, target, shadow):
    """An sRGB MAE lower bound for *any* pixelwise non-darkening renderer."""
    excess = np.maximum(raw - target, 0)
    return {
        "rgb_mae_floor": float(excess.mean()),
        "shadow_mae_floor": float(excess[shadow].mean()) if shadow.any() else None,
        "nonshadow_mae_floor": (
            float(excess[~shadow].mean()) if (~shadow).any() else None
        ),
        "rgb_over_0_025_fraction": float((excess.min(axis=-1) > 0.025).mean()),
    }


def paired_inputs(dataset, pairs, *, selected=None, partition="test", edge=760):
    """Read registered inputs from a pinned test or Kligler training split."""
    count, expected = EXTERNAL[dataset]
    if (dataset, partition) == ("Kligler", "train"):
        count = 272
    elif partition != "test":
        raise ValueError("Only the Kligler training partition is supported")

    path = pairs / (dataset.lower() + ".zip")
    if sha256(path) != expected:
        raise ValueError(f"Unexpected {dataset} archive")

    with ZipFile(path) as archive:
        roles = {}
        for role in ("input", "target", "mask"):
            names = [
                n
                for n in archive.namelist()
                if n.startswith(f"{dataset}/{partition}/{role}/")
                and not n.endswith("/")
            ]
            roles[role] = {Path(n).stem: n for n in names}
            if len(names) != count or len(roles[role]) != count:
                raise ValueError(f"Invalid {dataset}/{role} member list")

        if not all(roles["input"].keys() == group.keys() for group in roles.values()):
            raise ValueError("Missing paired reference")

        for case in sorted(roles["input"]):
            if selected is not None and case not in selected:
                continue

            raw, orientation = _read(archive, roles["input"][case], "RGB")
            target, target_orientation = _read(archive, roles["target"][case], "RGB")
            flags, flags_orientation = _read(archive, roles["mask"][case], "L")
            if (
                target.shape != raw.shape
                or flags.shape != raw.shape[:2]
                or len({orientation, target_orientation, flags_orientation}) != 1
            ):
                raise ValueError(f"Unregistered {dataset}/{case}")

            photo, target = _fit(raw, edge), _fit(target, edge)
            shadow = _fit(flags, edge, mask=True) >= 0.5
            yield case, photo, target, shadow


def paired(args, models):
    records = []
    selected = set(args.audit_case) if args.audit_only else None
    for case, photo, target, shadow in paired_inputs(
        args.split, args.pairs, selected=selected
    ):
        bound = paired_brighten_bound(photo, target, shadow)
        record = {"case": case, "constraints": {"brighten_only": bound}}
        if args.bounds_only:
            records.append(record)
            continue

        h, w = photo.shape[:2]
        mask = np.ones((h, w), dtype=bool)
        xy = np.float32([[[0, 0], [w - 1, 0]], [[0, h - 1], [w - 1, h - 1]]])
        options = {
            "full_rectangle": True,
            "refine": args.refine_envelope,
            "glyphs": args.refine_glyphs,
            "directional": args.refine_crease,
            "verify_contrast": args.verify_crease_contrast,
            "anchored": args.fuse_anchor,
            "consensus": args.fuse_consensus,
            "paper_color": args.paper_color,
        }
        images, _, _, _ = evaluate_image(photo, mask, xy, (h, w), models, **options)
        clean, _, _, _ = evaluate_image(target, mask, xy, (h, w), models, **options)

        write_audit(args, case, images, target, mask)
        write_audit(args, case, clean, target, mask, clean=True)
        record.update(
            scores=measures(images, target, mask, shadow, paper_color=args.paper_color),
            clean=measures(clean, target, mask, paper_color=args.paper_color),
        )
        records.append(record)
        print(case, flush=True)

    return records


def synthetic(args, models):
    fresh = args.split != "mixed-stress"
    surface = args.split == "surface-stress"
    records = []
    for kind in KINDS if fresh else PROFILES:
        for index in range(12):
            case = f"{kind}-{index:02d}"
            if args.audit_only and case not in args.audit_case:
                continue

            if fresh:
                photo, paper, known_gain, target, homography = intrinsic_scene(
                    index,
                    edge=256,
                    seed=173729 if surface else 108973,
                    kind=kind,
                    family="surface" if surface else "analytic",
                )
                u, v = np.meshgrid(np.linspace(4, 251, 17), np.linspace(4, 251, 23))
                points = np.float32(np.stack((u, v), -1))
                xy = cv2.perspectiveTransform(
                    points.reshape(-1, 1, 2), homography
                ).reshape(points.shape)
                shape = (256, 256)
            else:
                photo, target, paper, xy = scene(index, kind)
                shape = (382, 302)

            outputs, fields, valid, support = evaluate_image(
                photo,
                paper,
                xy,
                shape,
                models,
                refine=args.refine_envelope,
                glyphs=args.refine_glyphs,
                directional=args.refine_crease,
                verify_contrast=args.verify_crease_contrast,
                anchored=args.fuse_anchor,
                consensus=args.fuse_consensus,
                paper_color=args.paper_color,
            )
            flat, target_valid = render_raw(target, xy, shape)
            eligible = valid & support & target_valid
            record = {
                "case": case,
                "profile": kind,
                "scores": measures(
                    outputs, flat, eligible, paper_color=args.paper_color
                ),
            }
            write_audit(args, case, outputs, flat, eligible)
            if fresh:
                oracle = project_field(known_gain, xy, photo.shape[:2], shape)
                record["light_field"] = {
                    name: {
                        "log_mae": float(
                            np.abs(estimate[eligible] - oracle[eligible]).mean()
                        ),
                        "transmission_mae": float(
                            np.abs(
                                np.exp(-estimate[eligible]) - np.exp(-oracle[eligible])
                            ).mean()
                        ),
                    }
                    for name, estimate in fields.items()
                }

            records.append(record)
            if index in (1, 2) and kind in (
                "mixed-internal",
                "printed-band",
                "mixed",
                "crease",
                "cast",
            ):
                chosen = [
                    "raw",
                    "bounded-classical",
                    "relative-rgb-gated",
                    *[k for k in models if k in outputs],
                ]
                comparison(
                    args.output / f"{case}.png",
                    [
                        ("Photo", photo),
                        ("Reference", flat),
                        *[(k, outputs[k]) for k in chosen],
                        *(
                            [("Transmission (reference)", np.exp(-oracle))]
                            if fresh
                            else []
                        ),
                        *[(f"Light: {k}", np.exp(-fields[k])) for k in models],
                    ],
                    width=196,
                )

        print(kind, flush=True)

    return records


def summarize(rows, key):
    seen = [r[key] for r in rows if r.get(key)]
    if not seen:
        return {}

    result = {}
    for arm, metrics in seen[0].items():
        result[arm] = {}
        for metric in metrics:
            values = [row[arm][metric] for row in seen if row[arm][metric] is not None]
            result[arm][metric] = {
                "count": len(values),
                "mean": float(np.mean(values)) if values else None,
            }

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "split",
        choices=(
            "procedural",
            "surface-stress",
            "mixed-stress",
            "uvdoc",
            "warpdoc",
            *EXTERNAL,
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", nargs="+", type=Path, default=[])
    parser.add_argument(
        "--bounds-only",
        action="store_true",
        help="Measure the paired-reference brightening bound without running models",
    )
    parser.add_argument("--refine-envelope", action="store_true")
    parser.add_argument("--refine-glyphs", action="store_true")
    parser.add_argument("--refine-crease", action="store_true")
    parser.add_argument("--verify-crease-contrast", action="store_true")
    parser.add_argument("--fuse-anchor", action="store_true")
    parser.add_argument("--fuse-consensus", action="store_true")
    parser.add_argument("--paper-color", action="store_true")
    parser.add_argument(
        "--audit-case",
        action="append",
        default=[],
        help="Save local inspection images for a named case",
    )
    parser.add_argument(
        "--audit-arms",
        nargs="+",
        default=["bounded-classical"],
        help="Inspection arms; the first determines the common worst-error crop",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Skip cases not selected for inspection",
    )
    parser.add_argument(
        "--labels", nargs="+", help="One experiment label per weight file"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--uvdoc", type=Path, default=Path("data/raw-scan-benchmark"))
    parser.add_argument(
        "--blank", type=Path, default=Path("data/raw-v4-registered-blank")
    )
    parser.add_argument("--warpdoc", type=Path, default=Path("data/warpdoc-check-v2"))
    parser.add_argument(
        "--pairs", type=Path, default=Path("data/paired-shadow-research")
    )
    args = parser.parse_args()
    if args.audit_case and args.split == "warpdoc":
        parser.error("Audit crops require a registered RGB reference")

    if args.audit_only and not args.audit_case:
        parser.error("--audit-only requires selection with --audit-case")

    if args.bounds_only:
        if args.split not in EXTERNAL or args.weights or args.audit_case:
            parser.error("--bounds-only requires a paired split and no models or crops")
    elif not args.weights and not args.paper_color:
        parser.error("--weights is required for model evaluation")

    if not args.bounds_only and args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    labels = args.labels or [None] * len(args.weights)
    if len(labels) != len(args.weights) or any(
        label is not None and not re.fullmatch("[a-z0-9]+(?:-[a-z0-9]+)*", label)
        for label in labels
    ):
        parser.error(
            "Provide one lowercase alphanumeric, dash-separated label per weight file"
        )

    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    models = {}
    for path, label in zip(args.weights, labels, strict=True):
        loaded = load_intrinsic(path, args.device)
        name = "learned-" + (label or loaded[2])
        reserved = (
            "-ablated",
            "-white",
            "-envelope",
            "-detail",
            "-white-paper",
            "-ridge",
            "-glyphs",
            "-directional",
            "-directional-contrast",
            "-anchored-detail",
            "-anchored-spatial",
            "-anchored-budget",
            "-anchored-gated",
            "-paper-consistent",
            "-paper-neutral",
        )
        if name in models or name.endswith(reserved):
            raise ValueError(f"Repeated or reserved model variant: {name}")

        models[name] = loaded

    if args.split in ("uvdoc", "warpdoc"):
        records = archive_cases(args, models)
    elif args.split in EXTERNAL:
        records = paired(args, models)
    else:
        records = synthetic(args, models)

    missing_cases = set(args.audit_case) - {record["case"] for record in records}
    if missing_cases:
        raise ValueError(
            f"Unknown inspection cases: {', '.join(sorted(missing_cases))}"
        )

    profiles = sorted({r["profile"] for r in records if "profile" in r})
    write_json(
        args.output / "report.json",
        {
            "split": args.split,
            "weights": {str(path): sha256(path) for path in args.weights},
            "options": {
                "envelope": args.refine_envelope,
                "glyphs": args.refine_glyphs,
                "directional": args.refine_crease,
                "verify_contrast": args.verify_crease_contrast,
                "anchored": args.fuse_anchor,
                "consensus": args.fuse_consensus,
                "paper_color": args.paper_color,
                **({"bounds_only": True} if args.bounds_only else {}),
                **({"audit_only": sorted(args.audit_case)} if args.audit_only else {}),
            },
            "macro": summarize(records, "scores"),
            "clean": summarize(records, "clean"),
            "constraints": summarize(records, "constraints"),
            "light_field": summarize(records, "light_field"),
            "profiles": {
                p: summarize([r for r in records if r["profile"] == p], "scores")
                for p in profiles
            },
            "per_case": records,
        },
    )


if __name__ == "__main__":
    main()
