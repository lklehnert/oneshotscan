"""Compare complete synthetic pipelines and score raw-v4 real-photo replays."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.evaluation.paired_geometry import affine_gauge_errors, invert_grid
from oneshotscan.pipeline.raw_scan import output_size, render_raw
from research.raw_v4_followup.light import GATED_ARM, lighting_variants, projected_paper
from research.raw_v4_methods.chroma import CHROMA_ARMS, chroma_fields
from research.raw_v4_methods.inference import (
    GEOMETRY_ARMS,
    apply_log_gain,
    compose,
    load_models,
    predict_geometry,
    predict_log_gain,
)
from research.raw_v4_methods.synthetic import (
    ANALYSIS_HW,
    PROFILES,
    illuminate,
    render_correction,
    residual,
    synthesize_geometry,
)
from scripts.compare_raw_v3_learning import dense_errors
from scripts.evaluate_raw_v4_interior import (
    ARCHIVE,
    archive_rows,
    distribution,
    read_map,
    warp_photo,
)
from scripts.evaluate_raw_v4_lighting import comparison, metric

LIGHT_ARMS = (
    "raw",
    "classical",
    "neutral-smoothed",
    GATED_ARM,
    *CHROMA_ARMS,
    "learned-neutral",
    "learned-rgb",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def corrected_images(model, image, valid, paper=None):
    classical = lighting_variants(image, valid, paper)
    result = {name: variant.image for name, variant in classical.items()}
    support = valid if paper is None else valid & paper
    neutral = classical["neutral-smoothed"]
    for name, field in chroma_fields(image, neutral.gain, neutral.paper_seed).items():
        result[name] = apply_log_gain(image, support, field)

    log_gain = predict_log_gain(model, image, support)
    result["learned-neutral"] = apply_log_gain(image, support, log_gain, neutral=True)
    result["learned-rgb"] = apply_log_gain(image, support, log_gain)
    return {name: result[name] for name in LIGHT_ARMS}


def target_path(data, case):
    category, number = case.rsplit("-", 1)
    return data / "digital" / category / f"{number}.jpg"


def synthetic(models, rows, data, output):
    records = []
    for index, row in enumerate(rows):
        case = row["id"]
        path = target_path(data, case)
        src = read_rgb(path)
        target = np.clip(
            cv2.resize(src, ANALYSIS_HW[::-1], interpolation=cv2.INTER_AREA), 0, 1
        )
        valid = np.ones(ANALYSIS_HW, dtype=bool)
        for p, profile in enumerate(PROFILES):
            rng = np.random.default_rng(85037 + index * len(PROFILES) + p)
            truth = residual(rng, profile)
            warped = synthesize_geometry(target, truth)
            observed, _ = illuminate(rng, warped, profile)
            predictions = {
                "v4": np.zeros_like(truth),
                **predict_geometry(models[0], observed),
            }
            arms, geometry_scores = {}, {}
            for geom, delta in predictions.items():
                # Identity in this trial represents the already-rectified v4 chart.
                corrected = (
                    observed if geom == "v4" else render_correction(observed, delta)
                )
                images = corrected_images(models[1], corrected, valid)
                error = np.linalg.norm(delta - truth, axis=-1)
                geometry_scores[geom] = {
                    **distribution(error.ravel()),
                    "mean": float(error.mean()),
                }
                for light, image in images.items():
                    arms[f"{geom}/{light}"] = metric(image, target, corrected, valid)

                if (case, profile, geom) in {
                    ("fold-0001", "ridge-penumbra", "learned-consensus-half"),
                    ("random-0000", "shear-cast", "learned-consensus-half"),
                }:
                    comparison(
                        output / f"synthetic-{case}.png",
                        [
                            ("Clean reference", target),
                            ("Observed", observed),
                            ("Geometry only", corrected),
                            ("Geometry + classical", images["classical"]),
                            ("Geometry + learned", images["learned-rgb"]),
                        ],
                        width=225,
                    )

            records.append(
                {
                    "case": case,
                    "profile": profile,
                    "target_sha256": sha256(path),
                    "geometry": geometry_scores,
                    "arms": arms,
                }
            )

    summary = {}
    for profile in PROFILES:
        cases = [r for r in records if r["profile"] == profile]
        mean_errors = {
            arm: float(np.mean([r["geometry"][arm]["mean"] for r in cases]))
            for arm in GEOMETRY_ARMS
        }
        means = {}
        for arm in cases[0]["arms"]:
            panel = [case["arms"][arm] for case in cases]
            means[arm] = {}
            for key in panel[0]:
                values = [p[key] for p in panel if p[key] is not None]
                means[arm][key] = float(np.mean(values)) if values else None

        summary[profile] = {"geometry_mean_uv": mean_errors, "arms": means}

    return {"by_profile": summary, "per_case": records}


def source_photo(row, warp_data, uvdoc_data):
    if row["dataset"] == "warpdoc":
        return warp_photo(warp_data, row)

    path = uvdoc_data / "img" / f"{row['id']}.png"
    if sha256(path) != row["file_sha256"]:
        raise ValueError(f"UVDoc input hash mismatch: {path}")

    return read_rgb(path)


def freeze_real(model, rows, args):
    """Predict and hash maps before the evaluator opens test coordinates."""
    dest = args.output / "predictions"
    dest.mkdir(exist_ok=False)
    manifest = []
    for row in rows:
        photo = source_photo(row, args.warp_data, args.uvdoc_data)
        anchor, _ = read_map(row, "localized")
        analysis, _ = render_raw(photo, anchor, ANALYSIS_HW)
        fields, decisions = {"v4": anchor}, {}
        for name, delta in predict_geometry(model, analysis).items():
            fields[name], decisions[name] = compose(anchor, delta, row["source_hw"])

        path = dest / f"{row['dataset']}-{row['id']}.npz"
        np.savez_compressed(path, **fields)
        manifest.append(
            {
                "dataset": row["dataset"],
                "case": row["id"],
                "map_sha256": sha256(path),
                "source_sha256": row["file_sha256"],
                "rejection": decisions,
            }
        )

    write_json(
        args.output / "predictions.json", {"references_opened": False, "rows": manifest}
    )
    return manifest


def real_cases(models, rows, args):
    predictions = freeze_real(models[0], rows, args)
    geometry_rows, light_rows = [], []
    pooled = {kind: {arm: [] for arm in GEOMETRY_ARMS} for kind in ("warpdoc", "uvdoc")}
    named_examples = {"fold-0001", "rotate-0000", "random-0000", "00041"}
    for row, prediction in zip(rows, predictions, strict=True):
        kind, case = row["dataset"], row["id"]
        path = args.output / "predictions" / f"{kind}-{case}.npz"
        if sha256(path) != prediction["map_sha256"]:
            raise ValueError(f"Frozen prediction changed: {case}")

        with np.load(path, allow_pickle=False) as saved:
            fields = {name: saved[name] for name in GEOMETRY_ARMS}

        with np.load(
            ARCHIVE / "scores" / f"{kind}-{case}.npz", allow_pickle=False
        ) as target:
            scores = {}
            if kind == "warpdoc":
                ref_shape = read_rgb(target_path(args.warp_data, case)).shape[:2]
                for arm, geometry in fields.items():
                    uv, valid = invert_grid(geometry, target["source_xy"])
                    error, queries, calibration = affine_gauge_errors(
                        uv, valid, target["reference_xy"], ref_shape
                    )
                    np.testing.assert_array_equal(queries, target["evaluation_indices"])
                    np.testing.assert_array_equal(
                        calibration, target["calibration_indices"]
                    )
                    if arm == "v4":
                        np.testing.assert_allclose(
                            error,
                            target["localized_errors_diagonal"],
                            atol=1e-10,
                            rtol=0,
                        )
                        np.testing.assert_array_equal(
                            valid, target["localized_supported"]
                        )

                    pooled[kind][arm].append(error)
                    scores[arm] = {
                        **distribution(error),
                        "match_support": float(valid.mean()) if len(valid) else None,
                    }

            else:
                for arm, geometry in fields.items():
                    error = dense_errors(
                        geometry, "endpoints", target["reference"], row["source_hw"]
                    )
                    if arm == "v4":
                        np.testing.assert_allclose(
                            error, target["localized"], atol=1e-8, rtol=0
                        )

                    pooled[kind][arm].append(error.ravel())
                    scores[arm] = distribution(error.ravel())

        geometry_rows.append(
            {
                "dataset": kind,
                "case": case,
                "scores": scores,
                "rejections": prediction["rejection"],
            }
        )
        if kind == "uvdoc" and args.blank_data is None and case not in named_examples:
            continue

        photo = source_photo(row, args.warp_data, args.uvdoc_data)
        shape = output_size(fields["v4"], long_edge=760)
        raw, valid = render_raw(photo, fields["v4"], shape)
        mask_path = ARCHIVE / kind / case / "paper-mask.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != photo.shape[:2]:
            raise ValueError(f"Unexpected paper mask in {case}")

        paper = projected_paper(mask, fields["v4"], shape)
        images = corrected_images(models[1], raw, valid, paper)
        for arm, image in images.items():
            np.testing.assert_array_equal(
                image[~(paper & valid)], raw[~(paper & valid)]
            )

        if kind == "uvdoc" and args.blank_data is not None:
            # The UVDoc benchmark was composed in encoded RGB, not linear light.
            meta_path = args.uvdoc_data / "metadata_sample" / f"{case}.json"
            blank_name = json.loads(meta_path.read_text())["geom_name"] + ".png"
            blank_file = args.blank_data / blank_name
            registered, support = render_raw(read_rgb(blank_file), fields["v4"], shape)
            eligible = (
                valid
                & support
                & (registered.min(axis=-1) > 0.08)
                & (registered.max(axis=-1) < 0.995)
            )
            reference = np.clip(0.97 * raw / np.maximum(registered, 0.08), 0, 1)
            if not eligible.any():
                light_rows.append(
                    {
                        "case": case,
                        "scored_fraction": 0,
                        "blank_sha256": sha256(blank_file),
                        "scores": {},
                    }
                )
            else:
                result = {
                    arm: metric(image, reference, raw, eligible)
                    for arm, image in images.items()
                }
                light_rows.append(
                    {
                        "case": case,
                        "scored_fraction": float(eligible.mean()),
                        "blank_sha256": sha256(blank_file),
                        "scores": result,
                    }
                )

        if case in named_examples:
            combined, combined_valid = render_raw(
                photo, fields["learned-consensus-half"], shape
            )
            combined_paper = projected_paper(
                mask, fields["learned-consensus-half"], shape
            )
            learned = corrected_images(
                models[1], combined, combined_valid, combined_paper
            )["learned-rgb"]
            comparison(
                args.output / f"real-{case}.png",
                [
                    ("Photo", photo),
                    ("Raw v4", raw),
                    ("v4 + neutral gate", images[GATED_ARM]),
                    ("v4 + learned RGB", images["learned-rgb"]),
                    ("Learned geometry + RGB", learned),
                ],
                width=255,
            )

    aggregate = {
        kind: {
            arm: distribution(np.concatenate(errors)) for arm, errors in arms.items()
        }
        for kind, arms in pooled.items()
    }
    return {
        "geometry_pooled": aggregate,
        "geometry_per_case": geometry_rows,
        "uvdoc_registered_lighting": light_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--light", type=Path, required=True)
    parser.add_argument("--warp-data", type=Path, default=Path("data/warpdoc-check-v2"))
    parser.add_argument(
        "--uvdoc-data", type=Path, default=Path("data/raw-scan-benchmark")
    )
    parser.add_argument("--blank-data", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    if args.device == "cpu":
        # Guest CPUs may not expose AVX; use native convolutions in this scorer.
        torch.backends.mkldnn.enabled = False

    args.output.mkdir(parents=True, exist_ok=False)
    models = load_models(args.geometry, args.light, args.device)
    rows = archive_rows()
    measures = real_cases(models, [r for r in rows if r["dataset"] != "native"], args)
    measure_synthetic = synthetic(
        models,
        [r for r in rows if r["dataset"] == "warpdoc"],
        args.warp_data,
        args.output,
    )
    write_json(
        args.output / "report.json",
        {
            "checkpoint_sha256": {
                "geometry": sha256(args.geometry),
                "light": sha256(args.light),
            },
            "archive_freeze_sha256": sha256(ARCHIVE / "freeze.json"),
            "new_prediction_sha256": sha256(args.output / "predictions.json"),
            "evaluation_sources_sha256": {
                p: sha256(p)
                for p in (
                    __file__,
                    "research/raw_v4_methods/inference.py",
                    "research/raw_v4_methods/chroma.py",
                    "docs/raw-v4-methods-protocol.md",
                    "docs/raw-v4-chroma-protocol.md",
                )
            },
            "synthetic": measure_synthetic,
            "real": measures,
            "native_exclusion": "Original high-resolution native RGB not included in this replay",
        },
    )
    print(
        "Scored synthetic combinations and the frozen real-photo proposals", flush=True
    )


if __name__ == "__main__":
    main()
