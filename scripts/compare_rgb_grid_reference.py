"""Compare RGB grid predictions on identical development photographs."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.aspect.model import load_aspect_checkpoint, predict_aspect
from oneshotscan.boundary.model import load_boundary_checkpoint, predict_boundary
from oneshotscan.geometry.calibration import uvdoc_intrinsics
from oneshotscan.geometry.compact_grid import CompactGridPredictor, GRID_HW
from oneshotscan.geometry.compact_grid_training import canonical_labels
from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import INPUT_HW, RGBPages
from oneshotscan.geometry.rgb_grid import RGBGridPredictor


FAILURE_ERROR_PX = 320.0


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resize_grid(grid, output_hw=GRID_HW):
    """Resample an explicitly HWC page-coordinate array, including landscape grids."""
    grid = np.asarray(grid)

    if (
        grid.ndim != 3
        or grid.shape[-1] != 2
        or min(grid.shape[:2]) < 2
        or not np.isfinite(grid).all()
    ):
        raise ValueError("Grid scoring requires a finite HxWx2 coordinate array")

    tensor = torch.from_numpy(grid.astype(np.float32).transpose(2, 0, 1).copy())[None]
    resized = F.interpolate(tensor, size=output_hw, mode="bilinear", align_corners=True)
    return resized[0].numpy().transpose(1, 2, 0)


def distribution(values):
    values = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(values)) if values.size else None,
        "p95": float(np.quantile(values, 0.95)) if values.size else None,
        "maximum": float(values.max()) if values.size else None,
        "recall_3px": float(np.mean(values <= 3)) if values.size else None,
    }


def infer_grids(image, camera, boundary_model, aspect_model, predictors, *, device):
    """Only RGB, calibration and earlier model predictions reach the grid models."""
    boundary = predict_boundary(boundary_model, image)
    aspect = predict_aspect(aspect_model, boundary, camera)
    predictions, timings, failures = {}, {}, {}

    for name, predictor in predictors.items():
        if device == "cuda":
            torch.cuda.synchronize()

        started = time.perf_counter()

        try:
            prediction = predictor.predict(image, boundary, aspect["width_over_height"])
            predictions[name] = prediction["xy"]
        except ValueError as error:
            failures[name] = str(error)

        if device == "cuda":
            torch.cuda.synchronize()

        timings[name] = 1000 * (time.perf_counter() - started)

    return predictions, timings, failures, aspect


def compare(
    manifest,
    camera_metadata,
    boundary,
    aspect,
    compact,
    larger,
    reference,
    output,
    *,
    device="cpu",
):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Reference comparison requires a fresh output directory")

    if device not in {"cpu", "cuda"}:
        raise ValueError("Reference comparison device must be cpu or cuda")

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA comparison requested but unavailable")

    pages = RGBPages(manifest, "validation")
    boundary_model, _ = load_boundary_checkpoint(boundary)
    aspect_model, _ = load_aspect_checkpoint(aspect)
    boundary_model.to(device).eval()
    aspect_model.to(device).eval()
    predictors = {
        "selected256": CompactGridPredictor(compact, device=device),
        "control320": CompactGridPredictor(larger, device=device),
        "published_reference": RGBGridPredictor(reference, device=device),
    }
    assets = {
        "boundary": boundary,
        "aspect": aspect,
        "selected256": compact,
        "control320": larger,
        "published_reference": reference,
    }
    protocol = {
        "schema": "oneshotscan-rgb-reference-comparison-v1",
        "role": "development error attribution; no production model changes",
        "reference_training_overlap": (
            "Published UVDoc weights may have trained on these geometries. "
            "Their scores are a diagnostic reference, not independent holdout evidence."
        ),
        "reference_mobile_candidate": False,
        "manifest_sha256": sha256(manifest),
        "model_sha256": {name: sha256(path) for name, path in assets.items()},
        "input_contract": ["unmarked RGB", "camera intrinsics"],
        "shared_front_end": "same predicted boundary and aspect for all three grids",
        "ground_truth_in_inference": False,
        "compositions": "unchanged deterministic RGBPages validation draws",
        "score_grid_hw": list(GRID_HW),
        "metric_frame": "320-square composed input pixels",
        "failed_capture_error_px": FAILURE_ERROR_PX,
        "device": device,
        "timing_scope": "one grid prediction including preparation and device transfer",
        "mobile_latency_measured": False,
        "source_sha256": {
            str(path): sha256(path)
            for path in (
                Path(__file__),
                Path("src/oneshotscan/geometry/rgb_grid.py"),
                Path("src/oneshotscan/geometry/compact_grid.py"),
                Path("src/oneshotscan/data/rgb_data.py"),
                Path("src/oneshotscan/geometry/calibration.py"),
            )
        },
    }
    output.mkdir(parents=True)
    (output / "predictions").mkdir()
    write_json(output / "protocol.json", protocol)
    records = []
    errors = {name: [] for name in predictors}
    durations = {name: [] for name in predictors}

    for index, entry in enumerate(pages.entries):
        if entry["source_dataset"] != "uvdoc-raw":
            raise ValueError("This calibrated comparison adapter requires UVDoc")

        metadata_path = camera_metadata / (entry["id"] + ".json")
        camera = uvdoc_intrinsics(json.loads(metadata_path.read_text()), INPUT_HW)
        image, _, annotation, camera = pages.composition(index, intrinsics=camera)
        record = {"id": entry["id"], "camera_metadata_sha256": sha256(metadata_path)}

        try:
            grids, timings, failures, predicted_aspect = infer_grids(
                image, camera, boundary_model, aspect_model, predictors, device=device
            )
            record["predicted_aspect"] = predicted_aspect["width_over_height"]
        except ValueError as error:
            grids, timings = {}, {}
            failures = {name: "front end: " + str(error) for name in predictors}

        # canonical_labels returns HWC coordinates. Check that contract explicitly
        # before converting to NCHW for interpolation; labels only score outputs.
        truth, _ = canonical_labels(annotation, pages.samples[index]["xyz"])
        expected = resize_grid(truth)
        cached = {"expected_scoring_only": expected}
        measured = {}

        for name in predictors:
            if name in grids:
                predicted = resize_grid(grids[name])
                error = np.linalg.norm(predicted - expected, axis=-1)
                cached[name] = predicted
                measured[name] = {"status": "ok", **distribution(error)}
            else:
                error = np.full(GRID_HW, FAILURE_ERROR_PX)
                measured[name] = {"status": "rejected", "reason": failures[name]}

            errors[name].extend(error.ravel().tolist())

            if name in timings:
                durations[name].append(timings[name])
                measured[name]["grid_prediction_ms"] = timings[name]

        np.savez_compressed(output / "predictions" / (entry["id"] + ".npz"), **cached)
        record["models"] = measured
        records.append(record)
        write_json(output / "records.json", records)
        print(json.dumps(record), flush=True)

    summary = {}

    for name in predictors:
        measured = [record["models"][name] for record in records]
        summary[name] = {
            "captures": len(measured),
            "rejected": sum(item["status"] != "ok" for item in measured),
            "all_capture_grid_error_px": distribution(errors[name]),
            "prediction_median_ms": (
                float(np.median(durations[name])) if durations[name] else None
            ),
            "prediction_p95_ms": (
                float(np.quantile(durations[name], 0.95)) if durations[name] else None
            ),
        }

    if protocol["model_sha256"] != {
        name: sha256(path) for name, path in assets.items()
    }:
        raise AssertionError("A comparison model changed during inference")

    write_json(
        output / "report.json",
        {
            "protocol": protocol,
            "summary": summary,
            "per_sample": records,
        },
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    for argument in (
        "manifest",
        "camera-metadata",
        "boundary",
        "aspect",
        "compact",
        "larger",
        "reference",
        "output",
    ):
        parser.add_argument("--" + argument, type=Path, required=True)

    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    arguments = vars(parser.parse_args())
    torch.set_num_threads(2)
    cv2.setNumThreads(2)

    if arguments["device"] == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.6)

    print(json.dumps(compare(**arguments), indent=2))


if __name__ == "__main__":
    main()
