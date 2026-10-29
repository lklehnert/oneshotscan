"""Stream geometry-label consistency checks without loading the RGB corpus."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from oneshotscan.data.rgb_data import file_hash, load_rgb_manifest, safe_path


def statistics(values):
    values = np.asarray(values, dtype=np.float64).ravel()

    if not values.size:
        return None

    if not np.isfinite(values).all():
        raise ValueError("Statistics require finite values")

    return {
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "maximum": float(values.max()),
    }


def inspect_labels(xy, xyz, material_uv, visible):
    """Measure inverse-label agreement at the recorded material-grid nodes.

    The UV residual is scored only where bilinear sampling has full support.
    Mapping it through the local label Jacobian gives a first-order source-frame
    diagnostic. It is neither a model prediction nor a native-capture score.
    """
    xy = np.asarray(xy, dtype=np.float32)
    xyz = np.asarray(xyz, dtype=np.float32)
    material_uv = np.asarray(material_uv, dtype=np.float32)
    visible = np.asarray(visible)

    if (
        xy.ndim != 3
        or xy.shape[-1] != 2
        or min(xy.shape[:2]) < 3
        or xyz.shape != (*xy.shape[:2], 3)
        or material_uv.ndim != 3
        or material_uv.shape[-1] != 2
        or min(material_uv.shape[:2]) < 3
        or visible.shape != material_uv.shape[:2]
        or visible.dtype != np.bool_
    ):
        raise ValueError("Geometry labels have incompatible shapes or support")

    if (
        not np.isfinite(xy).all()
        or not np.isfinite(xyz).all()
        or not np.isfinite(material_uv[visible]).all()
    ):
        raise ValueError("Supported geometry labels must be finite")

    # OpenCV interpolation matches the prepared data's source-pixel convention.
    map_x = xy[..., 0].copy()
    map_y = xy[..., 1].copy()
    sampled = cv2.remap(
        np.where(visible[..., None], material_uv, 0),
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    sampled_support = cv2.remap(
        visible.astype(np.float32),
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    supported = sampled_support >= 1 - 1e-6
    rows, columns = xy.shape[:2]
    u, v = np.meshgrid(np.linspace(0, 1, columns), np.linspace(0, 1, rows))
    expected = np.stack((u, v), axis=-1)
    residual = sampled - expected
    uv_error = np.linalg.norm(residual, axis=-1)

    derivative_u = np.gradient(xy, axis=1) * (columns - 1)
    derivative_v = np.gradient(xy, axis=0) * (rows - 1)
    source_delta = derivative_u * residual[..., :1] + derivative_v * residual[..., 1:]
    source_error = np.linalg.norm(source_delta, axis=-1)
    edge = np.zeros((rows, columns), dtype=bool)
    edge[[0, -1]] = True
    edge[:, [0, -1]] = True

    a = xy[:-1, :-1]
    b = xy[:-1, 1:]
    c = xy[1:, :-1]
    d = xy[1:, 1:]

    def cross(first, second):
        return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]

    triangle_area = np.concatenate(
        (cross(b - a, c - a).ravel(), cross(d - b, c - b).ravel())
    )
    nonzero = triangle_area[np.abs(triangle_area) > 1e-8]
    orientation = float(np.sign(np.median(nonzero))) if nonzero.size else 0.0
    invalid_triangles = triangle_area * orientation <= 1e-8
    tangents = np.cross(np.gradient(xyz, axis=1), np.gradient(xyz, axis=0))
    degenerate_normals = np.linalg.norm(tangents, axis=-1) <= 1e-12

    return {
        "grid_hw": [rows, columns],
        "cache_hw": list(material_uv.shape[:2]),
        "node_support_fraction": float(supported.mean()),
        "interior_support_fraction": float(supported[~edge].mean()),
        "edge_support_fraction": float(supported[edge].mean()),
        "invalid_triangle_fraction": float(invalid_triangles.mean()),
        "degenerate_normal_fraction": float(degenerate_normals.mean()),
        "supported_uv_error": statistics(uv_error[supported]),
        "supported_first_order_cache_px_error": statistics(source_error[supported]),
        "interior_first_order_cache_px_error": statistics(
            source_error[supported & ~edge]
        ),
    }


def audit(manifest, output):
    manifest = Path(manifest).resolve()
    output = Path(output)

    if output.exists():
        raise FileExistsError("Label audit output must be fresh")

    payload = load_rgb_manifest(manifest)
    records = []
    grouped = defaultdict(list)
    started = time.monotonic()
    cv2.setNumThreads(1)

    for entry in payload["samples"]:
        path = safe_path(manifest.parent, entry["path"])

        if file_hash(path) != entry["sha256"]:
            raise ValueError("Prepared geometry labels have changed")

        record = {
            "id": entry["id"],
            "source": entry["source_dataset"],
            "split": entry["split"],
            "sample_sha256": entry["sha256"],
        }

        try:
            with np.load(path, allow_pickle=False) as sample:
                record.update(
                    inspect_labels(
                        sample["xy"],
                        sample["xyz"],
                        sample["material_uv"],
                        sample["visible"],
                    )
                )

            record["status"] = "ok"
        except (KeyError, ValueError) as error:
            record.update(status="invalid", reason=str(error))

        records.append(record)
        grouped[f"{entry['source_dataset']}:{entry['split']}"].append(record)

    groups = {}
    fields = (
        "node_support_fraction",
        "interior_support_fraction",
        "edge_support_fraction",
        "invalid_triangle_fraction",
        "degenerate_normal_fraction",
    )

    for key, entries in sorted(grouped.items()):
        accepted = [entry for entry in entries if entry["status"] == "ok"]
        group = {
            "samples": len(entries),
            "invalid_samples": len(entries) - len(accepted),
            "per_capture_distributions": {
                field: statistics([entry[field] for entry in accepted])
                for field in fields
            },
        }

        for field in (
            "supported_uv_error",
            "supported_first_order_cache_px_error",
            "interior_first_order_cache_px_error",
        ):
            group["per_capture_distributions"][f"{field}_p95"] = statistics(
                [entry[field]["p95"] for entry in accepted if entry[field] is not None]
            )

        groups[key] = group

    report = {
        "schema": "oneshotscan-label-integrity-v1",
        "scope": "annotation consistency before composition or RGB inference",
        "qualifies_end_to_end_target": False,
        "metric_frame": "prepared cache pixels; Jacobian conversion is first order",
        "support_policy": "full bilinear support; unsupported nodes counted separately",
        "aggregation": "equal capture distributions; no pooled model error",
        "manifest": str(manifest),
        "manifest_sha256": file_hash(manifest),
        "implementation_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "samples": len(records),
        "groups": groups,
        "records": records,
        "duration_seconds": time.monotonic() - started,
    }
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    report = audit(**vars(arguments))
    print(
        json.dumps({"samples": report["samples"], "groups": report["groups"]}, indent=2)
    )


if __name__ == "__main__":
    main()
