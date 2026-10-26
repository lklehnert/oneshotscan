"""Scan and sampling galleries copied from verified evaluation artifacts."""

import html
import json
from pathlib import Path
import re
import shutil

from PIL import Image

from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import file_hash, safe_path


COLUMNS = (
    ("input", "Original photo", "input.png"),
    ("roi", "ROI heatmap", "roi-heatmap.png"),
    ("queries", "Sampled query points", "sampled-queries.png"),
    ("scan", "Rectified scan", "restored.png"),
    ("illumination", "Raw illumination field", "photometric/illumination.png"),
    ("corrected", "Corrected scan", "photometric/corrected.png"),
)


def safe_identifier(identifier):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", identifier):
        raise ValueError("Gallery IDs must be plain filename components")

    return identifier


def gallery_rows(report_path, identifiers):
    report_path = Path(report_path)
    report = json.loads(report_path.read_text())
    records = {record["id"]: record for record in report["per_sample"]}

    if len(records) != len(report["per_sample"]):
        raise ValueError("Gallery reports must have unique capture IDs")

    identifiers = [safe_identifier(identifier) for identifier in identifiers]

    if len(identifiers) != len(set(identifiers)) or not identifiers:
        raise ValueError("Gallery IDs must be unique and nonempty")

    rows = []

    for identifier in identifiers:
        if identifier not in records:
            raise ValueError("Gallery ID is absent from the evaluation report")

        record = records[identifier]
        root = report_path.parent.resolve()
        directory = (root / "examples" / identifier).resolve()

        if not directory.is_relative_to(root) or not directory.is_dir():
            raise ValueError("Gallery examples must stay inside the evaluation root")
        files = {"input": safe_path(directory, "input.png")}

        if record["status"] == "ok":
            if not (
                record.get("source_pixel_replay_exact")
                and record.get("illumination_gain_replay_exact")
            ):
                raise ValueError(
                    "Gallery scans require verified source and gain replay"
                )

            files.update(
                {name: safe_path(directory, source) for name, _, source in COLUMNS}
            )
            files["lattice"] = safe_path(directory, "regularized-grid.png")
            sampling = json.loads(
                safe_path(directory, "sampling-visualization.json").read_text()
            )

            if (
                sampling.get("schema") != "oneshotscan-sampled-query-visualization-v1"
                or sampling.get("source_input_sha256") != file_hash(files["input"])
                or sampling.get("source_predictions_sha256")
                != file_hash(safe_path(directory, "predictions.npz"))
                or sampling.get("points_drawn", 0) < 1
            ):
                raise ValueError(
                    "Query overlays must match the saved input and predictions"
                )

            for name in ("queries", "roi", "lattice"):
                if sampling["output_sha256"].get(files[name].name) != file_hash(
                    files[name]
                ):
                    raise ValueError("Sampling visualization checksum mismatch")
        elif record["status"] != "rejected":
            raise ValueError("Unknown scan status in gallery report")

        images = {}

        for name, path in files.items():
            with Image.open(path) as image:
                image.verify()

            with Image.open(path) as image:
                images[name] = {
                    "source": str(path),
                    "sha256": file_hash(path),
                    "width": image.width,
                    "height": image.height,
                    "filename": identifier + "-" + name + ".png",
                }

        if record["status"] == "ok":
            source_size = (images["input"]["width"], images["input"]["height"])

            if any(
                (images[name]["width"], images[name]["height"]) != source_size
                for name in ("queries", "roi", "lattice")
            ):
                raise ValueError(
                    "Prediction overlays must preserve the source dimensions"
                )

            scan_size = (images["scan"]["width"], images["scan"]["height"])

            if any(
                (images[name]["width"], images[name]["height"]) != scan_size
                for name in ("illumination", "corrected")
            ):
                raise ValueError(
                    "Gallery scan, field and correction must share dimensions"
                )

        rows.append(
            {
                "id": identifier,
                "status": record["status"],
                "reason": record.get("reason"),
                "map_error_source_px": record.get("map_error_source_px"),
                "map_error_320eq_px": record.get("map_error_320eq_px"),
                "output_hw": record.get("output_hw"),
                "sampling_visualization": (
                    sampling if record["status"] == "ok" else None
                ),
                "files": images,
            }
        )

    return report, rows


def image_link(filename, label):
    filename = html.escape(filename, quote=True)
    label = html.escape(label, quote=True)
    return f'<a href="{filename}"><img src="{filename}" width="180" alt="{label}"></a>'


def export_gallery(report_path, output, identifiers):
    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Gallery export needs a fresh output directory")

    report, rows = gallery_rows(report_path, identifiers)
    output.mkdir(parents=True)
    lines = [
        "Each thumbnail links to its full-resolution PNG. The ROI heatmap is scaled",
        "by its per-photo maximum for display. Blue points are the actual stochastic",
        "ROI/uniform-mixture queries; orange points are additional boundary queries.",
        "The fitted regularization lattice is linked below the sampled points.",
        "The illumination column shows the predicted field before gain application.",
        "Rejected pages show the input and rejection reason, with no scan output.",
        "",
        "| " + " | ".join(label for _, label, _ in COLUMNS) + " |",
        "| " + " | ".join("---" for _ in COLUMNS) + " |",
    ]

    for row in rows:
        for details in row["files"].values():
            shutil.copyfile(details["source"], output / details["filename"])
            assert file_hash(output / details["filename"]) == details["sha256"]

        identifier = row["id"]
        clean = row["files"]["input"]["filename"]

        if row["status"] == "rejected":
            reason = html.escape(row["reason"] or "rejected")
            photo = image_link(clean, identifier + " input photograph")
            cells = [
                identifier + "<br>" + photo,
                "—",
                "—",
                "Rejected: " + reason,
                "—",
                "—",
            ]
        else:
            cells = [
                image_link(row["files"][name]["filename"], identifier + " " + label)
                for name, label, _ in COLUMNS
            ]
            cells[0] = identifier + "<br>" + cells[0]

        if row["status"] == "ok":
            lattice = html.escape(row["files"]["lattice"]["filename"], quote=True)
            cells[2] += f'<br><a href="{lattice}">Fitted lattice</a>'

        lines.append("| " + " | ".join(cells) + " |")

    (output / "gallery.md").write_text("\n".join(lines) + "\n")
    receipt = {
        "schema": "oneshotscan-photo-sampling-gallery-v3",
        "source_report": str(report_path),
        "source_report_sha256": file_hash(report_path),
        "protocol": report["protocol"],
        "requested_ids": list(identifiers),
        "image_resizing_applied": False,
        "rows": rows,
    }
    write_json(output / "gallery.json", receipt)
    return receipt
