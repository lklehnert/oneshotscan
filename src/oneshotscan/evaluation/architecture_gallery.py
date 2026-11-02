"""Compare three fixed native inputs across geometric model configurations."""

import hashlib
import html
import json
from pathlib import Path
import shutil

from PIL import Image

from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import file_hash, safe_path
from oneshotscan.evaluation.gallery import safe_identifier


RGB_SCANNER_SCHEMA = "oneshotscan-rgb-scanner-native-evaluation-v1"


def image_details(path, filename, expected_hw):
    with Image.open(path) as image:
        image.verify()

    with Image.open(path) as image:
        rgb = image.convert("RGB")
        height_width = [rgb.height, rgb.width]
        pixel_hash = hashlib.sha256(rgb.tobytes()).hexdigest()

    if height_width != list(expected_hw):
        raise ValueError("Comparison images must match recorded native dimensions")

    return {
        "source": str(path),
        "filename": filename,
        "sha256": file_hash(path),
        "rgb_pixel_sha256": pixel_hash,
        "hw": height_width,
    }


def rgb_diagnostic_images(directory, key, identifier, record):
    source_roles = (
        "sampled-points",
        "constraint-cue-density",
        "source-sampling-density",
        "predicted-page-mask",
    )
    output_roles = ("corrected", "illumination")
    files = {}

    for role in (*source_roles, *output_roles):
        expected_hw = (
            record["input_hw"] if role in source_roles else record["output_hw"]
        )
        files[role] = image_details(
            safe_path(directory, role + ".png"),
            key + "-" + identifier + "-" + role + ".png",
            expected_hw,
        )

    raw_path = safe_path(directory, "geometry.npz")
    raw_illumination = {
        "source": str(raw_path),
        "sha256": file_hash(raw_path),
        "array": "illumination",
        "scope": "external raw array; illumination PNG is clipped for display",
    }
    return files, raw_illumination


def read_architecture(row, identifiers):
    key = safe_identifier(row["key"])
    prepared = {"key": key, "label": row["label"], "cases": {}}

    if row.get("report") is None:
        if row.get("state") != "in-progress":
            raise ValueError("Unavailable architectures need an explicit run state")

        prepared["state"] = "in-progress"
        return prepared

    path = Path(row["report"])
    report = json.loads(path.read_text())
    protocol = report["protocol"]
    rgb_scanner_format = protocol.get("schema") == RGB_SCANNER_SCHEMA or (
        protocol.get("schema") is None
        and protocol.get("input_contract") == ["ordinary unmarked RGB photograph"]
    )
    fresh_format = rgb_scanner_format or protocol.get("schema") in {
        "oneshotscan-heuristic-ribbon-native-v1",
        "oneshotscan-fresh-method-native-evaluation-v1",
    }
    camera_field = (
        "camera_intrinsics_supplied" if fresh_format else "camera_intrinsics_used"
    )
    illumination_field = (
        "illumination_applied_before_geometry_scoring"
        if fresh_format
        else "illumination_applied"
    )

    if (
        protocol.get("composition_frame") != "native-capture"
        or protocol.get("ground_truth_in_scanner_inputs") is not False
        or protocol.get(camera_field) is not False
        or protocol.get(illumination_field) is not False
    ):
        raise ValueError("Comparison requires native photo-only geometry reports")

    records = {record["id"]: record for record in report["per_sample"]}

    if len(records) != len(report["per_sample"]):
        raise ValueError("Comparison reports need unique capture IDs")

    prepared.update(
        state="completed",
        report=str(path),
        report_sha256=file_hash(path),
        protocol=protocol,
    )

    for identifier in identifiers:
        if identifier not in records:
            raise ValueError("Every architecture must report every comparison capture")

        record = records[identifier]
        status = record["status"]
        case = {"status": status, "reason": record.get("reason"), "files": {}}

        if status not in {"ok", "rejected"}:
            raise ValueError("Unknown architecture comparison capture status")

        if status == "ok" or fresh_format:
            root = path.parent.resolve()
            directory = (root / "examples" / identifier).resolve()

            if not directory.is_relative_to(root) or not directory.is_dir():
                raise ValueError(
                    "Comparison examples must stay inside their report root"
                )

            case["files"]["input"] = image_details(
                safe_path(directory, "input.png"),
                identifier + "-input.png",
                record["input_hw"],
            )

        if status == "ok":
            if record.get("source_pixel_replay_exact") is not True:
                raise ValueError("Comparison outputs require exact source-pixel replay")

            scan_path = "scan.png" if fresh_format else "scan/restored.png"
            case["files"]["scan"] = image_details(
                safe_path(directory, scan_path),
                key + "-" + identifier + "-scan.png",
                record["output_hw"],
            )

            if rgb_scanner_format:
                diagnostics, raw_illumination = rgb_diagnostic_images(
                    directory, key, identifier, record
                )
                case["files"].update(diagnostics)
                case["raw_illumination"] = raw_illumination

        prepared["cases"][identifier] = case

    return prepared


def cell_text(value):
    return html.escape(str(value), quote=True).replace("|", "&#124;").replace("\n", " ")


def image_cell(details, label, prefix):
    filename = details["filename"]
    path = str(Path(prefix) / filename) if prefix else filename
    path, label = cell_text(path), cell_text(label)
    return f'<a href="{path}"><img src="{path}" width="240" ' f'alt="{label}"></a>'


def comparison_table(receipt, *, prefix=""):
    cases = receipt["cases"]
    identifiers = [case["id"] for case in cases]
    headers = [
        cell_text(case["id"]) + "<br>" + cell_text(case["description"])
        for case in cases
    ]
    lines = [
        "| Architecture | " + " | ".join(headers) + " |",
        "| --- | --- | --- | --- |",
        "| Raw input | "
        + " | ".join(
            image_cell(receipt["inputs"][identifier], identifier + " raw input", prefix)
            for identifier in identifiers
        )
        + " |",
    ]

    for row in receipt["architectures"]:
        cells = [cell_text(row["label"])]

        for identifier in identifiers:
            if row["state"] == "in-progress":
                cells.append("Native evaluation pending")
                continue

            case = row["cases"][identifier]

            if case["status"] == "rejected":
                cells.append(
                    "Rejected: " + cell_text(case["reason"] or "invalid geometry")
                )
                continue

            cells.append(
                image_cell(
                    case["files"]["scan"],
                    row["label"] + ": " + identifier + " rectified scan",
                    prefix,
                )
            )

        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def export_architecture_gallery(specification, output, *, max_bytes=128 * 1024**2):
    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Architecture gallery needs a fresh output directory")

    cases = specification["cases"]
    identifiers = [safe_identifier(case["id"]) for case in cases]
    keys = [safe_identifier(row["key"]) for row in specification["architectures"]]

    if len(identifiers) != 3 or len(set(identifiers)) != 3:
        raise ValueError("Architecture comparison requires three distinct captures")

    if not keys or len(keys) != len(set(keys)):
        raise ValueError("Architecture comparison requires unique architecture keys")

    rows = [
        read_architecture(row, identifiers) for row in specification["architectures"]
    ]
    inputs = {}
    files = []

    for row in rows:
        for identifier, case in row["cases"].items():
            candidate = case["files"].get("input")
            existing = inputs.get(identifier)

            if candidate is not None:
                if existing is not None and (
                    candidate["rgb_pixel_sha256"] != existing["rgb_pixel_sha256"]
                    or candidate["hw"] != existing["hw"]
                ):
                    raise ValueError(
                        "Architectures must receive identical input pixels"
                    )

                inputs.setdefault(identifier, candidate)

            if case["status"] == "ok":
                files.extend(
                    details
                    for role, details in case["files"].items()
                    if role != "input"
                )

    if set(inputs) != set(identifiers):
        raise ValueError("Each comparison capture needs a verified raw input image")

    files.extend(inputs.values())
    total_bytes = sum(Path(details["source"]).stat().st_size for details in files)

    if total_bytes > max_bytes:
        raise ValueError("Architecture comparison exceeds its image storage limit")

    receipt = {
        "schema": "oneshotscan-architecture-visual-comparison-v1",
        "scope": "three fixed development captures; full-set accuracy reported separately",
        "image_resizing_applied": False,
        "illumination_applied": False,
        "cases": cases,
        "inputs": inputs,
        "architectures": rows,
        "image_bytes": total_bytes,
    }
    output.mkdir(parents=True)

    for details in files:
        destination = output / details["filename"]
        shutil.copyfile(details["source"], destination)

        if file_hash(destination) != details["sha256"]:
            raise OSError("Architecture gallery image changed during copying")

    write_json(output / "gallery.json", receipt)
    (output / "gallery.md").write_text(comparison_table(receipt))
    return receipt
