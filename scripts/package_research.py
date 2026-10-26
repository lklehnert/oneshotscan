"""Package frozen models and evidence, excluding original dataset media."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import zipfile

from oneshotscan.markers.benchmark_assets import file_sha256, verify_benchmark_freeze


def archive_name(name):
    candidate = PurePosixPath(name)

    if (
        not name
        or "\\" in name
        or candidate.is_absolute()
        or ".." in candidate.parts
        or name.startswith("data/")
    ):
        raise ValueError(f"Unsafe or dataset-bearing archive path: {name}")

    return name


def contained_file(path, allowed_root):
    root = Path(allowed_root).resolve(strict=True)
    candidate = Path(path).resolve(strict=True)

    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise ValueError(f"Archive source escapes its allowed root: {path}")

    return candidate


def add_file(files, name, path, allowed_root):
    name = archive_name(name)
    candidate = contained_file(path, allowed_root)

    if name in files and files[name] != candidate:
        raise ValueError(f"Archive destination collision: {name}")

    files[name] = candidate


def exclusive_binary_file(path):
    """Create a new final component without following even a dangling symlink."""
    path = Path(path)

    if path.name in {"", ".", ".."}:
        raise ValueError("Output must have a plain non-dot filename")

    parent = path.parent.resolve(strict=True)
    directory = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW

    try:
        descriptor = os.open(path.name, flags, 0o600, dir_fd=directory)
    finally:
        os.close(directory)

    return os.fdopen(descriptor, "wb")


def sanitized_ocr_report(path):
    """Remove transcripts from a packaged copy, preserving numerical evidence."""
    source = Path(path).read_bytes()
    report = json.loads(source)
    records = report.get("per_sample")

    if not isinstance(records, list):
        raise ValueError("OCR packaging requires a per-sample report")

    for record in records:
        if not isinstance(record, dict) or not isinstance(
            record.get("hypothesis"), str
        ):
            raise ValueError("Unexpected OCR hypothesis schema")

        del record["hypothesis"]

    # An evaluator schema change must not silently introduce another transcript.
    transcript_keys = {
        "hypothesis",
        "annotation_reference_text",
        "digital_reference_text",
        "reference_text",
        "transcript",
        "text",
    }

    def check_structure(value):
        if isinstance(value, dict):
            if transcript_keys.intersection(value):
                raise ValueError("Unexpected OCR transcript field")

            for child in value.values():
                check_structure(child)
        elif isinstance(value, list):
            for child in value:
                check_structure(child)

    check_structure(report)
    payload = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
    derivation = {
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "transform": "remove per_sample[*].hypothesis; preserve all other fields",
        "removed_hypotheses": len(records),
        "original_source_modified": False,
    }
    return payload, derivation


def package(root, wheel, output):
    requested = Path(output)

    if requested.name in {"", ".", ".."} or requested.suffix != ".zip":
        raise ValueError("Archive output needs a plain non-dot .zip filename")

    project = Path.cwd().resolve(strict=True)
    artifacts = (project / "artifacts").resolve(strict=True)
    root = Path(root).resolve(strict=True)
    wheel = contained_file(wheel, artifacts)
    parent = requested.parent.resolve(strict=True)

    if not root.is_relative_to(artifacts) or not parent.is_relative_to(artifacts):
        raise ValueError("Research freeze and output must remain in project artifacts")

    output = parent / requested.name
    receipt_path = output.with_suffix(".json")

    if os.path.lexists(output) or os.path.lexists(receipt_path):
        raise FileExistsError(
            "Research packaging needs fresh archive and receipt paths"
        )

    freeze_path = contained_file(root / "freeze.json", root)
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    files = {}
    add_file(files, "freeze/freeze.json", freeze_path, root)

    # Validate names and resolved source containment before any asset read.
    for name in freeze["assets"]:
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("Freeze asset names must be plain filenames")

        add_file(files, "freeze/" + name, root / name, root)

    for name in ("benchmark-lock.json", "benchmark-index.json"):
        contained_file(root / name, root)

    verify_benchmark_freeze(
        freeze_path, root / "benchmark-lock.json", root / "benchmark-index.json"
    )
    validation_path = contained_file(root / "wheel-validation.json", root)
    validation = json.loads(validation_path.read_text(encoding="utf-8"))

    if (
        validation["wheel_sha256"] != file_sha256(wheel)
        or validation["frozen_python_modules_verified"]
        != len(freeze["project_source_sha256"])
        or not validation["all_output_png_bytes_match_checkout_cli"]
    ):
        raise ValueError("Wheel lacks frozen-source/output parity qualification")

    for path in root.glob("*.json"):
        add_file(files, "freeze/" + path.name, path, root)

    report_directories = (
        "heldout-detection-float",
        "heldout-detection-int8",
        "heldout-restoration-float",
        "heldout-restoration-int8",
        "heldout-text",
        "cli-benchmark-00000",
    )

    for directory in report_directories:
        for path in (root / directory).glob("*.json"):
            add_file(files, "freeze/" + path.relative_to(root).as_posix(), path, root)

    docs = project / "docs"

    for path in docs.glob("*.md"):
        add_file(files, path.relative_to(project).as_posix(), path, docs)

    for name in ("quality-results.json", "smoke-results.json"):
        add_file(files, "docs/" + name, docs / name, docs)

    add_file(files, "README.md", project / "README.md", project)
    add_file(
        files,
        "shaders/bilinear_grid.frag",
        project / "shaders/bilinear_grid.frag",
        project / "shaders",
    )
    helpers = (
        "collect_quality_results.py",
        "profile_hybrid.py",
        "prepare_frozen_ocr_cache.py",
        "package_research.py",
    )

    for name in helpers:
        add_file(
            files, "scripts/" + name, project / "scripts" / name, project / "scripts"
        )

    for name in ("test_ocr_cache_paths.py", "test_research_package.py"):
        add_file(files, "tests/" + name, project / "tests" / name, project / "tests")

    add_file(files, "wheels/" + wheel.name, wheel, artifacts)
    ocr_name = "freeze/heldout-text/text-report.json"
    payload, derivation = sanitized_ocr_report(files[ocr_name])
    payloads = {ocr_name: payload}
    file_metadata = {}

    for name, path in sorted(files.items()):
        if name in payloads:
            data = payloads[name]
            file_metadata[name] = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
        else:
            file_metadata[name] = {
                "sha256": file_sha256(path),
                "bytes": path.stat().st_size,
            }

    manifest = {
        "schema": "flatscan-local-research-package-v2",
        "freeze_sha256": file_sha256(freeze_path),
        "source_tree_unchanged_since_test_freeze": True,
        "files": file_metadata,
        "derived_copies": {ocr_name: derivation},
        "excludes": [
            "original dataset images and textures",
            "raw captures",
            "OCR images and transcripts",
            "credentials and environment files",
        ],
        "scope": "local research artifacts; not an Android release or dataset redistribution",
    }

    with exclusive_binary_file(output) as destination:
        with zipfile.ZipFile(
            destination, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            archive.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")

            for name, path in sorted(files.items()):
                if name in payloads:
                    archive.writestr(name, payloads[name])
                else:
                    archive.write(path, name)

    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("Research archive CRC validation failed")

        for name, expected in manifest["files"].items():
            actual = hashlib.sha256(archive.read(name)).hexdigest()

            if actual != expected["sha256"]:
                raise ValueError(f"Packaged file differs: {name}")

    receipt = {
        "archive": str(output.relative_to(project)),
        "sha256": file_sha256(output),
        "bytes": output.stat().st_size,
        "files": len(files) + 1,
        "freeze_sha256": manifest["freeze_sha256"],
        "crc_and_all_file_hashes_verified": True,
        "uploaded_or_published": False,
    }

    with exclusive_binary_file(receipt_path) as destination:
        destination.write((json.dumps(receipt, indent=2) + "\n").encode("utf-8"))

    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--wheel", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    print(
        json.dumps(package(arguments.root, arguments.wheel, arguments.output), indent=2)
    )


if __name__ == "__main__":
    main()
