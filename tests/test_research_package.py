import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/package_research.py"
SPEC = importlib.util.spec_from_file_location("research_package", SCRIPT)
PACKAGER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PACKAGER)


def test_unsafe_archive_names_are_rejected_before_source_access():
    for name in (
        "",
        "../outside",
        "/absolute",
        "freeze/../outside",
        r"freeze\..\x",
        "data/raw.png",
    ):
        with pytest.raises(ValueError, match="archive path"):
            PACKAGER.add_file({}, name, "nonexistent-source", "nonexistent-root")


def test_resolved_source_symlink_cannot_escape_allowed_root(tmp_path):
    allowed = tmp_path / "artifacts"
    allowed.mkdir()
    external = tmp_path / "outside-numerical-fixture"
    external.write_bytes(b"must not be read into archive")
    link = allowed / "opaque.bin"
    link.symlink_to(external)

    with pytest.raises(ValueError, match="escapes"):
        PACKAGER.add_file({}, "freeze/opaque.bin", link, allowed)

    assert external.read_bytes() == b"must not be read into archive"


def test_exclusive_creation_preserves_files_and_rejects_dangling_symlinks(tmp_path):
    original = tmp_path / "exists.zip"
    original.write_bytes(b"keep existing bytes")

    with pytest.raises(FileExistsError):
        PACKAGER.exclusive_binary_file(original)

    target = tmp_path / "must-not-be-created"
    dangling = tmp_path / "dangling.zip"
    dangling.symlink_to(target)

    with pytest.raises(FileExistsError):
        PACKAGER.exclusive_binary_file(dangling)

    assert original.read_bytes() == b"keep existing bytes"
    assert not target.exists()
    assert dangling.is_symlink()

    created = tmp_path / "new.zip"

    with PACKAGER.exclusive_binary_file(created) as stream:
        stream.write(b"numerical fixture")

    assert created.read_bytes() == b"numerical fixture"


def test_dot_outputs_are_rejected_before_any_freeze_or_wheel_access(tmp_path):
    for path in (Path("."), Path(".."), tmp_path / "..", tmp_path / "not-a-zip"):
        with pytest.raises(ValueError, match="filename"):
            PACKAGER.package("nonexistent-root", "nonexistent-wheel", path)

    with pytest.raises(ValueError, match="filename"):
        PACKAGER.exclusive_binary_file(Path(".."))


def test_valid_sources_are_added_but_destination_collisions_fail(tmp_path):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text("numerical source one")
    second.write_text("numerical source two")
    files = {}
    PACKAGER.add_file(files, "freeze/report.json", first, tmp_path)
    PACKAGER.add_file(files, "freeze/report.json", first, tmp_path)

    assert files == {"freeze/report.json": first.resolve()}

    with pytest.raises(ValueError, match="collision"):
        PACKAGER.add_file(files, "freeze/report.json", second, tmp_path)


def test_packaged_ocr_copy_preserves_metrics_and_rejects_unknown_text_schema(tmp_path):
    path = tmp_path / "report.json"
    report = {
        "summary": {"graph": {"pooled_error": 0.25}},
        "per_sample": [
            {
                "id": "00000",
                "hypothesis": "numerical transcript-removal fixture",
                "annotation": {"edit_distance": 2, "reference_codepoints": 8},
            }
        ],
    }
    source = json.dumps(report).encode("utf-8")
    path.write_bytes(source)
    payload, derivation = PACKAGER.sanitized_ocr_report(path)
    expected = json.loads(source)
    del expected["per_sample"][0]["hypothesis"]

    assert json.loads(payload) == expected
    assert path.read_bytes() == source
    assert derivation["source_sha256"] == hashlib.sha256(source).hexdigest()
    assert derivation["removed_hypotheses"] == 1
    assert not derivation["original_source_modified"]

    report["unexpected"] = {"reference_text": "must not enter a package"}
    path.write_text(json.dumps(report))

    with pytest.raises(ValueError, match="transcript field"):
        PACKAGER.sanitized_ocr_report(path)

    report["per_sample"][0]["hypothesis"] = 42
    path.write_text(json.dumps(report))

    with pytest.raises(ValueError, match="hypothesis schema"):
        PACKAGER.sanitized_ocr_report(path)


def test_archive_omits_transcripts_and_hashes_the_derived_copy(tmp_path, monkeypatch):
    # Inert files exercise packaging; no detector is loaded or trained here.
    project = tmp_path / "project"
    root = project / "artifacts/freeze"
    root.mkdir(parents=True)
    wheel = project / "artifacts/numerical.whl"
    wheel.write_bytes(b"opaque wheel hash fixture")
    freeze = {"assets": {}, "project_source_sha256": {}}
    (root / "freeze.json").write_text(json.dumps(freeze))

    for name in ("benchmark-lock.json", "benchmark-index.json"):
        (root / name).write_text("{}")

    validation = {
        "wheel_sha256": PACKAGER.file_sha256(wheel),
        "frozen_python_modules_verified": 0,
        "all_output_png_bytes_match_checkout_cli": True,
    }
    (root / "wheel-validation.json").write_text(json.dumps(validation))
    report_path = root / "heldout-text/text-report.json"
    report_path.parent.mkdir()
    transcript = "OCR-TRANSCRIPT-MUST-NOT-BE-PACKAGED-紙"
    report_path.write_text(
        json.dumps(
            {
                "summary": {"score": 0.25},
                "per_sample": [{"id": "00000", "hypothesis": transcript}],
            },
            ensure_ascii=False,
        )
    )
    original = report_path.read_bytes()
    fixture_paths = (
        "docs/quality-results.json",
        "docs/smoke-results.json",
        "README.md",
        "shaders/bilinear_grid.frag",
        "scripts/collect_quality_results.py",
        "scripts/profile_hybrid.py",
        "scripts/prepare_frozen_ocr_cache.py",
        "scripts/package_research.py",
        "tests/test_ocr_cache_paths.py",
        "tests/test_research_package.py",
    )

    for name in fixture_paths:
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("inert packaging fixture")

    monkeypatch.chdir(project)
    monkeypatch.setattr(PACKAGER, "verify_benchmark_freeze", lambda *args: freeze)
    output = project / "artifacts/package.zip"
    receipt = PACKAGER.package(root, wheel, output)
    name = "freeze/heldout-text/text-report.json"

    with zipfile.ZipFile(output) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        sanitized = archive.read(name)

        for entry in archive.namelist():
            assert transcript.encode("utf-8") not in archive.read(entry)

    assert "hypothesis" not in json.loads(sanitized)["per_sample"][0]
    assert manifest["files"][name]["sha256"] == hashlib.sha256(sanitized).hexdigest()
    assert manifest["files"][name]["bytes"] == len(sanitized)
    assert (
        manifest["derived_copies"][name]["source_sha256"]
        == hashlib.sha256(original).hexdigest()
    )
    assert report_path.read_bytes() == original
    assert receipt["crc_and_all_file_hashes_verified"]
    assert not receipt["uploaded_or_published"]
