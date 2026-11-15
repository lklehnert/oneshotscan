"""Published partial-archive integrity, explicit limits and all-five coverage."""

import hashlib
import json
from pathlib import Path
import re

import numpy as np

from oneshotscan.pipeline.raw_scan import check_grid


ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "docs/data/raw-scanner-v4/localization"


def test_published_export_matches_every_file_hash_and_declares_partial_scope():
    manifest = json.loads((EXPORT / "export-manifest.json").read_text())
    assert manifest["complete_export"]
    assert not manifest["complete_original_freeze_archive"]
    assert not manifest["visual_inspection_certified"]
    for relative, expected in manifest["files_sha256"].items():
        actual = hashlib.sha256((EXPORT / relative).read_bytes()).hexdigest()
        assert actual == expected, relative


def test_every_published_map_is_valid_and_only_two_framed_maps_change():
    receipt = json.loads((EXPORT / "freeze.json").read_text())
    assert receipt["complete"] and not receipt["references_opened"]
    assert len(receipt["per_sample"]) == 65
    changed = []
    for row in receipt["per_sample"]:
        maps = {}
        for name, method in row["methods"].items():
            if method["failure"] is not None:
                assert method["map_file"] is None
                continue

            with np.load(EXPORT / method["map_file"], allow_pickle=False) as saved:
                maps[name] = saved["xy"].copy()

            check_grid(maps[name])

        if not np.array_equal(maps["localized"], maps["framed"]):
            changed.append((row["dataset"], row["id"]))

    assert changed == [("warpdoc", "rotate-0000"), ("warpdoc", "rotate-0001")]


def test_all_five_gallery_cases_and_relative_asset_links_are_preserved():
    gallery = ROOT / "docs/examples/raw-scanner-v4/gallery.md"
    text = gallery.read_text()
    for case in (
        "fold-0001",
        "rotate-0000",
        "rotate-0001",
        "random-0000",
        "random-0001",
    ):
        assert f"## {case}" in text

    for target in re.findall(r"\]\(([^)]+)\)", text):
        if not target.startswith(("https://", "http://")):
            assert (
                (gallery.parent / target.split("#", 1)[0]).resolve().is_file()
            ), target

    assert "null gemeinsame SIFT" in text
    assert "kein neuer Falten-/Krümmungsfix" in text


def test_negative_control_exports_keep_all_scores_and_five_case_decisions():
    root = ROOT / "docs/data/raw-scanner-v4/controls"
    manifest = json.loads((root / "export-manifest.json").read_text())
    assert manifest["complete_export"]
    assert not manifest["complete_original_freeze_archives"]
    assert not manifest["visual_inspection_certified"]
    assert len(manifest["original_freeze_sha256"]) == 6
    for relative, expected in manifest["files_sha256"].items():
        assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == expected

    for name, expected in manifest["original_freeze_sha256"].items():
        receipt_path = root / name / "freeze.json"
        assert hashlib.sha256(receipt_path.read_bytes()).hexdigest() == expected
        receipt = json.loads(receipt_path.read_text())
        assert receipt["complete"] and not receipt["references_opened"]
        assert len(receipt["per_sample"]) == 65
        scores = json.loads((root / name / "scores/report.json").read_text())
        assert scores["freeze_sha256"] == expected
        assert len(scores["per_sample"]) == 65

    gallery = ROOT / "docs/examples/raw-scanner-v4/docgeonet.md"
    text = gallery.read_text()
    assert "Abgelehnt:" in text and "undefiniert" in text
    for case in (
        "fold-0001",
        "rotate-0000",
        "rotate-0001",
        "random-0000",
        "random-0001",
    ):
        assert f"## {case}" in text

    for target in re.findall(r"\]\(([^)]+)\)", text):
        assert (gallery.parent / target).resolve().is_file(), target
