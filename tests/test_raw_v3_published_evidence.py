"""Verify the published numerical bundle without weights, network or training data."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1] / "docs/data/raw-scanner-v3"
KINDS = ("learning", "residual", "robust", "projective")


def assert_distribution(values, recorded):
    values = np.asarray(values)
    assert values.size == recorded["count"]
    if not values.size:
        assert all(recorded[key] is None for key in ("median", "p95", "maximum"))
        return

    for actual, key in (
        (np.median(values), "median"),
        (np.quantile(values, 0.95), "p95"),
        (np.max(values), "maximum"),
    ):
        assert actual == pytest.approx(recorded[key], abs=1e-10, rel=0)


def test_published_manifest_hashes_scope_and_no_weights_or_corpora():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    assert manifest["schema"] == "oneshotscan-v3-research-evidence-v1"
    assert manifest["bytes"] < 128 * 1024**2
    total = 0
    for relative, record in manifest["files"].items():
        path = ROOT / relative
        assert path.resolve().is_relative_to(ROOT.resolve())
        assert path.suffix in {".npz", ".json", ".md", ".png", ".log"}
        assert not {"img", "grid2d", "models"}.intersection(
            path.relative_to(ROOT).parts
        )
        data = path.read_bytes()
        assert len(data) == record["bytes"]
        assert hashlib.sha256(data).hexdigest() == record["sha256"]
        total += len(data)

    assert total == manifest["bytes"]


@pytest.mark.parametrize("kind", KINDS)
def test_published_all65_scores_reproduce_without_chart_search(kind):
    directory = ROOT / kind
    freeze_path = directory / "freeze.json"
    freeze = json.loads(freeze_path.read_text())
    report_path = directory / "scores/report.json"
    report = json.loads(report_path.read_text())
    audit = json.loads((directory / "audit.json").read_text())
    assert freeze["complete"] and not freeze["references_opened"]
    assert len(freeze["per_sample"]) == len(report["per_sample"]) == 65
    assert audit["complete"] and audit["captures"] == 65
    assert (
        audit["freeze_sha256"] == hashlib.sha256(freeze_path.read_bytes()).hexdigest()
    )
    assert (
        audit["scores_sha256"] == hashlib.sha256(report_path.read_bytes()).hexdigest()
    )
    assert not audit["visual_inspection_certified"]

    pooled = {}
    for row in report["per_sample"]:
        with np.load(
            directory / "scores" / f"{row['dataset']}-{row['id']}.npz",
            allow_pickle=False,
        ) as arrays:
            for name, metric in row["methods"].items():
                key = name + "_errors_diagonal" if row["dataset"] == "warpdoc" else name
                values = arrays[key]
                assert_distribution(values, metric)
                if row["dataset"] != "warpdoc":
                    pooled.setdefault((row["dataset"], name), []).append(values.ravel())

    for (dataset, name), values in pooled.items():
        assert_distribution(
            np.concatenate(values), report["pooled_dense"][dataset][name]
        )
