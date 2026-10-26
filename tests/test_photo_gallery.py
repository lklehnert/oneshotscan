import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from oneshotscan.data.io import write_json, write_rgb
from oneshotscan.data.rgb_data import file_hash
from oneshotscan.evaluation.gallery import COLUMNS, export_gallery


def example_report(tmp_path):
    root = tmp_path / "evaluation"
    good = root / "examples/good"
    rejected = root / "examples/folded"
    source = np.full((37, 53, 3), 0.6, dtype=np.float32)
    scan = np.full((29, 19, 3), 0.7, dtype=np.float32)
    write_rgb(good / "input.png", source)
    write_rgb(rejected / "input.png", source)

    for name, _, relative in COLUMNS:
        if name in {"scan", "illumination", "corrected"}:
            write_rgb(good / relative, scan)

    from oneshotscan.evaluation.visuals import save_query_visualizations

    boundary = np.array([[3, 3], [49, 3], [49, 33], [3, 33]], dtype=float)
    queries = np.array([[13.4, 10.2], [35.8, 21.1], [3, 17]])
    row, column = np.meshgrid(
        np.linspace(3, 33, 5), np.linspace(3, 49, 7), indexing="ij"
    )
    heatmap = np.zeros(source.shape[:2], np.float32)
    heatmap[3:34, 3:50] = 1
    np.savez_compressed(
        good / "predictions.npz",
        boundary_xy=boundary,
        image_query_xy=queries,
        predicted_paper_uv=queries / [52, 36],
        grid_xy=np.stack((column, row), -1),
        roi_heatmap_photo=heatmap,
    )
    save_query_visualizations(good, sampling={"boundary_queries": 1})

    report = {
        "protocol": {"purpose": "gallery file-contract fixture"},
        "per_sample": [
            {
                "id": "good",
                "status": "ok",
                "source_pixel_replay_exact": True,
                "illumination_gain_replay_exact": True,
                "map_error_source_px": {"median": 2.5, "p95": 7.1},
                "output_hw": [29, 19],
            },
            {"id": "folded", "status": "rejected", "reason": "Folded <boundary>"},
        ],
    }
    write_json(root / "report.json", report)
    return root / "report.json", report


def test_gallery_copies_native_pixels_and_keeps_rejected_page_visible(tmp_path):
    source, _ = example_report(tmp_path)
    output = tmp_path / "gallery"
    receipt = export_gallery(source, output, ["good", "folded"])
    assert not receipt["image_resizing_applied"]
    assert receipt["source_report_sha256"] == file_hash(source)
    assert [row["status"] for row in receipt["rows"]] == ["ok", "rejected"]

    for row in receipt["rows"]:
        for details in row["files"].values():
            image = output / details["filename"]
            assert image.read_bytes() == Path(details["source"]).read_bytes()

            with Image.open(image) as pixels:
                assert pixels.size == (details["width"], details["height"])

    assert not (output / "folded-scan.png").exists()
    markup = (output / "gallery.md").read_text()
    assert (
        "| Original photo | ROI heatmap | Sampled query points | Rectified scan | "
        "Raw illumination field | Corrected scan |"
    ) in markup
    assert "good-roi.png" in markup
    assert "good-queries.png" in markup
    assert "good-lattice.png" in markup
    assert "Fitted lattice" in markup
    assert receipt["rows"][0]["sampling_visualization"]["points_drawn"] == 3
    assert "Folded &lt;boundary&gt;" in markup
    assert "good-input.png" in markup
    assert "good-illumination.png" in markup
    json.dumps(receipt, allow_nan=False)

    with pytest.raises(FileExistsError):
        export_gallery(source, output, ["good"])


@pytest.mark.parametrize(
    "kind", ["replay", "dimensions", "missing", "duplicate", "sampling", "queries"]
)
def test_gallery_refuses_unverified_or_inconsistent_scan_before_output(tmp_path, kind):
    source, report = example_report(tmp_path)

    if kind == "replay":
        report["per_sample"][0]["illumination_gain_replay_exact"] = False
    elif kind == "dimensions":
        write_rgb(
            source.parent / "examples/good/photometric/illumination.png",
            np.ones((3, 5, 3)),
        )
    elif kind == "missing":
        (source.parent / "examples/good/restored.png").unlink()
    elif kind == "sampling":
        path = source.parent / "examples/good/sampling-visualization.json"
        value = json.loads(path.read_text())
        value["source_predictions_sha256"] = "mismatch"
        write_json(path, value)
    elif kind == "queries":
        write_rgb(
            source.parent / "examples/good/sampled-queries.png", np.ones((37, 53, 3))
        )
    else:
        report["per_sample"].append(report["per_sample"][0].copy())

    write_json(source, report)
    output = tmp_path / "gallery"

    with pytest.raises((ValueError, FileNotFoundError)):
        export_gallery(source, output, ["good"])

    assert not output.exists()


@pytest.mark.parametrize(
    "identifiers", [["../outside"], ["good", "good"], ["absent"], []]
)
def test_gallery_ids_cannot_escape_or_silently_select_other_rows(tmp_path, identifiers):
    source, _ = example_report(tmp_path)
    output = tmp_path / "gallery"

    with pytest.raises(ValueError):
        export_gallery(source, output, identifiers)

    assert not output.exists()


def test_gallery_rejects_symlink_to_input_outside_evaluation(tmp_path):
    source, _ = example_report(tmp_path)
    original = source.parent / "examples/good/input.png"
    moved = tmp_path / "unrelated.png"
    moved.write_bytes(original.read_bytes())
    original.unlink()
    original.symlink_to(moved)

    with pytest.raises(ValueError):
        export_gallery(source, tmp_path / "gallery", ["good"])
