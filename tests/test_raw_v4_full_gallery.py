import json

import numpy as np
from PIL import Image
import pytest

from research.raw_v4_methods.intrinsic import render_field
from scripts import export_raw_v4_gallery as gallery


@pytest.mark.parametrize("source_models", [False, True])
def test_case_export_keeps_raw_and_unsupported_pixels(
    tmp_path, monkeypatch, source_models
):
    photo = np.full((44, 60, 3), 130, dtype=np.uint8)
    photo[:, 30:] = (190, 165, 150)
    source = tmp_path / "photo.png"
    Image.fromarray(photo).save(source)

    archive = tmp_path / "archive"
    case = archive / "native" / "example"
    saved = case / "localized"
    saved.mkdir(parents=True)

    paper = np.full(photo.shape[:2], 255, dtype=np.uint8)
    paper[:, :4] = 0
    Image.fromarray(paper).save(case / "paper-mask.png")
    Image.fromarray(photo).save(saved / "scan.png")
    Image.fromarray(np.full(photo.shape[:2], 255, dtype=np.uint8)).save(
        saved / "valid.png"
    )

    grid = np.float32([[[0, 0], [59, 0]], [[0, 43], [59, 43]]])
    np.savez_compressed(saved / "backward-map.npz", xy=grid)
    monkeypatch.setattr(gallery, "ARCHIVE", archive)
    monkeypatch.setattr(
        gallery, "read_map", lambda row, arm: (grid, np.array([44, 60]))
    )

    row = {
        "dataset": "native",
        "id": "example",
        "file_sha256": gallery.digest(source),
        "source_hw": [44, 60],
        "methods": {
            "localized": {
                "failure": None,
                "map_file": "native/example/localized/backward-map.npz",
                "diagnostics": {"localization_rescue_used": False},
            },
        },
    }
    models = None
    if source_models:
        models = {name: None for name in ("paired", "equivariance-gated")}

        def predict(config, original, source_mask, xy, raw, support):
            assert config is models
            np.testing.assert_array_equal(gallery.encoded(original), photo)
            np.testing.assert_array_equal(source_mask, paper > 0)
            field = render_field(raw, support, np.full_like(raw, 0.35))
            return dict.fromkeys(config, field)

        monkeypatch.setattr(gallery, "learned_fields", predict)

    target = tmp_path / "gallery"
    record = gallery.export_case(row, source, target, lossless=True, models=models)

    assert record["archived_pixels_verified"]
    assert json.loads(json.dumps(record))["canvas_hw"] == [44, 60]
    with Image.open(target / record["preview"]) as preview:
        assert preview.format == "JPEG"

    full = target / "full" / "native" / "example"
    assert (full / "backward-map.npz").read_bytes() == (
        saved / "backward-map.npz"
    ).read_bytes()
    with (
        Image.open(full / "scan.png") as raw,
        Image.open(full / "lighting-support.png") as mask,
    ):
        np.testing.assert_array_equal(raw, photo)
        np.testing.assert_array_equal(mask, paper)

    for name in record["lighting_rgb8_sha256"]:
        with Image.open(full / f"{name}.png") as light:
            pixels = np.asarray(light)
            np.testing.assert_array_equal(pixels[paper == 0], photo[paper == 0])
            assert gallery.pixel_digest(pixels) == record["lighting_rgb8_sha256"][name]

    if source_models:
        with np.load(full / "equivariance-gated-illumination.npz") as field:
            support = field["support"]
            np.testing.assert_array_equal(support, paper > 0)
            np.testing.assert_array_equal(field["applied_transmission"][~support], 1)
            np.testing.assert_allclose(
                field["requested_transmission"][support], np.exp(-0.35), atol=1e-6
            )

        with Image.open(full / "transmission.png") as field:
            expected = np.broadcast_to((255, 0, 255), (np.count_nonzero(paper == 0), 3))
            np.testing.assert_array_equal(np.asarray(field)[paper == 0], expected)

        assert record["changed_rgb8_fraction"]["equivariance-gated"] > 0
    else:
        assert record["changed_rgb8_fraction"]["classical"] > 0

    row["file_sha256"] = "unexpected"
    with pytest.raises(ValueError, match="Photo hash"):
        gallery.export_case(row, source, tmp_path / "wrong")


def test_chapter_distinguishes_archive_failure_from_missing_preview(tmp_path):
    rows = [
        {"id": "failed", "preview": None, "failures": {"localized": "folded map"}},
        {
            "id": "rescued",
            "preview": "ok.jpg",
            "localized_rescue": True,
            "failures": {"balanced": "folded map"},
        },
    ]
    gallery.write_chapter(tmp_path, ("cases.md", "Test", rows))
    chapter = (tmp_path / "cases.md").read_text()

    assert "**Kein V4-Ergebnis:** folded map" in chapter
    assert "V4-Lokalisierungsrettung aktiv" in chapter
    assert "Historischer Vergleich `balanced` abgelehnt" in chapter
    assert chapter.count("(ok.jpg)") == 2
