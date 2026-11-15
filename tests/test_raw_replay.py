"""Weights-free replay must detect provenance, RGB and support-mask tampering."""

import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from oneshotscan.data.io import read_rgb
from oneshotscan.pipeline.raw_scan import render_raw, save_raw_scan, source_digest


SCRIPT = Path(__file__).parents[1] / "scripts" / "verify_raw_replay.py"
SPEC = importlib.util.spec_from_file_location("raw_replay_script", SCRIPT)
REPLAY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPLAY)


def saved_example(tmp_path, alignment="endpoints"):
    source = tmp_path / "photo.png"
    rgb = np.random.default_rng(71).integers(0, 256, (22, 34, 3), dtype=np.uint8)
    Image.fromarray(rgb).save(source)
    photo = read_rgb(source)
    x, y = np.meshgrid(np.linspace(2, 31, 7), np.linspace(1, 20, 9))
    xy = np.stack([x, y], axis=-1)
    image, valid = render_raw(photo, xy, (40, 52), alignment=alignment)
    directory = tmp_path / "scan"
    save_raw_scan(
        directory,
        {
            "xy": xy,
            "image": image,
            "valid": valid,
            "diagnostics": {
                "source_sha256": source_digest(photo),
                "source_hw": photo.shape[:2],
                "output_hw": [40, 52],
                "grid_alignment": alignment,
            },
        },
    )
    return source, directory


@pytest.mark.parametrize("alignment", ["endpoints", "opencv"])
def test_persisted_replay_is_exact_without_weights(tmp_path, alignment):
    source, directory = saved_example(tmp_path, alignment)
    report = REPLAY.verify(source, directory)
    assert report["png_replay_exact"]
    assert report["photo_bounds_mask_replay_exact"]
    assert report["grid_alignment"] == alignment


@pytest.mark.parametrize("target", ["photo.png", "scan.png", "valid.png"])
def test_replay_detects_modified_source_output_or_mask(tmp_path, target):
    source, directory = saved_example(tmp_path)
    path = source if target == "photo.png" else directory / target
    image = np.asarray(Image.open(path)).copy()
    image.flat[0] ^= 255
    Image.fromarray(image).save(path)
    with pytest.raises(ValueError):
        REPLAY.verify(source, directory)
