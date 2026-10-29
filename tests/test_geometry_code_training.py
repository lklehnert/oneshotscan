"""Checkpoint and configuration controls for new geometry-code training."""

import numpy as np
import pytest
import torch

from oneshotscan.geometry import geometry_code_training as training
from oneshotscan.geometry.geometry_codes import GeometryCodeAutoencoder


def test_atomic_checkpoint_save_is_readable_and_preserves_interrupted_temporary(
    tmp_path,
):
    path = tmp_path / "latest.pt"
    payload = {"step": 7, "model": {"weight": torch.arange(4)}}
    training._atomic_torch_save(path, payload)
    recovered = torch.load(path, weights_only=True)
    assert recovered["step"] == 7
    torch.testing.assert_close(recovered["model"]["weight"], payload["model"]["weight"])
    temporary = tmp_path / "latest.pt.tmp"
    temporary.write_bytes(b"interrupted owned checkpoint")

    with pytest.raises(FileExistsError):
        training._atomic_torch_save(path, {"step": 8})

    assert temporary.read_bytes() == b"interrupted owned checkpoint"
    assert torch.load(path, weights_only=True)["step"] == 7


def test_saved_rng_replays_numpy_data_draws_and_torch_draws():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7543)
        rng = np.random.default_rng(7549)
        state = training._rng_state(rng, torch.device("cpu"))
        expected_numpy = rng.uniform(size=12)
        expected_torch = torch.rand(12)
        rng.uniform(size=25)
        torch.rand(25)
        training._restore_rng(state, rng, torch.device("cpu"))
        np.testing.assert_array_equal(rng.uniform(size=12), expected_numpy)
        torch.testing.assert_close(torch.rand(12), expected_torch, rtol=0, atol=0)


def test_matched_encoder_decoder_hash_ignores_codebook_but_detects_decoder_changes():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7559)
        first = GeometryCodeAutoencoder(grid_hw=(9, 9), dimensions=8, codes=8, levels=2)
        torch.manual_seed(7559)
        second = GeometryCodeAutoencoder(
            grid_hw=(9, 9), dimensions=8, codes=8, levels=2
        )
        expected = training._tensor_state_hash(first)
        assert training._tensor_state_hash(second) == expected

        with torch.no_grad():
            second.quantizer.embeddings.fill_(3)

        assert training._tensor_state_hash(second) == expected

        with torch.no_grad():
            second.geometry_head.bias.add_(0.01)

        assert training._tensor_state_hash(second) != expected


def test_training_source_identity_includes_shared_label_and_manifest_semantics():
    sources = training._source_hashes()
    assert "data/rgb_data.py" in sources
    assert "aspect/shape.py" in sources
    assert "geometry/geometry_codes.py" in sources
    assert len(sources) == 5
    assert all(len(value) == 64 for value in sources.values())


@pytest.mark.parametrize(
    "settings",
    [
        {"mode": "invalid"},
        {"steps": 0},
        {"batch_size": 0},
        {"levels": 0},
        {"seed": True},
        {"learning_rate": float("nan")},
        {"diagnostic_ids": tuple(str(index) for index in range(9))},
    ],
)
def test_invalid_training_settings_fail_before_file_io(tmp_path, settings):
    options = {"mode": "rvq", **settings}

    with pytest.raises(ValueError, match="training configuration"):
        training.train_geometry_codes(
            tmp_path / "unused.json",
            tmp_path / "output",
            manifest_sha256="0" * 64,
            **options,
        )

    assert not (tmp_path / "output").exists()


def test_manifest_identity_is_verified_before_loading_annotation_arrays(
    tmp_path, monkeypatch
):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")

    def unexpected_loader(*args, **kwargs):
        pytest.fail("Manifest identity must be checked before loading the corpus")

    monkeypatch.setattr(training, "GeometryCodePages", unexpected_loader)

    with pytest.raises(ValueError, match="declared hash"):
        training.train_geometry_codes(
            manifest,
            tmp_path / "output",
            manifest_sha256="0" * 64,
            mode="rvq",
        )

    assert not (tmp_path / "output").exists()
