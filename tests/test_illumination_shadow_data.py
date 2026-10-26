import numpy as np
import pytest

from oneshotscan.lighting.illumination_shadow_data import (
    DOMAINS,
    ShadowPairs,
    compose_shadow_pair,
    shadow_metrics,
    summarize_shadow_records,
)


def test_both_known_formation_domains_preserve_texture_and_do_not_mutate_inputs():
    blank = np.full((32, 24, 3), 0.4, dtype=np.float32)
    texture = np.full((20, 16, 3), 0.7, dtype=np.float32)
    texture[5:10, 5:10] = [0.1, 0.3, 0.7]
    valid = np.ones((32, 24), dtype=bool)
    original_blank, original_texture = blank.copy(), texture.copy()
    results = {}

    for domain in DOMAINS:
        image, target, present = compose_shadow_pair(blank, texture, valid, domain)
        results[domain] = image

        assert image.shape == target.shape == (32, 24, 3)
        assert present.shape == (32, 24) and present.all()
        assert np.isfinite(image).all() and np.max(image) < np.max(target)
        assert image.min() >= 0 and target.max() <= 1

    assert not np.array_equal(results["linear"], results["encoded"])
    np.testing.assert_array_equal(blank, original_blank)
    np.testing.assert_array_equal(texture, original_texture)


def test_shadow_metrics_include_ink_and_reference_defined_boundaries():
    blank = np.full((32, 24, 3), 0.8, dtype=np.float32)
    blank[:, :12] = 0.2
    target = np.full_like(blank, 0.97)
    target[12:16, 3:20] = [0.1, 0.3, 0.65]
    valid = np.ones((32, 24), dtype=bool)
    metrics = shadow_metrics(target.copy(), target, valid, blank)

    assert all(value["mae"] == 0 for value in metrics.values() if value["pixels"])
    assert metrics["shadow_boundary"]["pixels"] > 0
    assert metrics["shadow_paper"]["pixels"] > 0
    assert metrics["ink"]["pixels"] > 0
    assert metrics["colored_ink"]["pixels"] > 0

    records = [{"domain": "linear", "methods": {"identity": metrics}}]
    summary = summarize_shadow_records(records)

    assert summary["linear"]["identity"]["all"]["mae"] == 0
    assert summary["encoded"] == {}


def test_shadow_data_rejects_test_split_before_reading_any_manifest():
    with pytest.raises(ValueError, match="development splits"):
        ShadowPairs("nonexistent", "test")

    with pytest.raises(ValueError, match="known domain"):
        compose_shadow_pair(
            np.ones((8, 8, 3)), np.ones((8, 8, 3)), np.ones((8, 8)), "unknown"
        )
