import numpy as np

from scripts import evaluate_raw_v4_intrinsic as evaluator
from scripts.evaluate_raw_v4_intrinsic import audit_crop, paired_brighten_bound


def test_audit_crop_ignores_an_invalid_darker_band():
    reference = np.full((80, 100, 3), 0.8, np.float32)
    candidate = reference.copy()
    candidate[2:30, 5:28] = 0
    candidate[48:65, 60:77] = 0.28
    eligible = np.ones(reference.shape[:2], dtype=bool)
    eligible[:32, :35] = False

    region = audit_crop(reference, candidate, eligible)
    indices = np.arange(80 * 100).reshape(80, 100)
    repeat = audit_crop(reference, candidate, eligible)

    assert eligible[region].all()
    assert candidate[region].mean() < 0.42
    np.testing.assert_array_equal(indices[region], indices[repeat])


def test_brightening_floor_is_attained_by_the_unconstrained_reference_oracle():
    raw = np.float32([[[0.3, 0.4, 0.5], [0.7, 0.5, 0.4]]])
    target = np.float32([[[0.6, 0.6, 0.6], [0.5, 0.4, 0.3]]])
    shadow = np.array([[True, False]])
    bound = paired_brighten_bound(raw, target, shadow)
    oracle = np.maximum(raw, target)

    np.testing.assert_allclose(bound["rgb_mae_floor"], np.abs(oracle - target).mean())
    assert bound["shadow_mae_floor"] == 0
    assert bound["rgb_over_0_025_fraction"] == 0.5
    all_shadow = np.ones_like(shadow)
    assert paired_brighten_bound(raw, target, all_shadow)["nonshadow_mae_floor"] is None


def test_context_ablation_is_only_reused_if_the_crop_has_no_exterior(monkeypatch):
    calls = []

    def field(model, photo, paper, edge, *, context):
        calls.append(context)
        return np.full((edge, edge, 3), 0.3 if context else 0.2, dtype=np.float32)

    monkeypatch.setattr(evaluator, "infer_field", field)
    raw = np.full((12, 10, 3), 0.5, dtype=np.float32)
    paper = np.ones(raw.shape[:2], dtype=bool)
    xy = np.float32([[[0, 0], [9, 0]], [[0, 11], [9, 11]]])
    models = {"learned": (object(), 8, "paired")}

    images, gains = evaluator.restoration(raw, paper, raw, paper, paper, xy, models)
    assert calls == [True]
    assert images["learned"] is images["learned-ablated"]
    assert gains["learned"] is gains["learned-ablated"]

    paper[0] = False
    calls.clear()
    images, _ = evaluator.restoration(raw, paper, raw, paper, paper, xy, models)
    assert calls == [True, False]
    assert not np.allclose(images["learned"], images["learned-ablated"])


def test_consensus_uses_requested_fields_and_preserves_support(monkeypatch):
    def constant_field(model, photo, paper, edge, *, context):
        return np.full((edge, edge, 3), model if context else 0, dtype=np.float32)

    monkeypatch.setattr(evaluator, "infer_field", constant_field)
    raw = np.full((12, 10, 3), 0.5, dtype=np.float32)
    valid = np.ones(raw.shape[:2], dtype=bool)
    support = valid.copy()
    support[0] = False
    xy = np.float32([[[0, 0], [9, 0]], [[0, 11], [9, 11]]])
    models = {
        name: (gain, 8, "paired")
        for name, gain in [("a", 0.15), ("b", 0.3), ("c", 0.9)]
    }

    images, fields = evaluator.restoration(
        raw, support, raw, valid, support, xy, models, consensus=True
    )

    np.testing.assert_array_equal(fields["consensus-median"], fields["b"])
    np.testing.assert_allclose(fields["consensus-mean"][support], 0.45, atol=1e-6)
    np.testing.assert_array_equal(images["consensus-median"][~support], raw[~support])
