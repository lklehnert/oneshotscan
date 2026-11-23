import numpy as np

from oneshotscan.lighting.illumination import linear_to_srgb
from oneshotscan.pipeline.raw_scan import render_raw
from research.raw_v4_methods.source_light import apply_edge, find_edges
from research.raw_v4_methods.source_mixed import apply_source_field, mixed_fields
from research.raw_v4_methods.source_scenes import scene
from research.raw_v4_methods.source_smooth import fit_smooth_light


def simple_shadow():
    mask = np.zeros((392, 490), dtype=bool)
    mask[71:316, 101:392] = True

    albedo = np.full((*mask.shape, 3), (0.41, 0.33, 0.29), dtype=np.float32)
    albedo[mask] = (0.76, 0.73, 0.71)
    shadow = np.broadcast_to(np.arange(mask.shape[1]) < 245, mask.shape)

    def image(region):
        light = np.where(region, 0.46, 1).astype(np.float32)
        return linear_to_srgb(albedo * light[..., None])

    return (
        mask,
        image(shadow),
        image(shadow & mask),
        image(shadow & ~mask),
        image(~mask & mask),
    )


def test_context_is_an_independent_confirmation_and_paper_only_is_invariant():
    mask, shared, paper_only, outside_only, clean = simple_shadow()
    paper, confirmed = find_edges(shared, mask)
    ablated, unused = find_edges(shared, mask, include_context=False)
    replaced, missing = find_edges(paper_only, mask)

    assert paper == ablated == replaced and paper is not None
    assert confirmed is not None
    assert abs(abs(confirmed.signed_log_step) + np.log(0.46)) < 0.03
    assert unused is None and missing is None
    assert find_edges(outside_only, mask) == find_edges(clean, mask) == (None, None)


def test_projected_shadow_gain_uses_raw_coordinates_without_changing_unsupported_rgb():
    mask, shared, _, _, clean = simple_shadow()
    _, edge = find_edges(shared, mask)
    assert edge is not None

    grid = np.float32([[[101, 71], [391, 71]], [[101, 315], [391, 315]]])
    raw, valid = render_raw(shared, grid, (245, 291))
    target, _ = render_raw(clean, grid, valid.shape)
    support = valid.copy()
    support[:7] = False
    corrected = apply_edge(raw, support, grid, shared.shape[:2], edge)

    np.testing.assert_array_equal(raw[~support], corrected[~support])
    np.testing.assert_array_equal(raw[:, -90:], corrected[:, -90:])
    np.testing.assert_allclose(corrected[12:, :100], target[12:, :100], atol=0.003)
    np.testing.assert_array_equal(
        apply_edge(raw, support, grid, shared.shape[:2], None), raw
    )


def test_controlled_background_ablation_keeps_geometry_and_target_fixed():
    shared, reference, paper, grid = scene(2, "shared-hard")
    ablated, target, flags, same_grid = scene(2, "paper-only")
    np.testing.assert_array_equal(target, reference)
    np.testing.assert_array_equal(flags, paper)
    np.testing.assert_array_equal(same_grid, grid)
    np.testing.assert_array_equal(shared[paper], ablated[paper])
    assert np.any(shared[~paper] != ablated[~paper])


def test_smooth_exposure_check_separates_shared_and_paper_only_gradients():
    shared, _, mask, _ = scene(0, "shared-gradient")
    page_only, _, _, _ = scene(0, "paper-gradient")
    field, confirmed = fit_smooth_light(shared, mask)
    uncontrolled, unconfirmed = fit_smooth_light(page_only, mask)

    assert field is not None and uncontrolled is not None
    np.testing.assert_array_equal(field.coefficients, uncontrolled.coefficients)
    assert confirmed and not unconfirmed


def test_mixed_gain_can_use_all_three_scales_and_preserves_raw_and_mask():
    photo, clean, mask, grid = scene(1, "mixed-internal")
    fields = mixed_fields(photo, mask, *find_edges(photo, mask))
    field, details = fields["mixed-context"]

    assert details["edge"] and details["plane"] and details["confirmed_plane"]
    assert details["crease_fraction"] > 0.01
    assert field.min() >= 0 and field.max() <= np.log(4) + 1e-6

    raw, support = render_raw(photo, grid, (382, 302))
    frozen = raw.copy()
    target, _ = render_raw(clean, grid, support.shape)
    support[:8] = False
    restored = apply_source_field(raw, support, grid, photo.shape[:2], field)
    assert np.abs(restored - target).mean() < 0.67 * np.abs(raw - target).mean()
    np.testing.assert_array_equal(frozen, raw)
    np.testing.assert_array_equal(restored[~support], raw[~support])


def test_crease_and_identical_print_are_an_explicit_ambiguity():
    shaded, clean, mask, _ = scene(2, "crease-only")
    printed, printed_reference, flags, _ = scene(2, "printed-band")

    np.testing.assert_array_equal(flags, mask)
    np.testing.assert_array_equal(shaded, printed)
    np.testing.assert_array_equal(printed, printed_reference)
    assert np.any(clean != printed_reference)
