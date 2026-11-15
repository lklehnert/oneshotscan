"""Reference-free line-geometry refinement of an ordinary predicted scan map."""

import subprocess

import numpy as np

from oneshotscan.geometry.equivariant_grid import inverse_image_transform, uv_lattice
from oneshotscan.pipeline.raw_scan import output_size, render_raw, sample_grid
from research.raw_v4_geometry.predictor import correction_guard
from research.raw_v4_textlines.ocr import observations, recognize
from research.raw_v4_textlines.surface import basis, crossfit, fit_surface


def rotate_uv(uv, turns):
    return inverse_image_transform(uv, (2, 2), turns=(-turns) % 4)


def refine(photo, anchor):
    """Only confidently grouped printed baselines can move the geometry.

    OCR text is not rendered, corrected or matched to any reference. The
    inferred output chart is unchanged even if a rotated analysis reads better.
    """
    diagnostics = {"used": False, "reading_orientation_guaranteed": False}
    measurements = {}
    proposals = {}

    def fallback(reason):
        diagnostics["fallback"] = reason
        return {
            "xy": anchor.copy(),
            "geometry_diagnostics": diagnostics,
            "observations": measurements,
            **proposals,
        }

    size = output_size(anchor, long_edge=1200)
    image, _ = render_raw(photo, anchor, size)
    candidates = []
    try:
        for turns in range(4):
            rotated = np.rot90(image, turns).copy()
            words = recognize(rotated)
            candidates.append((len(words), turns, words))
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        return fallback(f"OCR unavailable or failed: {exc}")

    _, turns, words = max(
        candidates, key=lambda candidate: (candidate[0], -candidate[1])
    )
    diagnostics["ocr_views"] = [
        {"turns": turn, "confident_words": count} for count, turn, _ in candidates
    ]
    diagnostics["analysis_turns"] = turns
    rotated = np.rot90(image, turns).copy()
    uv, baseline_y, groups = observations(rotated, words)
    measurements.update(uv=uv, baseline_y=baseline_y, groups=groups)
    diagnostics.update(observations=len(uv), lines=len(np.unique(groups)))
    if len(np.unique(groups)) < 8 or len(uv) < 60:
        return fallback("insufficient measured ink baselines")

    if np.ptp(uv[:, 1]) < 0.4:
        return fallback("baseline observations cover less than40% of page height")

    accepted, records = crossfit(uv, baseline_y, groups)
    diagnostics["whole_line_crossfit"] = records
    if not accepted:
        return fallback("whole-line crossfit did not improve in both directions")

    coefficients = fit_surface(uv, baseline_y, groups)
    measurements["coefficients"] = coefficients
    domain = uv_lattice((89, 61))
    rotated_domain = rotate_uv(domain, turns)
    query_rotated = rotated_domain.copy()
    extent = rotated.shape[0] - 1
    for _ in range(6):
        displacement = (basis(query_rotated) @ coefficients).reshape(domain.shape[:2])
        query_rotated[..., 1] = rotated_domain[..., 1] + displacement / extent

    replay = (
        query_rotated[..., 1]
        - (basis(query_rotated) @ coefficients).reshape(domain.shape[:2]) / extent
    )
    if np.max(np.abs(replay - rotated_domain[..., 1])) > 1e-5:
        return fallback("forward/backward line-field inversion did not converge")

    query = inverse_image_transform(query_rotated, (2, 2), turns=turns)
    maximum = float(np.linalg.norm(query - domain, axis=-1).max())
    diagnostics["maximum_material_displacement"] = maximum
    if maximum > 0.01 or maximum < 0.0002:
        return fallback("line correction outside fixed0.02%-1% trust range")

    base = sample_grid(anchor, domain)
    proposal = sample_grid(anchor, query)
    proposal[[0, -1], :, :] = base[[0, -1], :, :]
    proposal[:, [0, -1], :] = base[:, [0, -1], :]
    proposals["proposal"] = proposal
    rejection = correction_guard(base, proposal, query, photo.shape[:2])
    if rejection is not None:
        return fallback(rejection)

    diagnostics.update(used=True, boundary_coordinates_preserved=True)
    return {
        "xy": proposal,
        "geometry_diagnostics": diagnostics,
        "observations": measurements,
        **proposals,
    }
