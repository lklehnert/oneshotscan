"""Layer one sharp shift, smooth shading and local dark crease evidence."""

import cv2
import numpy as np

from oneshotscan.geometry.resample import bilinear_samples
from oneshotscan.pipeline.raw_scan import sample_grid
from research.raw_v4_methods.inference import apply_log_gain
from research.raw_v4_methods.source_light import _analysis
from research.raw_v4_methods.source_smooth import fit_smooth_analysis


def crease_field(light, inside):
    """Improve narrow dark troughs on otherwise locally light paper."""
    short = min(light.shape)
    letter = max(3, round(0.012 * short)) | 1
    trough = max(letter + 4, round(0.056 * short)) | 1

    def ellipse(size):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

    # First suppress small ink-like dips, then compare estimated paper
    # brightness with the wider envelope. Both filters see no paper border.
    fine = cv2.morphologyEx(light, cv2.MORPH_CLOSE, ellipse(letter))
    coarse = cv2.morphologyEx(fine, cv2.MORPH_CLOSE, ellipse(trough))
    neighborhood = cv2.erode(
        inside, ellipse(trough + letter), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    deficit = np.maximum(coarse - fine, 0)
    confidence = np.clip((deficit - 0.08) / 0.12, 0, 1)
    gain = np.minimum(deficit, 0.48) * confidence * neighborhood
    return cv2.GaussianBlur(gain, (3, 3), 0.7) * inside


def mixed_fields(photo, mask, paper_edge, shared_edge):
    light, inside, outside = _analysis(photo, mask)
    h, w = light.shape
    y, x = np.indices(light.shape, dtype=np.float32)
    normalized = np.stack((2 * (x + 0.5) / w - 1, 2 * (y + 0.5) / h - 1), -1)

    def components(edge, use_context):
        sharp = np.zeros_like(light)
        residual = light
        if edge is not None:
            nx, ny = edge.normal
            position = (nx * x + ny * y - edge.rho) / edge.width
            shadow = np.clip(0.5 - np.sign(edge.signed_log_step) * position, 0, 1)
            sharp = np.float32(min(abs(edge.signed_log_step), np.log(4)) * shadow)
            occupied = (
                (inside | outside) if use_context and edge is shared_edge else inside
            )
            residual = light + sharp * occupied

        plane, confirmed = fit_smooth_analysis(residual, inside, outside)
        broad = np.zeros_like(light)
        if plane is not None and (confirmed or not use_context):
            intercept, *slopes = plane.coefficients
            broad = np.float32(
                np.clip(
                    plane.bright_anchor - intercept - normalized @ slopes, 0, np.log(4)
                )
            )

        # The narrow field is inferred from the residual, not compounded with
        # an unchanged estimate of the same dark area.
        narrow = crease_field(residual + broad, inside)
        total = np.clip(sharp + broad + narrow, 0, np.log(4))
        return total, {
            "edge": edge is not None,
            "plane": bool(broad.any()),
            "confirmed_plane": confirmed,
            "crease_fraction": float((narrow >= 0.04).mean()),
        }

    result = {
        "mixed-paper": components(paper_edge, False),
        # Lack of context must not veto a fold on paper. It does veto a global
        # plane in this ablation, and prefers a confirmed shared edge when seen.
        "mixed-context": components(shared_edge or paper_edge, True),
    }
    result["crease-only"] = (crease_field(light, inside), {})
    return result


def apply_source_field(raw, support, xy, source_hw, field):
    """Pull back a gain field, not another rasterized copy of the text."""
    h, w = support.shape
    scale = np.asarray(field.shape[::-1]) / np.asarray(source_hw[::-1])
    gain = np.empty((h, w), dtype=np.float32)
    u = np.linspace(0, 1, w)
    for start in range(0, h, 128):
        stop = min(start + 128, h)
        v = np.arange(start, stop) / (h - 1)
        points = sample_grid(xy, np.stack(np.meshgrid(u, v), -1))
        locations = np.clip(
            (points + 0.5) * scale - 0.5, 0, np.array(field.shape[::-1]) - 1
        )
        gain[start:stop], _ = bilinear_samples(field, locations)

    return apply_log_gain(raw, support, gain[..., None])
