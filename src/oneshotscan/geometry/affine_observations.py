"""RGB-only inputs for learned verification of local affine observations."""

import cv2
import numpy as np

from oneshotscan.geometry.repeated_motifs import source_affine
from oneshotscan.geometry.resample import as_float_image


PATCH_EDGE = 48
METADATA_SIZE = 20


def motif_context(photo, motif):
    """Read surrounding source pixels in the observed component's local frame."""
    photo = as_float_image(photo, copy=False)
    transform = np.asarray(motif.patch_to_source, dtype=float)
    patch = np.asarray(motif.patch, dtype=np.float32)

    if (
        transform.shape != (3, 3)
        or patch.shape != (PATCH_EDGE, PATCH_EDGE)
        or not np.isfinite(transform).all()
        or not np.isfinite(patch).all()
        or abs(np.linalg.det(transform)) < 1e-12
    ):
        raise ValueError("A motif needs a finite invertible local image frame")

    coordinates = (np.arange(PATCH_EDGE, dtype=float) + 0.5) * 2 - 24.5
    horizontal, vertical = np.meshgrid(coordinates, coordinates)
    local = np.stack((horizontal, vertical, np.ones_like(horizontal)), axis=-1)
    source = local @ transform.T
    source = source[..., :2] / source[..., 2:]
    rgb = cv2.remap(
        photo,
        source[..., 0].astype(np.float32),
        source[..., 1].astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.5, 0.5, 0.5),
    )
    ink = cv2.remap(
        patch,
        horizontal.astype(np.float32),
        vertical.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return np.concatenate((rgb, ink[..., None]), axis=-1).transpose(2, 0, 1)


def observation_features(photo, motifs, matches):
    """Encode measured RGB/registration evidence without page geometry labels."""
    photo = as_float_image(photo, copy=False)
    patches = np.empty((len(matches), 8, PATCH_EDGE, PATCH_EDGE), dtype=np.float32)
    metadata = np.empty((len(matches), METADATA_SIZE), dtype=np.float32)
    retained = {index for match in matches for index in (match.first, match.second)}
    contexts = {index: motif_context(photo, motifs[index]) for index in retained}
    source_wh = np.array(photo.shape[1::-1], dtype=float)

    for position, match in enumerate(matches):
        first = motifs[match.first]
        second = motifs[match.second]
        affine = source_affine(first, second, match)[:2, :2]
        scales = np.linalg.norm(second.patch_to_source[:2, :2], axis=0)
        scales /= np.linalg.norm(first.patch_to_source[:2, :2], axis=0)
        cycle = match.triangle_cycle_rms
        values = np.concatenate(
            (
                affine.ravel(),
                match.forward[:2, :2].ravel(),
                match.reverse[:2, :2].ravel(),
                [match.correlation, match.inverse_cycle_rms],
                [np.log1p(match.triangle_cycles), 1.0 if cycle is None else cycle],
                np.log(np.maximum(scales, 1e-8)),
                (second.source_xy - first.source_xy) / source_wh,
            )
        )

        if values.shape != (METADATA_SIZE,) or not np.isfinite(values).all():
            raise ValueError("Affine observation features must be finite")

        patches[position] = np.concatenate(
            (contexts[match.first], contexts[match.second]), axis=0
        )
        metadata[position] = np.clip(values, -10, 10)

    return patches, metadata


def affine_relative_error(observed, expected):
    """Measure relative linear error in the first observation's source frame."""
    observed = np.asarray(observed, dtype=float)
    expected = np.asarray(expected, dtype=float)

    if (
        observed.shape[-2:] != (2, 2)
        or expected.shape != observed.shape
        or not np.isfinite(observed).all()
        or not np.isfinite(expected).all()
        or (np.abs(np.linalg.det(expected)) < 1e-10).any()
    ):
        raise ValueError("Affine labels require finite nonsingular 2x2 matrices")

    relative = np.linalg.solve(expected, observed) - np.eye(2)
    return np.linalg.norm(relative, axis=(-2, -1)) / np.sqrt(2)
