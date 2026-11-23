"""Transfer an interior hypothesis without changing the v4 boundary."""

import cv2
import numpy as np

from oneshotscan.pipeline.raw_scan import check_grid, sample_grid

ARMS = {"interior": False, "interior-projective": True}


def lattice(shape):
    u, v = np.meshgrid(np.linspace(0, 1, shape[1]), np.linspace(0, 1, shape[0]))
    return np.stack([u, v], axis=-1)


def coons_boundary(field):
    """A transfinite extension of four edges with bilinear corner overlap removed."""
    u, v = (axis[..., None] for axis in lattice(field.shape[:2]).transpose(2, 0, 1))
    vertical = (1 - v) * field[0] + v * field[-1]
    horizontal = (1 - u) * field[:, :1] + u * field[:, -1:]
    corners = (1 - u) * ((1 - v) * field[0, 0] + v * field[-1, 0])
    corners += u * ((1 - v) * field[0, -1] + v * field[-1, -1])
    return vertical + horizontal - corners


def _corners(field):
    return field[[0, 0, -1, -1], [0, -1, -1, 0]]


def _aligned_donor(donor, anchor, diagonal):
    origin = _corners(anchor).mean(axis=0)
    a, b = ((_corners(field) - origin) / diagonal for field in (anchor, donor))
    homography = cv2.getPerspectiveTransform(
        np.float32(b), np.float32(a), cv2.DECOMP_SVD
    )
    homogeneous = np.concatenate(
        [(donor - origin) / diagonal, np.ones(donor.shape[:2] + (1,))], axis=-1
    )
    mapped = homogeneous @ homography.T
    denominator = mapped[..., 2]
    if (
        not np.isfinite(mapped).all()
        or not ((denominator >= 0.25) & (denominator <= 4)).all()
    ):
        raise ValueError("unsafe projective denominator")

    field = mapped[..., :2] / denominator[..., None] * diagonal + origin
    if (
        np.max(np.linalg.norm(_corners(field) - _corners(anchor), axis=-1))
        > 1e-5 * diagonal
    ):
        raise ValueError("projective corners not aligned")

    check_grid(field)
    return field


def _cell_jacobians(xy):
    horizontal, vertical = np.diff(xy, axis=1), np.diff(xy, axis=0)
    return np.stack(
        [
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
            for a in (horizontal[:-1], horizontal[1:])
            for b in (vertical[:, :-1], vertical[:, 1:])
        ]
    )


def transfer(anchor, donor, source_hw, *, projective=False):
    """Return a guarded proposal or the exact original v4 anchor."""
    anchor = np.asarray(anchor, dtype=np.float64)
    check_grid(anchor)
    if donor is None:
        return anchor, {"accepted": False, "reason": "no valid Balanced donor"}

    donor = np.asarray(donor, dtype=np.float64)
    if donor.shape != anchor.shape or min(anchor.shape[:2]) < 3:
        return anchor, {"accepted": False, "reason": "incompatible lattice"}

    a, b = (
        np.roll(_corners(field), -1, axis=0) - _corners(field)
        for field in (anchor, donor)
    )
    dot = (a * b).sum(axis=-1)
    norm = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    if not (dot > 0.5 * norm).all():
        return anchor, {
            "accepted": False,
            "reason": "incompatible predicted corner directions",
        }

    diagonal = float(np.hypot(*source_hw))
    diagnostics = {"accepted": False}
    try:
        check_grid(donor)
        if projective:
            donor = _aligned_donor(donor, anchor, diagonal)

        delta = donor - anchor
        proposal = anchor.copy()
        proposal[1:-1, 1:-1] += 0.5 * (delta - coons_boundary(delta))[1:-1, 1:-1]
        check_grid(proposal)

        displacement = np.linalg.norm(proposal - anchor, axis=-1).max() / diagonal
        ratios = _cell_jacobians(proposal) / _cell_jacobians(anchor)
        diagnostics.update(
            max_displacement_diagonal=float(displacement),
            min_jacobian_ratio=float(ratios.min()),
            max_jacobian_ratio=float(ratios.max()),
        )
        if displacement > 0.03:
            raise ValueError("node displacement exceeds 3% source diagonal")
        if not ((ratios >= 0.25) & (ratios <= 4)).all():
            raise ValueError("Jacobian ratio outside [0.25, 4]")

        uv = lattice((65, 65))
        bounds = np.asarray(source_hw[::-1]) - 1

        def supported(field):
            photo_xy = sample_grid(field, uv)
            return ((0 <= photo_xy) & (photo_xy <= bounds)).all(axis=-1)

        lost = float((supported(anchor) & ~supported(proposal)).mean())
        diagnostics["photo_support_lost_fraction"] = lost
        if lost > 0.005:
            raise ValueError("photo support loss exceeds 0.5%")

    except (ValueError, cv2.error) as exc:
        return anchor, {**diagnostics, "reason": str(exc)}

    return proposal, {**diagnostics, "accepted": True, "reason": None}
