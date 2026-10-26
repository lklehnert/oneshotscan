"""Pinhole calibration transforms for resized and quarter-turned RGB images."""

import numpy as np

UVDOC_CAPTURE_SOURCE = (
    "https://github.com/tanguymagne/UVDoc-Dataset/blob/main/"
    "capture/collection/realsense_capture.py"
)


def validate_intrinsics(intrinsics):
    matrix = np.asarray(intrinsics, dtype=np.float64)

    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or min(matrix[0, 0], matrix[1, 1]) <= 0
        or not np.allclose(matrix[2], [0, 0, 1])
        or abs(np.linalg.det(matrix)) < 1e-9
    ):
        raise ValueError(
            "Intrinsics must be a finite pinhole 3x3 matrix in photo pixels"
        )

    return matrix


def resize_intrinsics(intrinsics, source_hw, target_hw):
    """Preserve integer-pixel-center rays through an image resize."""
    matrix = validate_intrinsics(intrinsics)
    source = np.asarray(source_hw, dtype=float)
    target = np.asarray(target_hw, dtype=float)

    if (
        source.shape != (2,)
        or target.shape != (2,)
        or not np.isfinite(source).all()
        or not np.isfinite(target).all()
        or (source < 2).any()
        or (target < 2).any()
    ):
        raise ValueError("Calibration resizing requires finite height/width pairs")

    sx, sy = target[::-1] / source[::-1]
    transform = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    return validate_intrinsics(transform @ matrix)


def rotate_intrinsics(intrinsics, image_hw, turns_ccw):
    """Rotate the image and camera axes together; return K and new image shape."""
    matrix = validate_intrinsics(intrinsics).copy()
    height, width = map(int, image_hw)

    if min(height, width) < 2 or not isinstance(turns_ccw, int):
        raise ValueError(
            "Quarter-turn calibration requires image dimensions and integer turns"
        )

    camera_turn = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=float)

    for _ in range(turns_ccw % 4):
        pixel_turn = np.array([[0, 1, 0], [-1, 0, width - 1], [0, 0, 1]], dtype=float)
        matrix = pixel_turn @ matrix @ camera_turn.T
        height, width = width, height

    return validate_intrinsics(matrix), (height, width)


def uvdoc_intrinsics(metadata, target_hw):
    """Convert the author's landscape sensor metadata to saved portrait pixels.

    The primary capture implementation saves cv2.ROTATE_90_CLOCKWISE images.
    This conversion uses only recorded camera calibration and image dimensions.
    Page boundaries, surface annotations and model predictions are not read.
    """
    sensor = metadata["cam"]["intrinsics"]
    distortion = sensor["distorsion"]

    if distortion.get("model") != "distortion.none" or np.any(
        np.asarray(distortion["coeffs"], dtype=float) != 0
    ):
        raise ValueError("UVDoc pinhole evaluation requires an undistorted capture")

    matrix = np.array(
        [[sensor["fx"], 0, sensor["ppx"]], [0, sensor["fy"], sensor["ppy"]], [0, 0, 1]],
        dtype=float,
    )
    portrait, source_hw = rotate_intrinsics(
        matrix, (sensor["height"], sensor["width"]), -1
    )
    return resize_intrinsics(portrait, source_hw, target_hw)
