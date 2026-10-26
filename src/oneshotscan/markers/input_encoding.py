"""Explicit pixel-decoded reference IDs for the detector's marker-image input."""

import hashlib
from pathlib import Path

import cv2
import numpy as np

from oneshotscan.markers.coded_reference import detect_coded_references
from oneshotscan.geometry.resample import as_float_image


REFERENCE_TOKEN_PROFILE = "uvdoc-aruco-color-tokens-v1"
REFERENCE_TOKEN_COLORS = (
    (1.0, 0.0, 0.0),
    (1.0, 1.0, 0.0),
    (1.0, 0.0, 1.0),
    (0.0, 1.0, 1.0),
)


def input_preprocessing_receipt(reference_tokens: bool) -> dict:
    """Describe external input encoding alongside exported neural tensors."""
    source = Path(__file__)
    decoder = source.with_name("coded_reference.py")
    return {
        "rgb_resize": "OpenCV INTER_AREA with float-roundoff clipping",
        "reference_tokens": reference_tokens,
        "reference_token_profile": (
            REFERENCE_TOKEN_PROFILE if reference_tokens else None
        ),
        "reference_decode_resolution": "resized model input",
        "encoder_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "reference_decoder_source_sha256": (
            hashlib.sha256(decoder.read_bytes()).hexdigest()
            if reference_tokens
            else None
        ),
        "inside_neural_graph": False,
        "document_rgb_modified": False,
    }


def encode_reference_tokens(image: np.ndarray) -> np.ndarray:
    """Replace decoded code quads with ID colors only in a copied CNN input.

    The geometry decoder continues to inspect the original marker pixels.
    Missing or ambiguous codes produce no tokens; annotations never enter this
    transform. Original RGB document pixels are not an input to this function.
    """
    image = as_float_image(image)

    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Reference token encoding needs an RGB marker image")

    result = image.copy()

    try:
        anchors = detect_coded_references(image)
    except ValueError:
        # An ambiguous pixel decode must not invent a semantic reference.
        return result

    for anchor in anchors:
        polygon = np.rint(anchor.corners_xy).astype(np.int32)
        cv2.fillConvexPoly(
            result,
            polygon,
            REFERENCE_TOKEN_COLORS[anchor.identifier],
            lineType=cv2.LINE_8,
        )

    return result


def prepare_detector_image(
    image: np.ndarray,
    image_size: int,
    *,
    reference_tokens: bool = False,
) -> np.ndarray:
    """Resize RGB once, then optionally encode IDs from those same pixels."""
    image = as_float_image(image)

    if image.ndim != 3 or image.shape[-1] != 3 or image_size < 2:
        raise ValueError("Detector preprocessing needs RGB and a resolved input size")

    resized = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
    # Float32 area filtering can exceed one by a rounding unit on white pixels.
    resized = np.clip(resized, 0.0, 1.0)

    if reference_tokens:
        return encode_reference_tokens(resized)

    return resized
