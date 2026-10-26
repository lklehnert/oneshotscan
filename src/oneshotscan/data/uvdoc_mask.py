"""UVDoc reference segmentation used only when preparing supervision."""

import cv2
import numpy as np

from oneshotscan.geometry.resample import as_float_image


def uv_paper_mask(image: np.ndarray) -> np.ndarray:
    image = as_float_image(image)
    candidate = ((image[:, :, 2] > 0.4) & (image[:, :, 1] > 0.06)).astype(np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(
        candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    mask = np.zeros(candidate.shape, dtype=np.uint8)

    if contours:
        contour = max(contours, key=cv2.contourArea)

        if cv2.contourArea(contour) > 0.01 * mask.size:
            cv2.drawContours(mask, [contour], -1, 1, thickness=cv2.FILLED)

    return mask.astype(bool)
