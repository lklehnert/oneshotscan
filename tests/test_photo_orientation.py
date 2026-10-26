import hashlib

import numpy as np
import pytest
from PIL import Image

from oneshotscan.data.io import read_rgb


@pytest.mark.parametrize("orientation,turns", [(1, 0), (3, 2), (6, 3), (8, 1)])
def test_photo_decode_respects_phone_orientation_without_changing_file(
    tmp_path, orientation, turns
):
    y, x = np.indices((40, 64))
    pixels = np.stack((x * 3, y * 5, (x + y) * 2), axis=-1).astype(np.uint8)
    photo = Image.fromarray(pixels)
    exif = photo.getexif()
    exif[274] = orientation
    path = tmp_path / "phone.jpg"
    photo.save(path, quality=100, subsampling=0, exif=exif)
    before = hashlib.sha256(path.read_bytes()).hexdigest()

    with Image.open(path) as encoded:
        raw = np.asarray(encoded.convert("RGB"), dtype=np.float32) / 255.0

    decoded = read_rgb(path)
    np.testing.assert_array_equal(decoded, np.rot90(raw, turns))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert decoded.shape[:2] == ((64, 40) if turns % 2 else (40, 64))
