import numpy as np

from scripts.evaluate_raw_v4_docshadow import prepare, restore


def test_external_padding_and_identity_field():
    class CopySession:
        def run(self, output_names, inputs):
            assert output_names == ["result"]
            return [inputs["image"].copy()]

    image = np.random.default_rng(83).random((167, 295, 3), dtype=np.float32)
    small, padded = prepare(image, 192)
    assert small.shape == (109, 192, 3)
    assert padded.shape == (1, 3, 112, 192)

    output = restore(CopySession(), image, 192)
    assert output["docshadow-direct"].shape == image.shape
    np.testing.assert_allclose(output["docshadow-field"], image, rtol=0, atol=1e-6)


def test_resize_keeps_saturated_input_within_rgb_range():
    white = np.ones((468, 1024, 3), dtype=np.float32)
    small, _ = prepare(white, 509)
    assert small.max() <= 1
    np.testing.assert_allclose(small, 1, rtol=0, atol=1e-6)
