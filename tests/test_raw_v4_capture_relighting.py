import numpy as np

from oneshotscan.lighting.illumination import srgb_to_linear
from research.raw_v4_methods.capture_relighting import capture_light, relight_capture


def test_captured_light_stays_registered_and_masks_out_the_room():
    photo = np.full((110, 90, 3), 18, np.uint8)
    support = np.zeros((110, 90), dtype=bool)
    support[8:-9, 6:-7] = True
    photo[support] = 193
    photo[8:-9, 6:45] = 126
    photo[8:-9, 31:34] = 89

    paper, light = capture_light(photo, support, 96)

    assert (light[~paper] == 0).all()
    assert light[48, 76].mean() < 0.002
    assert 0.8 < light[48, 27].mean() < 1.1
    assert light[48, 34].mean() > np.log(4)


def test_capture_replay_only_shades_the_document():
    photo = np.full((128, 100, 3), 31, np.uint8)
    support = np.zeros((128, 100), dtype=bool)
    support[8:-8, 8:-8] = True
    photo[support] = (230, 215, 206)
    photo[50:-8, 8:-8] = (176, 159, 149)
    printing = np.full((100, 100, 3), 0.64, np.float32)
    rng = np.random.default_rng(8)

    observed, mask, light, clean = relight_capture(
        photo, support, 96, rng, printing=printing
    )
    np.testing.assert_array_equal(observed[~mask], clean[~mask])
    np.testing.assert_allclose(
        srgb_to_linear(observed) * np.exp(light), srgb_to_linear(clean), atol=5e-7
    )
    assert light[mask].mean() > 0.1

    observed, _, light, clean = relight_capture(
        photo, support, 96, rng, clean=True, printing=printing
    )
    np.testing.assert_allclose(observed, clean, atol=2e-7)
    assert not light.any()
