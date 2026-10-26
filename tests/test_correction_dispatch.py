import hashlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.lighting.conditioned_illumination import (
    ConditionedCorrectionNet,
    LightingStages,
    load_correction_checkpoint,
    save_conditioned_checkpoint,
)
from oneshotscan.lighting.mobile_correction import (
    MobileCorrectionConfig,
    MobileCorrectionNet,
    save_mobile_checkpoint,
)
from oneshotscan.lighting.spherical_lighting import (
    SphericalLightingNet,
    save_sh_checkpoint,
)

from test_five_stage import plane_grid


def test_supported_correction_schemas_round_trip_strictly(tmp_path):
    models = (
        (ConditionedCorrectionNet().eval(), save_conditioned_checkpoint),
        (
            MobileCorrectionNet(MobileCorrectionConfig(width=8, detail_width=4)).eval(),
            save_mobile_checkpoint,
        ),
    )

    for index, (model, save) in enumerate(models):
        path = tmp_path / f"correction-{index}.pt"
        save(path, model, {"role": "numerical schema contract; no training"})
        recovered, metadata = load_correction_checkpoint(path)

        assert type(recovered) is type(model)
        assert "numerical" in metadata["role"]

        for name, expected in model.state_dict().items():
            torch.testing.assert_close(
                recovered.state_dict()[name], expected, rtol=0, atol=0
            )

    bad = tmp_path / "unsupported.pt"
    torch.save({"schema": "unrelated"}, bad)

    with pytest.raises(ValueError, match="supported geometry/SH"):
        load_correction_checkpoint(bad)


@pytest.mark.parametrize("shape", [(33, 49), (49, 33)])
def test_mobile_stages_replay_original_pixel_gains_and_keep_invalid_pixels(
    tmp_path, shape
):
    sh = tmp_path / "lighting.pt"
    correction = tmp_path / "correction.pt"
    save_sh_checkpoint(sh, SphericalLightingNet(), {"training_sources": ["uvdoc-raw"]})
    sh_hash = hashlib.sha256(sh.read_bytes()).hexdigest()
    metadata = {"training_sources": ["uvdoc-raw"], "sh_checkpoint_sha256": sh_hash}
    network = MobileCorrectionNet(MobileCorrectionConfig(width=8, detail_width=4))
    save_mobile_checkpoint(correction, network, metadata)
    stages = LightingStages(sh, correction)
    image = (
        np.random.default_rng(193).uniform(0.05, 0.8, (*shape, 3)).astype(np.float32)
    )
    original = image.copy()
    valid = np.ones(shape, dtype=bool)
    valid[0, :] = False
    result, coefficients = stages.correct(image, valid, plane_grid())
    replay = np.clip(image * result.gain, 0, 1)
    replay[~valid] = image[~valid]

    np.testing.assert_array_equal(replay, result.image)
    np.testing.assert_array_equal(result.image[~valid], image[~valid])
    np.testing.assert_array_equal(result.gain[~valid], 1)
    np.testing.assert_array_equal(image, original)
    assert coefficients.shape == (3, 9)
    assert result.diagnostics["correction_architecture"] == "MobileCorrectionNet"
    assert not result.diagnostics["content_generation"]
    assert not result.diagnostics["geometry_changed"]

    metadata["sh_checkpoint_sha256"] = "different trained predictor"
    save_mobile_checkpoint(correction, network, metadata)

    with pytest.raises(ValueError, match="not trained with this SH predictor"):
        LightingStages(sh, correction)
