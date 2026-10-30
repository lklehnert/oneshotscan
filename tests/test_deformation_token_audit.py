import pytest
import torch

from oneshotscan.evaluation.deformation_token_audit import (
    audit,
    code_agreement,
    component_maps,
)
from oneshotscan.geometry.deformation_tokens import DeformationCodec, TokenConfig


def example():
    config = TokenConfig(
        grid_hw=(17, 13), stages=2, vocabulary=8, width=32, layers=1, image_edge=128
    )
    codec = DeformationCodec(config)
    truth = torch.tensor([[[0.7, 0.0, 0.0], [0.0, 0.7, 0.0]]])
    affine = truth.clone()
    affine[:, 0, 2] = 0.1
    prediction = {
        "affine": affine,
        "grid": codec.affine_grid(affine),
        "indices": torch.zeros((1, 6, 2), dtype=torch.long),
    }
    return codec, prediction, codec.affine_grid(truth)


def test_pose_substitution_removes_only_the_pose_error():
    codec, prediction, target = example()
    variants = component_maps(codec, prediction, target)
    torch.testing.assert_close(variants["rgb_prediction"], prediction["grid"])
    torch.testing.assert_close(variants["annotation_pose_rgb_codes"], target)
    torch.testing.assert_close(
        variants["rgb_pose_annotation_codes"], prediction["grid"]
    )
    torch.testing.assert_close(variants["annotation_pose_annotation_codes"], target)
    torch.testing.assert_close(
        prediction["grid"] - target,
        torch.tensor([0.1, 0.0])[None, :, None, None].expand_as(target),
        atol=1e-7,
        rtol=1e-6,
    )


def test_correct_code_indices_do_not_imply_correct_pose():
    codec, prediction, target = example()
    agreement = code_agreement(codec, prediction, target)
    assert agreement["fixed_affine_oracle_index_agreement_by_stage"] == [1.0, 1.0]
    assert agreement["current_prediction_oracle_index_agreement_by_stage"] == [1.0, 1.0]
    assert (prediction["grid"] - target).abs().max() > 0.09


def test_audit_refuses_incomplete_control_before_loading_data(tmp_path):
    with pytest.raises(ValueError, match="completed fixed-eight"):
        audit(tmp_path / "last.pt", tmp_path / "manifest.json", tmp_path / "output")
