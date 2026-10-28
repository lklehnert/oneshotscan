"""Integrity, native-coordinate and safe-loading checks for architecture audits."""

import hashlib
import json
import pickle

import numpy as np
from PIL import Image
import pytest
import torch

from oneshotscan.evaluation import architecture_audit as audit
from oneshotscan.geometry.dense_map import load_dense_checkpoint


class UnsupportedCheckpointValue:
    pass


def test_dense_loader_rejects_arbitrary_checkpoint_objects(tmp_path):
    checkpoint = tmp_path / "unsupported.pt"
    torch.save({"metadata": UnsupportedCheckpointValue()}, checkpoint)

    with pytest.raises(pickle.UnpicklingError):
        load_dense_checkpoint(checkpoint)


def test_tensor_fingerprints_include_shape_dtype_and_all_weights():
    left = audit.tensor_records({"a": torch.ones(2), "b": torch.tensor(3)})
    right = audit.tensor_records({"a": torch.ones(2)})
    overlap = audit.state_overlap(left, right)

    assert overlap["identical_elements"] == 2
    assert overlap["identical_fraction_of_left"] == pytest.approx(2 / 3)
    assert overlap["identical_fraction_of_right"] == 1
    assert not overlap["complete_state_identical"]
    assert audit.records_hash(left) == audit.records_hash(
        dict(reversed(list(left.items())))
    )
    changed = audit.tensor_records({"a": torch.ones(1, 2), "b": torch.tensor(3)})
    assert audit.records_hash(changed) != audit.records_hash(left)
    changed = audit.tensor_records({"a": torch.ones(2, dtype=torch.float64)})
    assert audit.state_overlap(left, changed)["identical_elements"] == 0


def affine_map(height, width):
    uv = audit.unit_lattice((height, width)).reshape(height, width, 2)
    return uv * [120, 240] + [7, 11]


def test_different_raster_sizes_compare_in_same_native_source_frame():
    uv = audit.unit_lattice((17, 13))
    left, left_valid = audit.sample_mapping(affine_map(23, 19), uv)
    right, right_valid = audit.sample_mapping(affine_map(11, 7), uv)
    result = audit.difference_summary(left, right, left_valid, right_valid)

    assert result["joint_support_fraction"] == 1
    assert result["source_px_conditional_on_joint_support"]["maximum"] < 1e-10
    right += [3, 4]
    result = audit.difference_summary(left, right, left_valid, right_valid)
    assert result["source_px_conditional_on_joint_support"]["p95"] == pytest.approx(5)


def test_unsupported_points_are_visible_and_not_zero_filled():
    uv = audit.unit_lattice((3, 3))
    mask = np.ones((3, 3), dtype=bool)
    mask[0, 0] = False
    xy, valid = audit.sample_mapping(affine_map(3, 3), uv, mask)
    result = audit.difference_summary(xy, xy + 10, valid, np.ones(9, dtype=bool))

    assert result["joint_supported_points"] == 8
    assert result["joint_support_fraction"] == pytest.approx(8 / 9)
    assert result["source_px_conditional_on_joint_support"]["median"] > 14
    result = audit.difference_summary(xy, xy, valid & False, valid)
    assert result["source_px_conditional_on_joint_support"] is None
    assert audit.compare_saved_cases(None, {})["status"].startswith("unavailable")


def test_invalid_mapping_inputs_fail_explicitly():
    uv = audit.unit_lattice((3, 3))

    with pytest.raises(ValueError, match="H x W x 2"):
        audit.sample_mapping(np.zeros((2, 2)), uv)

    with pytest.raises(ValueError, match="nonfinite"):
        audit.sample_mapping(np.full((2, 2, 2), np.nan), uv)

    with pytest.raises(ValueError, match="validity mask"):
        audit.sample_mapping(np.zeros((2, 2, 2)), uv, np.ones((3, 3)))


def saved_case(tmp_path, name, shift=0):
    directory = tmp_path / name
    (directory / "scan").mkdir(parents=True)
    rgb = np.full((12, 16, 3), 128, dtype=np.uint8)
    Image.fromarray(rgb).save(directory / "input.png")
    Image.fromarray(rgb).save(directory / "scan/restored.png")
    xy = affine_map(5, 4) + shift
    np.savez(directory / "predictions.npz", grid_xy=xy)
    np.savez(directory / "scan/backward-map.npz", xy=xy, valid=np.ones((5, 4), bool))
    files = {}

    for key, filename in (("input", "input.png"), ("scan", "scan/restored.png")):
        path = directory / filename
        files[key] = {
            "source": str(path),
            "sha256": audit.file_hash(path),
            "rgb_pixel_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "hw": [12, 16],
        }

    return {"status": "ok", "files": files}


def test_saved_case_verifies_recorded_pixels_and_hashes(tmp_path):
    case = saved_case(tmp_path, "one")
    receipt, arrays = audit.load_case(case, tmp_path, audit.unit_lattice((3, 3)))

    assert receipt["raw_to_final_change"]["joint_support_fraction"] == 1
    assert arrays["raw"].shape == (9, 2)
    case["files"]["input"]["rgb_pixel_sha256"] = "different"

    with pytest.raises(ValueError, match="Input pixels"):
        audit.load_case(case, tmp_path, audit.unit_lattice((3, 3)))

    case["files"]["input"]["sha256"] = "different"

    with pytest.raises(ValueError, match="Recorded file hash"):
        audit.load_case(case, tmp_path, audit.unit_lattice((3, 3)))


def test_end_to_end_audit_records_distinct_predictions_and_pending_rows(
    tmp_path, monkeypatch
):
    rows = []
    state = audit.tensor_records({"weight": torch.ones(2)})

    for index, key in enumerate(("base", "variant")):
        report = tmp_path / (key + ".json")
        report.write_text("{}")
        rows.append(
            {
                "key": key,
                "label": key,
                "state": "completed",
                "report": str(report),
                "report_sha256": audit.file_hash(report),
                "cases": {"capture": saved_case(tmp_path, key, index)},
            }
        )

    rows.append({"key": "unfinished", "state": "in-progress"})
    gallery = tmp_path / "gallery.json"
    gallery.write_text(json.dumps({"architectures": rows, "cases": ["capture"]}))

    def inspect(row, root):
        return {
            "state_tensors": state,
            "module_parameter_structure_sha256": "same-structure",
        }

    monkeypatch.setattr(audit, "inspect_checkpoint", inspect)
    output = tmp_path / "audit.json"
    result = audit.audit_architectures(gallery, output, root=tmp_path, grid_hw=(3, 3))

    assert result["pending"] == ["unfinished"]
    assert not result["qualifies_end_to_end_target"]
    assert result["pairs"][0]["state_overlap"]["complete_state_identical"]
    pair = result["pairs"][0]["cases"]["capture"]
    assert pair["raw"]["source_px_conditional_on_joint_support"][
        "median"
    ] == pytest.approx(2**0.5)
    assert pair["final"]["joint_support_fraction"] == 1
    assert json.loads(output.read_text())["gallery_sha256"] == audit.file_hash(gallery)

    with pytest.raises(FileExistsError):
        audit.audit_architectures(gallery, output, root=tmp_path, grid_hw=(3, 3))
