import hashlib
import json

import numpy as np
import pytest

from oneshotscan.evaluation.label_integrity import audit, inspect_labels, statistics


def identity_sample():
    u, v = np.meshgrid(np.linspace(0, 1, 97), np.linspace(0, 1, 97))
    material = np.stack((u, v), axis=-1).astype(np.float32)
    xy = material[::8, ::12].copy() * 96
    xyz = np.concatenate((xy / 96, np.zeros((*xy.shape[:2], 1))), axis=-1)
    visible = np.ones((97, 97), dtype=bool)
    return xy, xyz, material, visible


def test_exact_labels_agree_and_every_node_has_support():
    result = inspect_labels(*identity_sample())
    assert result["node_support_fraction"] == 1
    assert result["edge_support_fraction"] == 1
    assert result["invalid_triangle_fraction"] == 0
    assert result["degenerate_normal_fraction"] == 0
    assert result["supported_uv_error"]["maximum"] < 1e-7
    assert result["supported_first_order_cache_px_error"]["maximum"] < 1e-5


def test_inconsistent_uv_is_detected_in_source_cache_coordinates():
    xy, xyz, material, visible = identity_sample()
    material[..., 0] += 0.04
    result = inspect_labels(xy, xyz, material, visible)
    assert result["supported_uv_error"]["median"] == pytest.approx(0.04, abs=1e-6)
    assert result["supported_first_order_cache_px_error"]["median"] == pytest.approx(
        3.84, abs=1e-4
    )


def test_unsupported_nodes_are_counted_without_fake_zero_errors():
    xy, xyz, material, visible = identity_sample()
    visible[:9] = False
    material[:9] = np.nan
    result = inspect_labels(xy, xyz, material, visible)
    assert 0 < result["node_support_fraction"] < 1
    assert result["edge_support_fraction"] < 1
    assert result["supported_uv_error"]["maximum"] < 1e-7


def test_folded_and_degenerate_labels_are_counted():
    xy, xyz, material, visible = identity_sample()
    xy[4:8, 3:7, 0] = xy[4:8, 3:7, 0][:, ::-1]
    xyz[:] = 0
    result = inspect_labels(xy, xyz, material, visible)
    assert result["invalid_triangle_fraction"] > 0
    assert result["degenerate_normal_fraction"] == 1


def test_whole_frame_orientation_reversal_is_not_a_local_fold():
    xy, xyz, material, visible = identity_sample()
    xy[..., 0] = 96 - xy[..., 0]
    material[..., 0] = 1 - material[..., 0]
    result = inspect_labels(xy, xyz, material, visible)
    assert result["invalid_triangle_fraction"] == 0
    assert result["supported_uv_error"]["maximum"] < 1e-7


@pytest.mark.parametrize("fault", ["xy_nan", "uv_nan", "support_dtype", "shape"])
def test_invalid_supported_labels_fail_explicitly(fault):
    xy, xyz, material, visible = identity_sample()

    if fault == "xy_nan":
        xy[2, 2, 0] = np.nan
    elif fault == "uv_nan":
        material[30, 30, 0] = np.nan
    elif fault == "support_dtype":
        visible = visible.astype(np.float32)
    else:
        xyz = xyz[:-1]

    with pytest.raises(ValueError):
        inspect_labels(xy, xyz, material, visible)


def test_empty_support_has_no_invented_error_summary():
    xy, xyz, material, visible = identity_sample()
    visible[:] = False
    result = inspect_labels(xy, xyz, material, visible)
    assert result["node_support_fraction"] == 0
    assert result["supported_uv_error"] is None
    assert result["supported_first_order_cache_px_error"] is None


def test_statistics_reject_nonfinite_values():
    assert statistics([]) is None

    with pytest.raises(ValueError):
        statistics([0, np.nan])


def test_streaming_audit_retains_invalid_records_and_input_hashes(
    tmp_path, monkeypatch
):
    xy, xyz, material, visible = identity_sample()
    entries = []

    for index in range(2):
        path = tmp_path / f"sample-{index}.npz"
        labels = xy.copy()

        if index:
            labels[2, 2, 0] = np.nan

        np.savez(path, xy=labels, xyz=xyz, material_uv=material, visible=visible)
        entries.append(
            {
                "id": f"training-{index}",
                "source_dataset": "doc3d",
                "split": "train",
                "path": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"samples": entries}), encoding="utf-8")
    monkeypatch.setattr(
        "oneshotscan.evaluation.label_integrity.load_rgb_manifest",
        lambda path: json.loads(path.read_text()),
    )
    output = tmp_path / "report.json"
    report = audit(manifest, output)
    assert report["samples"] == 2
    assert report["groups"]["doc3d:train"]["invalid_samples"] == 1
    assert report["records"][0]["sample_sha256"] == entries[0]["sha256"]
    assert report["records"][1]["status"] == "invalid"
    assert report["qualifies_end_to_end_target"] is False
    assert (
        json.loads(output.read_text())["manifest_sha256"]
        == hashlib.sha256(manifest.read_bytes()).hexdigest()
    )

    with pytest.raises(FileExistsError):
        audit(manifest, output)


def test_streaming_audit_refuses_changed_samples_before_writing(tmp_path, monkeypatch):
    path = tmp_path / "sample.npz"
    path.write_bytes(b"changed sample")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "oneshotscan.evaluation.label_integrity.load_rgb_manifest",
        lambda path: {"samples": [{"path": "sample.npz", "sha256": "0" * 64}]},
    )
    output = tmp_path / "report.json"

    with pytest.raises(ValueError, match="changed"):
        audit(manifest, output)

    assert not output.exists()
