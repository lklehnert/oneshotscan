import json

import numpy as np
import pytest
import torch

from oneshotscan.evaluation.spline_control import (
    assess,
    draw_queries,
    physical_ratio,
    select_training_entries,
    supervision,
)


def manifest_fixture():
    entries = []

    for source in ("doc3d", "uvdoc-raw"):
        for index in range(12):
            entries.append(
                {
                    "id": f"{source}-{index}",
                    "geometry_id": f"{source}-{index // 2}",
                    "source_dataset": source,
                    "split": "train",
                }
            )

        entries.append(
            {
                "id": f"{source}-heldout",
                "geometry_id": f"{source}-heldout",
                "source_dataset": source,
                "split": "validation",
            }
        )

    return {"samples": entries}


def test_capacity_selection_balances_sources_and_uses_distinct_training_shapes():
    payload = manifest_fixture()
    selected = select_training_entries(payload)
    assert len(selected) == 8
    assert len({entry["geometry_id"] for entry in selected}) == 8
    assert all(entry["split"] == "train" for entry in selected)
    assert sum(entry["source_dataset"] == "doc3d" for entry in selected) == 4
    assert selected == select_training_entries(payload)


def test_conservative_doc3d_group_allows_distinct_training_captures():
    payload = manifest_fixture()

    for entry in payload["samples"]:
        if entry["split"] == "train" and entry["source_dataset"] == "doc3d":
            entry["geometry_id"] = "doc3d-conservative-training-only-shard"

    selected = select_training_entries(payload)
    doc3d = [entry for entry in selected if entry["source_dataset"] == "doc3d"]
    assert len(doc3d) == len({entry["id"] for entry in doc3d}) == 4
    assert len({entry["geometry_id"] for entry in doc3d}) == 1


def test_selection_does_not_count_repeated_source_pixels_as_distinct_captures():
    payload = manifest_fixture()

    for entry in payload["samples"]:
        if entry["source_dataset"] == "doc3d":
            entry["native_rgb_sha256"] = "same-source-photograph"

    with pytest.raises(ValueError, match="distinct training captures"):
        select_training_entries(payload)


def test_capacity_selection_does_not_silently_resolve_leakage():
    payload = manifest_fixture()
    payload["samples"].append(
        {
            "id": "leaked",
            "geometry_id": "doc3d-0",
            "source_dataset": "doc3d",
            "split": "validation",
        }
    )
    with pytest.raises(ValueError, match="intersects"):
        select_training_entries(payload, per_source=6)


def test_supervision_bilinear_values_and_area_are_exact_for_an_affine_map():
    v, u = torch.meshgrid(
        torch.linspace(0, 1, 13), torch.linspace(0, 1, 9), indexing="ij"
    )
    grid = torch.stack((0.2 + 0.6 * u + 0.1 * v, 0.1 + 0.8 * v), dim=-1)[None]
    queries = torch.tensor([[[0, 0], [1, 1], [0.3, 0.7]]])
    target, determinant = supervision(grid, queries)
    expected = torch.stack(
        (
            0.2 + 0.6 * queries[..., 0] + 0.1 * queries[..., 1],
            0.1 + 0.8 * queries[..., 1],
        ),
        dim=-1,
    )
    torch.testing.assert_close(target, expected)
    torch.testing.assert_close(determinant, torch.full_like(determinant, 0.48))


def test_queries_keep_all_corners_and_all_four_boundaries():
    generator = torch.Generator().manual_seed(4232)
    query = draw_queries(4, 512, generator, "cpu")
    assert query.shape == (4, 644, 2)
    assert ((query >= 0) & (query <= 1)).all()
    torch.testing.assert_close(
        query[:, -4:],
        torch.tensor([[0, 0], [1, 0], [1, 1], [0, 1]])[None].expand(4, -1, -1).float(),
    )
    for axis in (0, 1):
        assert (query[..., axis] == 0).any()
        assert (query[..., axis] == 1).any()


def test_physical_aspect_is_a_python_scalar_and_follows_material_axes():
    v, u = np.meshgrid(np.linspace(0, 3, 17), np.linspace(0, 2, 13), indexing="ij")
    xyz = np.stack((u, v, np.zeros_like(u)), axis=-1).astype(np.float32)
    ratio = physical_ratio(xyz)
    assert type(ratio) is float
    np.testing.assert_allclose(ratio, 2 / 3)
    json.dumps({"ratio": ratio}, allow_nan=False)


class IdentityModel:
    def eval(self):
        return self

    def train(self):
        return self

    def encode(self, image):
        return {"ratio": image.new_full((len(image),), 1.25)}

    def transform(self, points, encoded, *, inverse=False):
        return points, points.new_zeros(points.shape[:2])


def test_capacity_report_is_json_serializable_and_preserves_exact_predictions(tmp_path):
    v, u = torch.meshgrid(
        torch.linspace(0, 1, 89), torch.linspace(0, 1, 61), indexing="ij"
    )
    xy = torch.stack((u, v), dim=-1)[None].expand(8, -1, -1, -1)
    rgb = torch.ones(8, 3, 64, 64)
    summary = assess(
        IdentityModel(), rgb, xy, torch.full((8,), 1.25), output=tmp_path, step=2500
    )
    json.dumps(summary, allow_nan=False)
    assert summary["decoded_map_error_prepared640_px"]["maximum"] < 1e-3
    assert summary["inverse_roundtrip_material_units"]["maximum"] == 0

    with np.load(tmp_path / "predictions.npz", allow_pickle=False) as arrays:
        assert arrays["predicted_source_xy"].shape == (8, 89 * 61, 2)
