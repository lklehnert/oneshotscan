import json

import numpy as np
import pytest

from flatscan.cli import main
from flatscan.data import load_sample, read_manifest
from flatscan.grid import GridSpec, Observation
from flatscan.pipeline import restore_material, restore_projected, save_restoration
from flatscan.synthetic import generate_sample


def test_material_pipeline_resamples_only_original_pixels(tmp_path):
    spec = GridSpec(3, 3)
    source = np.random.default_rng(4).random((64, 64, 3), dtype=np.float32)
    observation = Observation(
        spec, spec.uv() * 63, np.ones(spec.count), index_verified=True
    )
    restored = restore_material(source, observation, (64, 64))
    save_restoration(tmp_path, restored)

    np.testing.assert_allclose(restored.result.image, source, atol=1e-6)
    assert restored.result.valid.all()
    assert not restored.diagnostics["metric_3d_reconstruction"]
    assert not restored.diagnostics["occluded_texture_recovery"]
    assert (tmp_path / "backward-map.npz").is_file()
    assert (tmp_path / "valid.png").is_file()


def test_projected_pipeline_triangulates_and_preserves_metric_aspect():
    spec = GridSpec(3, 3)
    sample = generate_sample(
        7,
        spec,
        image_hw=(128, 128),
        mode="projected",
        occlusion_probability=0.0,
    )

    assert sample.visible.all()

    observation = Observation(spec, sample.xy, np.ones(spec.count), index_verified=True)
    restored = restore_projected(
        sample.source_rgb,
        observation,
        sample.camera,
        sample.projector,
        sample.projector_xy,
        128,
    )

    assert restored.diagnostics["mode"] == "projected"
    assert restored.diagnostics["relative_edge_rmse"] < 0.05
    assert restored.result.valid.mean() > 0.5
    assert restored.diagnostics["coverage"] == "illuminated_grid_patch_only"


def test_projected_pipeline_rejects_missing_depth():
    spec = GridSpec(3, 3)
    sample = generate_sample(7, spec, image_hw=(128, 128), mode="projected")
    confidence = np.ones(spec.count)
    confidence[4] = 0.0
    observation = Observation(spec, sample.xy, confidence, index_verified=True)

    with pytest.raises(ValueError, match="lack reliable depth"):
        restore_projected(
            sample.source_rgb,
            observation,
            sample.camera,
            sample.projector,
            sample.projector_xy,
            128,
        )


def test_cli_generation_is_geometry_disjoint_and_reproducible(tmp_path, capsys):
    output = tmp_path / "dataset"
    status = main(
        [
            "generate",
            "--output",
            str(output),
            "--train",
            "2",
            "--validation",
            "1",
            "--test",
            "1",
            "--variants",
            "2",
            "--image-size",
            "64",
            "--rows",
            "3",
            "--cols",
            "3",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    entries = read_manifest(output / "manifest.json")
    sample = load_sample(output / entries[0]["path"])

    assert status == 0
    assert report["samples"] == 8
    assert report["geometries"] == 4
    assert sample.unshaded_rgb.shape == sample.image.shape
    assert sample.metadata["shape_seed"] == 1000


def test_small_cli_training_and_evaluation_run_end_to_end(tmp_path, capsys):
    pytest.importorskip("torch")
    output = tmp_path / "dataset"
    main(
        [
            "generate",
            "--output",
            str(output),
            "--train",
            "2",
            "--validation",
            "1",
            "--test",
            "1",
            "--image-size",
            "64",
            "--rows",
            "3",
            "--cols",
            "3",
        ]
    )
    capsys.readouterr()
    manifest = str(output / "manifest.json")
    run = tmp_path / "run"
    main(
        [
            "train",
            "--manifest",
            manifest,
            "--output",
            str(run),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--image-size",
            "64",
            "--rows",
            "3",
            "--cols",
            "3",
            "--feature-channels",
            "8",
        ]
    )
    capsys.readouterr()
    main(
        [
            "evaluate",
            "--manifest",
            manifest,
            "--checkpoint",
            str(run / "best.pt"),
            "--output",
            str(run / "test.json"),
        ]
    )
    evaluation = json.loads((run / "test.json").read_text())

    assert evaluation["split"] == "test"
    assert evaluation["summary"]["samples"] == 1
    assert evaluation["training_data_kind"] == "synthetic_smoke"


def test_projected_benchmark_records_successes_and_rejections_explicitly(
    tmp_path, capsys
):
    from flatscan.projected_evaluation import projected_benchmark

    output = tmp_path / "projected"
    main(
        [
            "generate",
            "--output",
            str(output),
            "--train",
            "0",
            "--validation",
            "0",
            "--test",
            "2",
            "--mode",
            "projected",
            "--occlusion-probability",
            "0",
            "--image-size",
            "64",
            "--rows",
            "3",
            "--cols",
            "3",
        ]
    )
    capsys.readouterr()
    report = projected_benchmark(
        output / "manifest.json", tmp_path / "report", output_width=64
    )
    summary = report["summary"]["oracle_marker_coordinates"]

    assert summary["samples"] == 2
    assert summary["successful"] + summary["rejected"] == 2
    assert report["coverage"] == "illuminated patch only"
    assert all(
        record["status"] in {"ok", "rejected"} for record in report["per_sample"]
    )
