import numpy as np
import pytest

from oneshotscan.markers.marker_graph import MarkerGraphResult
from oneshotscan.markers.uv_pipeline import restore_uv_material


def fixture():
    row, column = np.meshgrid(np.arange(9), np.arange(7), indexing="ij")
    xy = np.stack((20.0 + 10 * column, 10.0 + 10 * row), axis=-1)
    rows = np.array([1, 4, 7])
    columns = np.array([1, 3, 5])
    confidence = np.ones((9, 7))
    graph = MarkerGraphResult(
        xy[np.ix_(rows, columns)].reshape(-1, 2),
        np.ones(9),
        xy,
        confidence,
        np.ones((9, 7), dtype=bool),
        {},
    )
    y, x = np.mgrid[:128, :128]
    source = np.stack((x / 127, y / 127, (x + y) / 254), axis=-1)
    return source, graph, rows, columns


def test_uv_restoration_resamples_original_pixels_without_an_image_generator():
    source, graph, rows, columns = fixture()
    restored = restore_uv_material(
        source, graph, rows, columns, (61, 41), marker_hw=(128, 128), extent="interior"
    )

    assert restored.result.valid.all()
    np.testing.assert_allclose(restored.result.image, source[20:81, 30:71], atol=1e-7)
    assert restored.diagnostics["metric_3d_reconstruction"] is False
    assert restored.diagnostics["reference_proves_local_edges"] is False


def test_unreferenced_periodic_consensus_is_not_used_for_restoration():
    source, graph, rows, columns = fixture()
    graph.dense_reference_verified[:] = False

    with pytest.raises(ValueError, match="independently referenced"):
        restore_uv_material(
            source,
            graph,
            rows,
            columns,
            (61, 41),
            marker_hw=(128, 128),
            extent="interior",
        )


def test_missing_node_is_imputed_without_becoming_an_observation():
    source, graph, rows, columns = fixture()
    graph.dense_xy[4, 3] = np.nan
    graph.dense_confidence[4, 3] = 0
    restored = restore_uv_material(
        source, graph, rows, columns, (61, 41), marker_hw=(128, 128), extent="interior"
    )

    assert restored.diagnostics["imputed_nodes"] == 1
    assert restored.backward.support[30, 20] == 0
    np.testing.assert_allclose(restored.result.image, source[20:81, 30:71], atol=1e-7)


def test_mismatched_source_and_marker_dimensions_are_rejected():
    source, graph, rows, columns = fixture()

    with pytest.raises(ValueError, match="registered dimensions"):
        restore_uv_material(
            source,
            graph,
            rows,
            columns,
            (61, 41),
            marker_hw=(64, 64),
            extent="interior",
        )


def test_coordinate_line_metrics_measure_inverted_annotation_lines():
    from oneshotscan.geometry.interpolation import dense_backward_map
    from oneshotscan.geometry.grid import GridSpec
    from oneshotscan.markers.uv_evaluation import _material_line_metrics

    _, graph, _, _ = fixture()
    backward = dense_backward_map(
        GridSpec(9, 7), graph.dense_xy.reshape(-1, 2), (81, 61)
    )
    metrics = _material_line_metrics(backward, graph.dense_xy)

    assert metrics["point_coverage"] == 1.0
    assert metrics["horizontal_usable_lines"] == 9
    assert metrics["vertical_usable_lines"] == 7
    assert metrics["horizontal_std_output_px"] < 1e-6
    assert metrics["vertical_std_output_px"] < 1e-6


def test_uvdoc_cli_rejects_unsupplied_orientation_before_reading_files(capsys):
    from oneshotscan.cli import main

    with pytest.raises(SystemExit) as raised:
        main(
            [
                "infer-uvdoc",
                "--checkpoint",
                "absent.pt",
                "--image",
                "absent-uv.png",
                "--source",
                "absent-rgb.png",
                "--output",
                "unused",
            ]
        )

    assert raised.value.code == 2
    assert "externally known capture orientation" in capsys.readouterr().err
