import cv2
import numpy as np
import pytest

from oneshotscan.cli import parser
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.markers.marker_graph import MarkerGraphResult
from oneshotscan.geometry.resample import resample
from oneshotscan.markers.page_extent import _protect_interior_cells
from oneshotscan.markers.uv_pipeline import restore_uv_material


def page_fixture():
    row, column = np.meshgrid(np.arange(9), np.arange(7), indexing="ij")
    xy = np.stack((20.0 + 10 * column, 20.0 + 10 * row), axis=-1)
    rows, columns = np.array([2, 4, 6]), np.array([2, 3, 4])
    confidence = np.ones((9, 7))
    graph = MarkerGraphResult(
        xy[np.ix_(rows, columns)].reshape(-1, 2),
        np.ones(9),
        xy.copy(),
        confidence,
        np.ones((9, 7), dtype=bool),
        {},
    )
    marker = np.zeros((128, 112, 3), dtype=np.float32)
    marker[20:101, 20:81] = [0.05, 0.2, 0.8]
    source = np.ones_like(marker)
    # Four distinct content regions entirely outside the old interior rectangle.
    source[21:27, 30:71] = [1, 0, 0]
    source[94:100, 30:71] = [0, 1, 0]
    source[30:91, 21:27] = [0, 0, 1]
    source[30:91, 74:80] = [0, 0, 0]
    return source, marker, graph, rows, columns


def restore(source, marker, graph, rows, columns, **kwargs):
    return restore_uv_material(
        source,
        graph,
        rows,
        columns,
        (161, 121),
        marker_hw=source.shape[:2],
        marker_image=marker,
        **kwargs,
    )


def test_full_page_preserves_content_on_every_side_and_source_pixel_policy():
    source, marker, graph, rows, columns = page_fixture()
    original = source.copy()
    result = restore(source, marker, graph, rows, columns)
    old = restore(source, marker, graph, rows, columns, extent="interior")

    assert result.diagnostics["extent"] == "page"
    assert result.diagnostics["observed_paper_footprint_coverage"] == 1
    assert result.result.valid.all()
    assert np.count_nonzero(result.result.image[:, :, 0] < 0.1) > 100
    assert np.all(old.result.image == 1)

    for color in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]):
        assert (
            np.count_nonzero(np.linalg.norm(result.result.image - color, axis=-1) < 0.1)
            > 100
        )

    independently_sampled = resample(source, result.backward)
    np.testing.assert_array_equal(result.result.image, independently_sampled.image)
    np.testing.assert_array_equal(source, original)


def test_original_fitted_interior_is_locked_exactly_in_full_page_grid():
    source, marker, graph, rows, columns = page_fixture()
    graph.dense_xy[4, 3] = np.nan
    graph.dense_confidence[4, 3] = 0
    page = restore(source, marker, graph, rows, columns)
    old = restore(source, marker, graph, rows, columns, extent="interior")
    grid = page.fitted_xy.reshape(9, 7, 2)

    np.testing.assert_array_equal(grid[2:7, 2:5].reshape(-1, 2), old.fitted_xy)
    assert page.backward.support[80, 60] == 0


@pytest.mark.parametrize("side", ["top", "bottom", "left", "right"])
def test_camera_truncated_edges_fail_instead_of_silently_cropping(side):
    source, marker, graph, rows, columns = page_fixture()

    if side == "top":
        marker[:21, 20:81] = [0.05, 0.2, 0.8]
    elif side == "bottom":
        marker[100:, 20:81] = [0.05, 0.2, 0.8]
    elif side == "left":
        marker[20:101, :21] = [0.05, 0.2, 0.8]
    else:
        marker[20:101, 80:] = [0.05, 0.2, 0.8]

    with pytest.raises(ValueError, match="touches the camera frame"):
        restore(source, marker, graph, rows, columns)


def test_blank_mask_missing_pixels_and_unsupported_extent_fail_explicitly():
    source, marker, graph, rows, columns = page_fixture()

    with pytest.raises(ValueError, match="boundary is not visible"):
        restore(source, np.zeros_like(marker), graph, rows, columns)

    with pytest.raises(ValueError, match="registered marker RGB pixels"):
        restore(source, None, graph, rows, columns)

    with pytest.raises(ValueError, match="Extent"):
        restore(source, marker, graph, rows, columns, extent="automatic-crop")

    graph.dense_reference_verified[:3] = False

    with pytest.raises(ValueError, match="independently referenced|all four sides"):
        restore(source, marker, graph, rows, columns)


def test_curved_boundary_between_grid_vertices_is_included():
    source, marker, graph, rows, columns = page_fixture()
    # A visible outward bulge between adjacent nominal boundary nodes.
    polygon = np.array(
        [[20, 20], [30, 20], [35, 14], [40, 20], [80, 20], [80, 100], [20, 100]],
        dtype=np.int32,
    )
    marker[:] = 0
    cv2.fillPoly(marker, [polygon], (0.05, 0.2, 0.8))
    result = restore(source, marker, graph, rows, columns)

    assert result.backward.xy[0, :, 1].min() <= 14
    assert result.diagnostics["observed_paper_footprint_coverage"] >= 0.999
    assert result.result.valid.all()


def test_folded_surface_keeps_inner_geometry_and_includes_full_extent():
    source, marker, graph, rows, columns = page_fixture()
    row, column = np.meshgrid(np.arange(9), np.arange(7), indexing="ij")
    graph.dense_xy[:, :, 0] += np.where(column > 3, (column - 3) * -2, 0)
    graph.dense_xy[:, :, 1] += np.maximum(column - 3, 0) * 1.5
    polygon = graph.dense_xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    marker[:] = 0
    cv2.fillPoly(marker, [np.rint(polygon).astype(np.int32)], (0.05, 0.2, 0.8))
    page = restore(source, marker, graph, rows, columns)
    old = restore(source, marker, graph, rows, columns, extent="interior")

    np.testing.assert_array_equal(
        page.fitted_xy.reshape(9, 7, 2)[2:7, 2:5].reshape(-1, 2), old.fitted_xy
    )
    assert page.diagnostics["observed_paper_footprint_coverage"] >= 0.999


def test_cli_defaults_to_page_and_preserves_explicit_legacy_extent():
    required = [
        "infer-uvdoc",
        "--checkpoint",
        "a",
        "--image",
        "b",
        "--source",
        "c",
        "--output",
        "d",
    ]

    assert parser().parse_args(required).extent == "page"
    assert parser().parse_args([*required, "--extent", "interior"]).extent == "interior"


def test_cli_passes_marker_pixels_and_full_page_extent_to_restoration(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    from types import SimpleNamespace

    import oneshotscan.markers.model
    import oneshotscan.pipeline.restoration
    import oneshotscan.markers.quality
    import oneshotscan.markers.uv_pipeline
    import oneshotscan.data.uvdoc
    from oneshotscan.cli import main

    source, marker, graph, rows, columns = page_fixture()
    received = {}
    model = SimpleNamespace(
        config=SimpleNamespace(topology_output="global", spec=GridSpec(3, 3))
    )

    def read_pixels(path):
        return marker if path == "marker.png" else source

    def restore_spy(
        rgb, observed, selected_rows, selected_columns, output_hw, **kwargs
    ):
        received.update(rgb=rgb, graph=observed, output_hw=output_hw, **kwargs)
        return SimpleNamespace(diagnostics={"extent": kwargs["extent"]})

    monkeypatch.setattr("oneshotscan.cli.read_rgb", read_pixels)
    monkeypatch.setattr(
        "oneshotscan.markers.model.load_checkpoint",
        lambda path: (model, {"mode": "material"}),
    )
    monkeypatch.setattr(
        "oneshotscan.markers.model.predict",
        lambda model, image: {"xy": np.zeros((9, 2))},
    )
    monkeypatch.setattr(
        "oneshotscan.markers.quality.refine_uv_prediction",
        lambda *args, **kwargs: (graph, [], []),
    )
    monkeypatch.setattr(
        "oneshotscan.data.uvdoc.interior_lattice", lambda spec: (rows, columns)
    )
    monkeypatch.setattr(
        "oneshotscan.markers.uv_pipeline.restore_uv_material", restore_spy
    )
    monkeypatch.setattr(
        "oneshotscan.pipeline.restoration.save_restoration", lambda *args: None
    )
    monkeypatch.setattr("oneshotscan.cli.write_json", lambda *args: None)
    main(
        [
            "infer-uvdoc",
            "--checkpoint",
            "unused",
            "--image",
            "marker.png",
            "--source",
            "source.png",
            "--output",
            str(tmp_path / "scan"),
            "--canonical-orientation",
        ]
    )

    assert received["extent"] == "page"
    assert received["output_hw"] == (881, 601)
    assert received["marker_image"] is marker
    assert received["rgb"] is source
    assert received["graph"] is graph


def test_new_collar_cannot_silently_white_out_a_previously_valid_interior():
    _, _, graph, _, _ = page_fixture()
    grid = graph.dense_xy.copy()
    region = np.s_[2:7, 2:5]
    _protect_interior_cells(grid, region)
    # A disconnected-looking return leg has positive local orientation but
    # overlaps valid core cells. Extending it must fail, not erase core pixels.
    grid[:, 5, 0] = 40
    grid[:, 6, 0] = 50

    with pytest.raises(ValueError, match="collar overlaps the fitted interior"):
        _protect_interior_cells(grid, region)
