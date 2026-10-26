from dataclasses import replace
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from oneshotscan.markers.coded_reference import detect_coded_references
from oneshotscan.markers.input_encoding import (
    REFERENCE_TOKEN_COLORS,
    REFERENCE_TOKEN_PROFILE,
    encode_reference_tokens,
    input_preprocessing_receipt,
    prepare_detector_image,
)


def coded_fixture(identifiers=(0, 1, 2, 3)):
    """Numerical pixel fixture; never used to optimize detector weights."""
    image = np.ones((128, 128, 3), dtype=np.float32)
    positions = ((8, 8), (88, 8), (88, 88), (8, 88))
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    for identifier, (column, row) in zip(identifiers, positions, strict=False):
        marker = cv2.aruco.generateImageMarker(dictionary, identifier, 32)
        image[row : row + 32, column : column + 32] = marker[..., None] / 255.0

    return image


def tiny_config():
    from oneshotscan.markers.model import DetectorConfig

    return DetectorConfig(
        rows=2,
        cols=2,
        image_size=128,
        feature_channels=8,
        context_dilations=(1, 2),
        architecture="pyramid",
        reference_tokens=True,
    )


def test_tokens_come_from_pixel_ids_and_change_only_copied_code_quads():
    image = coded_fixture()
    original = image.copy()
    anchors = detect_coded_references(image)
    encoded = encode_reference_tokens(image)
    covered = np.zeros(image.shape[:2], dtype=np.uint8)

    assert {anchor.identifier for anchor in anchors} == {0, 1, 2, 3}

    for anchor in anchors:
        polygon = np.rint(anchor.corners_xy).astype(np.int32)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(mask, polygon, 1)
        covered |= mask
        expected = np.broadcast_to(
            REFERENCE_TOKEN_COLORS[anchor.identifier], encoded[mask > 0].shape
        )
        np.testing.assert_array_equal(encoded[mask > 0], expected)

    np.testing.assert_array_equal(encoded[covered == 0], original[covered == 0])
    np.testing.assert_array_equal(image, original)
    assert not np.shares_memory(encoded, image)


def test_absent_or_duplicate_pixel_ids_never_create_tokens():
    blank = np.ones((128, 128, 3), dtype=np.float32)
    duplicate = coded_fixture((0, 0))

    with pytest.raises(ValueError, match="more than once"):
        detect_coded_references(duplicate)

    np.testing.assert_array_equal(encode_reference_tokens(blank), blank)
    np.testing.assert_array_equal(encode_reference_tokens(duplicate), duplicate)


def test_prepare_detector_image_clips_only_resize_roundoff_and_validates_input():
    image = np.ones((67, 103, 3), dtype=np.float32)
    prepared = prepare_detector_image(image, 64)

    assert prepared.shape == (64, 64, 3)
    assert prepared.dtype == np.float32
    assert 0 <= prepared.min() <= prepared.max() <= 1

    with pytest.raises(ValueError, match="RGB"):
        prepare_detector_image(image[..., 0], 64)

    with pytest.raises(ValueError, match="lie in"):
        prepare_detector_image(image * 2, 64)


def test_training_item_encodes_after_photometry_without_changing_targets(monkeypatch):
    pytest.importorskip("torch")
    import oneshotscan.markers.train as train

    image = coded_fixture()
    coordinates = np.array([[40, 40], [80, 40], [40, 80], [80, 80]], dtype=float)
    dataset = object.__new__(train.GridDataset)
    dataset.config = tiny_config()
    dataset.samples = [
        train.DetectorSample(
            image=image,
            xy=coordinates,
            visible=np.ones(4, dtype=bool),
            metadata={},
        )
    ]
    dataset.entries = [{"id": "numerical-preprocessing-contract"}]
    dataset.rng = np.random.default_rng(42)
    dataset.augmentation_kind = "photometric"
    dataset.degraded_validation = False
    dataset.native_input = False

    def exposure(values, rng, *, spatial_scale_xy=(1.0, 1.0)):
        np.testing.assert_array_equal(spatial_scale_xy, [1.0, 1.0])
        return (values * 0.8 + 0.05).astype(np.float32)

    monkeypatch.setattr(train, "augment_photometry", exposure)
    item = dataset[0]
    expected = encode_reference_tokens(exposure(image, None))

    np.testing.assert_array_equal(item["image"].numpy().transpose(1, 2, 0), expected)
    np.testing.assert_array_equal(item["xy"].numpy(), coordinates.astype(np.float32))
    np.testing.assert_array_equal(image, coded_fixture())


def test_pytorch_predict_consumes_the_same_prepared_marker_pixels():
    torch = pytest.importorskip("torch")
    from oneshotscan.markers.model import TinyGridDetector, predict

    image = coded_fixture()
    model = TinyGridDetector(tiny_config()).eval()
    captured = {}

    def capture(module, arguments):
        captured["image"] = arguments[0].detach().cpu().numpy().copy()

    handle = model.stem.register_forward_pre_hook(capture)

    try:
        prediction = predict(model, image)
    finally:
        handle.remove()

    expected = prepare_detector_image(image, 128, reference_tokens=True)
    np.testing.assert_array_equal(captured["image"][0].transpose(1, 2, 0), expected)
    assert prediction["xy"].shape == (4, 2)
    assert torch.isfinite(next(model.parameters())).all()
    np.testing.assert_array_equal(image, coded_fixture())


def test_token_configuration_preserves_weights_and_legacy_checkpoint_defaults(tmp_path):
    torch = pytest.importorskip("torch")
    from oneshotscan.markers.model import (
        TinyGridDetector,
        load_checkpoint,
        save_checkpoint,
    )

    config = tiny_config()
    encoded = TinyGridDetector(config).eval()
    plain = TinyGridDetector(replace(config, reference_tokens=False)).eval()
    plain.load_state_dict(encoded.state_dict(), strict=True)
    tensor = torch.zeros(1, 3, 128, 128)

    for first, second in zip(encoded(tensor), plain(tensor), strict=True):
        torch.testing.assert_close(first, second)

    path = tmp_path / "old.pt"
    save_checkpoint(path, plain, {"purpose": "checkpoint schema contract"})
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["config"].pop("reference_tokens")
    torch.save(checkpoint, path)
    recovered, _ = load_checkpoint(path)

    assert recovered.config.reference_tokens is False

    with pytest.raises(ValueError, match="must be a boolean"):
        replace(config, reference_tokens=1)


def test_reference_token_cli_flag_is_explicit_and_default_off():
    pytest.importorskip("torch")
    from oneshotscan.cli import parser

    base = ["train", "--manifest", "unused.json", "--output", "unused"]

    assert parser().parse_args(base).reference_tokens is False
    assert parser().parse_args([*base, "--reference-tokens"]).reference_tokens is True


def test_onnx_and_integer_runtime_keep_external_preprocessing_contract(tmp_path):
    torch = pytest.importorskip("torch")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tensorflow")
    from oneshotscan.markers.export import (
        TFLiteRunner,
        export_onnx,
        export_tflite,
        validate_onnx,
    )
    from oneshotscan.markers.model import TinyGridDetector, decode_torch

    image = coded_fixture()
    model = TinyGridDetector(tiny_config()).eval()
    calibration = [
        prepare_detector_image(
            np.clip(image * gain + 0.02, 0.0, 1.0).astype(np.float32),
            128,
            reference_tokens=True,
        )[None]
        for gain in (0.7, 0.8, 0.9, 0.98)
    ]
    onnx_path = tmp_path / "tokens.onnx"
    export_onnx(model, onnx_path)
    validate_onnx(model, onnx_path, calibration[:2])
    metadata = {entry.key: entry.value for entry in onnx.load(onnx_path).metadata_props}
    receipt = json.loads(metadata["oneshotscan.input_preprocessing"])

    assert receipt["reference_token_profile"] == REFERENCE_TOKEN_PROFILE
    assert receipt["inside_neural_graph"] is False
    assert receipt == input_preprocessing_receipt(True)

    integer_path = tmp_path / "tokens.tflite"
    report = export_tflite(model, integer_path, calibration)
    runner = TFLiteRunner(integer_path)
    prepared = prepare_detector_image(image, 128, reference_tokens=True)
    output = runner(prepared[None])
    decoded = decode_torch(
        tuple(torch.from_numpy(output[name]) for name in output), model.config
    )
    prediction = runner.predict(image, model.config)

    assert report["graph_audit"]["float_tensor_count"] == 0
    assert report["graph_audit"]["integer_io"]
    np.testing.assert_array_equal(prediction["xy"], decoded["xy"][0].numpy())
    np.testing.assert_array_equal(
        prediction["confidence"], decoded["confidence"][0].numpy()
    )
    np.testing.assert_array_equal(image, coded_fixture())
