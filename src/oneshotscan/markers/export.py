"""Verified ONNX and full-integer TFLite export of the same trained detector."""

import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from oneshotscan.data.io import write_json
from oneshotscan.geometry.grid import resize_points
from oneshotscan.markers.input_encoding import (
    encode_reference_tokens,
    input_preprocessing_receipt,
    prepare_detector_image,
)
from oneshotscan.markers.model import (
    ConvNorm,
    DetectorConfig,
    TinyGridDetector,
    decode_torch,
    load_checkpoint,
)
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.markers.train import (
    GridDataset,
    validate_checkpoint_manifest,
    validate_checkpoint_split,
)

OUTPUT_NAMES = ("heatmaps", "offsets", "confidence_logits", "neighbors")


def export_onnx(model: TinyGridDetector, path: str | Path) -> None:
    import onnx

    model.eval()
    size = model.config.image_size
    example = torch.zeros(1, 3, size, size)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        example,
        str(path),
        opset_version=17,
        input_names=["image"],
        output_names=list(OUTPUT_NAMES),
        do_constant_folding=True,
        dynamo=False,
    )
    graph = onnx.load(str(path))
    preprocessing = graph.metadata_props.add()
    preprocessing.key = "oneshotscan.input_preprocessing"
    preprocessing.value = json.dumps(
        input_preprocessing_receipt(model.config.reference_tokens), sort_keys=True
    )
    onnx.checker.check_model(graph)
    onnx.save(graph, str(path))


def _numpy_output(model: TinyGridDetector, image_nhwc: np.ndarray) -> dict:
    image_nchw = np.ascontiguousarray(image_nhwc.transpose(0, 3, 1, 2))

    with torch.no_grad():
        output = model(torch.from_numpy(image_nchw))

    return {
        name: tensor.detach().cpu().numpy()
        for name, tensor in zip(OUTPUT_NAMES, output, strict=True)
    }


def _maximum_errors(first: dict, second: dict) -> dict:
    errors = {}

    for name in OUTPUT_NAMES:
        if first[name].shape != second[name].shape:
            raise ValueError(f"Export output shape mismatch: {name}")

        if not np.isfinite(first[name]).all() or not np.isfinite(second[name]).all():
            raise ValueError(f"Export contains nonfinite output values: {name}")

        errors[name] = float(np.max(np.abs(first[name] - second[name])))

    return errors


def validate_onnx(
    model: TinyGridDetector,
    path: str | Path,
    images_nhwc: list[np.ndarray],
    *,
    tolerance: float = 2e-4,
) -> dict:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    maxima = {name: 0.0 for name in OUTPUT_NAMES}

    for image in images_nhwc:
        expected = _numpy_output(model, image)
        input_array = np.ascontiguousarray(image.transpose(0, 3, 1, 2))
        actual = dict(
            zip(
                OUTPUT_NAMES,
                session.run(list(OUTPUT_NAMES), {"image": input_array}),
                strict=True,
            )
        )
        errors = _maximum_errors(expected, actual)
        maxima = {name: max(maxima[name], errors[name]) for name in OUTPUT_NAMES}

    if not images_nhwc or max(maxima.values()) > tolerance:
        raise ValueError(f"ONNX parity failed: maximum absolute errors {maxima}")

    return {
        "samples": len(images_nhwc),
        "max_absolute_errors": maxima,
        "tolerance": tolerance,
    }


def build_tensorflow_module(model: TinyGridDetector):
    """Mirror the small graph, folding BN and preserving PyTorch padding exactly."""
    import tensorflow as tf

    model.eval()
    config = model.config

    def folded_convolution(layer: ConvNorm) -> dict:
        convolution = layer.conv
        normalization = layer.norm
        weight = convolution.weight.detach().cpu().numpy()
        gamma = normalization.weight.detach().cpu().numpy()
        variance = normalization.running_var.detach().cpu().numpy()
        mean = normalization.running_mean.detach().cpu().numpy()
        beta = normalization.bias.detach().cpu().numpy()
        scale = gamma / np.sqrt(variance + normalization.eps)
        weight = weight * scale[:, None, None, None]
        bias = beta - mean * scale
        depthwise = (
            convolution.groups == convolution.in_channels and convolution.groups > 1
        )

        if depthwise:
            kernel = weight.transpose(2, 3, 0, 1)
        else:
            kernel = weight.transpose(2, 3, 1, 0)

        return {
            "kernel": tf.constant(kernel.astype(np.float32)),
            "bias": tf.constant(bias.astype(np.float32)),
            "padding": convolution.padding[0],
            "stride": convolution.stride[0],
            "dilation": convolution.dilation[0],
            "depthwise": depthwise,
        }

    def head_convolution(layer) -> dict | None:
        if layer is None:
            return None

        kernel = layer.weight.detach().cpu().numpy().transpose(2, 3, 1, 0)
        bias = layer.bias.detach().cpu().numpy()
        return {"kernel": tf.constant(kernel), "bias": tf.constant(bias)}

    def linear(layer) -> dict | None:
        if layer is None:
            return None

        return {
            "kernel": tf.constant(layer.weight.detach().cpu().numpy().T),
            "bias": tf.constant(layer.bias.detach().cpu().numpy()),
        }

    def separable(block) -> dict:
        return {
            "depthwise": folded_convolution(block.depthwise),
            "pointwise": folded_convolution(block.pointwise),
            "residual": block.residual,
        }

    class TensorFlowDetector(tf.Module):
        def __init__(self):
            super().__init__()
            self.stem = folded_convolution(model.stem)
            self.downsample = [separable(block) for block in model.downsample]
            self.context = [separable(block) for block in model.context]
            self.pyramid_fusion = (
                folded_convolution(model.pyramid_fusion)
                if model.pyramid_fusion is not None
                else None
            )
            self.pyramid_refine = (
                separable(model.pyramid_refine)
                if model.pyramid_refine is not None
                else None
            )
            self.fusion = folded_convolution(model.fusion)
            self.detail_stem = (
                folded_convolution(model.detail_stem)
                if model.detail_stem is not None
                else None
            )
            self.detail_downsample = (
                separable(model.detail_downsample)
                if model.detail_downsample is not None
                else None
            )
            self.detail_projection = head_convolution(model.detail_projection)
            self.heatmap = head_convolution(model.heatmap_head)
            self.offset = head_convolution(model.offset_head)
            self.confidence = (
                head_convolution(model.confidence_head)
                if config.architecture == "pyramid"
                else linear(model.confidence_head)
            )
            self.topology = (
                head_convolution(model.topology_head)
                if config.topology_output != "global"
                else linear(model.topology_head)
            )
            self.anchor = linear(model.anchor_head)
            self.coordinates = tf.constant(
                model.coordinates.detach().cpu().numpy().transpose(0, 2, 3, 1)
            )
            self.anchor_coordinates = tf.constant(
                model.anchor_coordinates.detach().cpu().numpy().transpose(1, 2, 0),
                tf.float32,
            )

        def apply_convolution(self, feature, layer):
            padding = layer["padding"]

            if padding:
                feature = tf.pad(
                    feature, [[0, 0], [padding, padding], [padding, padding], [0, 0]]
                )

            stride = layer["stride"]
            dilation = layer["dilation"]

            if layer["depthwise"]:
                feature = tf.nn.depthwise_conv2d(
                    feature,
                    layer["kernel"],
                    strides=[1, stride, stride, 1],
                    padding="VALID",
                    dilations=[dilation, dilation],
                )
            else:
                feature = tf.nn.conv2d(
                    feature,
                    layer["kernel"],
                    strides=[1, stride, stride, 1],
                    padding="VALID",
                    dilations=[1, dilation, dilation, 1],
                )

            return tf.nn.relu6(tf.nn.bias_add(feature, layer["bias"]))

        def apply_separable(self, feature, block):
            residual = feature
            feature = self.apply_convolution(feature, block["depthwise"])
            feature = self.apply_convolution(feature, block["pointwise"])

            if block["residual"]:
                feature = tf.clip_by_value(feature + residual, 0.0, 6.0)

            return feature

        def apply_head(self, feature, layer):
            return tf.nn.bias_add(
                tf.nn.conv2d(feature, layer["kernel"], strides=1, padding="VALID"),
                layer["bias"],
            )

        @tf.function(
            input_signature=[
                tf.TensorSpec(
                    [1, config.image_size, config.image_size, 3],
                    tf.float32,
                    name="image",
                )
            ]
        )
        def serve(self, image):
            context_image = image

            if config.global_image_size is not None:
                context_image = tf.image.resize(
                    image,
                    [config.global_image_size, config.global_image_size],
                    method="bilinear",
                )

            feature = self.apply_convolution(context_image, self.stem)
            fine_feature = self.apply_separable(feature, self.downsample[0])
            feature = self.apply_separable(fine_feature, self.downsample[1])

            for block in self.context:
                feature = self.apply_separable(feature, block)

            if self.pyramid_fusion is not None:
                upsampled = tf.image.resize(
                    feature,
                    [config.context_head_size, config.context_head_size],
                    method="bilinear",
                )
                feature = tf.concat((fine_feature, upsampled), axis=-1)
                feature = self.apply_convolution(feature, self.pyramid_fusion)
                feature = self.apply_separable(feature, self.pyramid_refine)

            feature = tf.concat((feature, self.coordinates), axis=-1)
            feature = self.apply_convolution(feature, self.fusion)

            if self.detail_stem is not None:
                detail = self.apply_convolution(image, self.detail_stem)
                detail = self.apply_separable(detail, self.detail_downsample)
                feature = tf.image.resize(
                    feature,
                    [config.head_size, config.head_size],
                    method="bilinear",
                )
                feature = tf.clip_by_value(
                    feature + self.apply_head(detail, self.detail_projection), 0.0, 6.0
                )

            heatmap = self.apply_head(feature, self.heatmap)
            anchors = None

            if self.anchor is not None:
                factor = config.head_size // 4
                spatial = tf.nn.avg_pool2d(feature, factor, factor, padding="VALID")
                spatial = tf.reshape(tf.transpose(spatial, [0, 3, 1, 2]), [1, -1])
                anchors = tf.linalg.matmul(spatial, self.anchor["kernel"])
                anchors = tf.reshape(
                    anchors + self.anchor["bias"], [1, config.spec.count, 2]
                )
                sigma = (
                    config.anchor_sigma_cells * config.head_stride / config.image_size
                )
                coordinates = tf.reshape(
                    self.anchor_coordinates,
                    [1, config.head_size, config.head_size, 2],
                )
                expanded = tf.reshape(anchors, [config.spec.count, 1, 1, 2])
                delta = (coordinates - expanded) / sigma
                delta = tf.clip_by_value(delta, -3.0, 3.0)
                # Keep broadcast arithmetic four-dimensional and use integer
                # MUL lowering instead of the converter's float-only SQUARE.
                penalty = 0.5 * tf.reduce_sum(tf.multiply(delta, delta), axis=-1)
                penalty = tf.reshape(
                    tf.transpose(penalty, [1, 2, 0]),
                    [1, config.head_size, config.head_size, config.spec.count],
                )
                heatmap = heatmap - penalty

            if config.heatmap_floor is not None:
                heatmap = tf.maximum(heatmap, config.heatmap_floor)

            pooled = tf.reduce_mean(feature, axis=(1, 2))

            if config.architecture == "pyramid":
                confidence_field = self.apply_head(feature, self.confidence)
                flat_heatmap = tf.reshape(
                    tf.transpose(heatmap, [0, 3, 1, 2]), [1, config.spec.count, -1]
                )
                peak_indices = tf.argmax(flat_heatmap, axis=-1, output_type=tf.int32)
                flat_confidence = tf.reshape(
                    tf.transpose(confidence_field, [0, 3, 1, 2]),
                    [1, config.spec.count, -1],
                )
                confidence = tf.gather(
                    flat_confidence, peak_indices, axis=2, batch_dims=2
                )
            else:
                confidence = tf.linalg.matmul(pooled, self.confidence["kernel"])
                confidence = confidence + self.confidence["bias"]

            confidence = (
                confidence / config.confidence_temperature + config.confidence_bias
            )

            if config.confidence_output == "probability":
                confidence = tf.math.sigmoid(confidence)

            if self.offset is None:
                if config.architecture == "pyramid":
                    offsets = tf.zeros_like(heatmap[:, :, :, :2])
                else:
                    offsets = tf.zeros_like(tf.repeat(heatmap, 2, axis=-1))
            else:
                offsets = 0.5 * tf.math.tanh(self.apply_head(feature, self.offset))

            if self.topology is None:
                neighbors = tf.zeros([1, config.spec.count, 4], dtype=tf.float32)
            elif config.topology_output == "dense-pitch":
                neighbors = tf.transpose(
                    self.apply_head(feature, self.topology), [0, 3, 1, 2]
                )
            elif config.topology_output == "local-pitch":
                local_field = self.apply_head(feature, self.topology)
                local_field = tf.reshape(
                    tf.transpose(local_field, [0, 3, 1, 2]), [1, 4, -1]
                )
                neighbors = tf.gather(local_field, peak_indices, axis=2, batch_dims=1)
                neighbors = tf.transpose(neighbors, [0, 2, 1])
            else:
                neighbors = tf.linalg.matmul(pooled, self.topology["kernel"])
                neighbors = neighbors + self.topology["bias"]
                neighbors = tf.reshape(neighbors, [1, config.spec.count, 4])

            if anchors is not None:
                neighbors = tf.concat((neighbors, anchors), axis=-1)

            return {
                "heatmaps": tf.transpose(heatmap, [0, 3, 1, 2]),
                "offsets": tf.transpose(offsets, [0, 3, 1, 2]),
                "confidence_logits": confidence,
                "neighbors": neighbors,
            }

    return TensorFlowDetector()


def export_tflite(
    model: TinyGridDetector,
    path: str | Path,
    representative_images: list[np.ndarray],
    *,
    float_parity_tolerance: float = 2e-4,
) -> dict:
    import tensorflow as tf

    if not representative_images:
        raise ValueError(
            "Full integer quantization requires representative training images"
        )

    module = build_tensorflow_module(model)
    maxima = {name: 0.0 for name in OUTPUT_NAMES}

    for image in representative_images[:4]:
        expected = _numpy_output(model, image)
        mirrored = {name: value.numpy() for name, value in module.serve(image).items()}
        errors = _maximum_errors(expected, mirrored)
        maxima = {name: max(maxima[name], errors[name]) for name in OUTPUT_NAMES}

    if max(maxima.values()) > float_parity_tolerance:
        raise ValueError(f"TensorFlow mirror parity failed: {maxima}")

    def representative():
        for image in representative_images:
            yield [image.astype(np.float32)]

    with tempfile.TemporaryDirectory(prefix="flatscan-export-") as temporary:
        tf.saved_model.save(
            module,
            temporary,
            signatures={"serving_default": module.serve.get_concrete_function()},
        )
        converter = tf.lite.TFLiteConverter.from_saved_model(temporary)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        encoded = converter.convert()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded)
    runner = TFLiteRunner(path)
    audit = runner.audit()

    if not audit["integer_io"] or audit["float_tensor_count"]:
        raise ValueError(f"Export is not a full-integer graph: {audit}")

    return {
        "tensorflow_mirror_max_absolute_errors": maxima,
        "float_parity_tolerance": float_parity_tolerance,
        "representative_images": len(representative_images),
        "graph_audit": audit,
    }


class TFLiteRunner:
    def __init__(self, path: str | Path, *, threads: int = 2):
        import tensorflow as tf

        if threads < 1:
            raise ValueError("Interpreter thread count must be positive")

        self.model_path = str(path)
        self.threads = threads
        self.interpreter = tf.lite.Interpreter(
            model_path=self.model_path, num_threads=threads
        )
        self.interpreter.allocate_tensors()
        self.signature = self.interpreter.get_signature_runner("serving_default")
        self.input_detail = self.signature.get_input_details()["image"]
        self.output_details = self.signature.get_output_details()

    @staticmethod
    def quantize(values: np.ndarray, detail: dict) -> np.ndarray:
        if detail["dtype"] == np.float32:
            return values.astype(np.float32)

        scale, zero_point = detail["quantization"]

        if scale <= 0.0:
            raise ValueError("Integer tensor has no usable quantization scale")

        limits = np.iinfo(detail["dtype"])
        encoded = np.rint(values / scale + zero_point)
        return np.clip(encoded, limits.min, limits.max).astype(detail["dtype"])

    @staticmethod
    def dequantize(values: np.ndarray, detail: dict) -> np.ndarray:
        if detail["dtype"] == np.float32:
            return values

        scale, zero_point = detail["quantization"]
        return (values.astype(np.float32) - zero_point) * scale

    def __call__(self, image_nhwc: np.ndarray) -> dict:
        encoded = self.quantize(image_nhwc, self.input_detail)
        output = self.signature(image=encoded)
        return {
            name: self.dequantize(output[name], self.output_details[name])
            for name in OUTPUT_NAMES
        }

    def predict(self, image: np.ndarray, config: DetectorConfig) -> dict:
        image = as_float_image(image)

        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("Integer detector inference requires RGB input")

        size = config.image_size
        resized = prepare_detector_image(
            image, size, reference_tokens=config.reference_tokens
        )
        output = self(resized[None])
        tensors = tuple(torch.from_numpy(output[name]) for name in OUTPUT_NAMES)
        decoded = decode_torch(tensors, config)
        prediction = {name: value[0].numpy() for name, value in decoded.items()}
        prediction["xy"] = resize_points(
            prediction["xy"], (size, size), image.shape[:2]
        )
        neighbor_scale = np.array(image.shape[1::-1]) / size
        prediction["neighbors_px"] = (
            prediction["neighbors_px"].reshape(-1, 2, 2) * neighbor_scale
        )
        prediction["neighbor_semantics"] = config.topology_output

        if "pitch_field_px" in prediction:
            prediction["pitch_field_px"] *= np.tile(neighbor_scale, 2)[:, None, None]

        if "anchors_px" in prediction:
            prediction["anchors_px"] = resize_points(
                prediction["anchors_px"], (size, size), image.shape[:2]
            )

        return prediction

    def audit(self) -> dict:
        details = self.interpreter.get_tensor_details()
        input_details = self.interpreter.get_input_details()
        output_details = self.interpreter.get_output_details()
        return {
            "integer_io": all(
                detail["dtype"] == np.int8 for detail in input_details + output_details
            ),
            "float_tensor_count": sum(
                np.issubdtype(detail["dtype"], np.floating) for detail in details
            ),
            "input_shape": self.input_detail["shape"].tolist(),
            "input_layout": "NHWC",
            "output_layout": "NCHW heatmaps/offsets; BN confidence; BNC neighbors",
            "signature": "serving_default",
            "input_quantization": list(self.input_detail["quantization"]),
            "output_quantization": {
                name: list(detail["quantization"])
                for name, detail in self.output_details.items()
            },
        }

    def benchmark(
        self, image_nhwc: np.ndarray, *, warmup: int = 5, repeats: int = 30
    ) -> dict:
        if min(warmup, repeats) < 1:
            raise ValueError("Benchmark limits must be positive")

        import tensorflow as tf

        # SignatureRunner leases the original interpreter wrapper. A separate
        # instance keeps direct invoke() within the public lifetime contract.
        interpreter = tf.lite.Interpreter(
            model_path=self.model_path, num_threads=self.threads
        )
        interpreter.allocate_tensors()
        input_detail = interpreter.get_input_details()[0]
        encoded = self.quantize(image_nhwc, input_detail)
        interpreter.set_tensor(input_detail["index"], encoded)

        for _ in range(warmup):
            interpreter.invoke()

        milliseconds = []

        for _ in range(repeats):
            started = time.perf_counter_ns()
            interpreter.invoke()
            milliseconds.append((time.perf_counter_ns() - started) / 1e6)

        return {
            "runtime": "tensorflow-lite-cpu",
            "median_ms": float(np.median(milliseconds)),
            "p95_ms": float(np.quantile(milliseconds, 0.95)),
            "warmup": warmup,
            "repeats": repeats,
            "scope": "interpreter.invoke only; excludes tensor I/O and decoding",
            "mobile_hardware": False,
        }


def quantization_drift(
    model: TinyGridDetector,
    runner: TFLiteRunner,
    images_nhwc: list[np.ndarray],
) -> dict:
    coordinate_errors = []
    accepted_coordinate_errors = []
    confidence_errors = []
    acceptance_changes = []
    output_maxima = {name: 0.0 for name in OUTPUT_NAMES}

    for image in images_nhwc:
        expected = _numpy_output(model, image)
        quantized = runner(image)
        errors = _maximum_errors(expected, quantized)
        output_maxima = {
            name: max(output_maxima[name], errors[name]) for name in OUTPUT_NAMES
        }
        float_output = tuple(torch.from_numpy(expected[name]) for name in OUTPUT_NAMES)
        quantized_output = tuple(
            torch.from_numpy(quantized[name]) for name in OUTPUT_NAMES
        )
        first = decode_torch(float_output, model.config)
        second = decode_torch(quantized_output, model.config)
        distance = torch.linalg.vector_norm(first["xy"] - second["xy"], dim=-1)
        float_accepted = first["confidence"] >= 0.5
        integer_accepted = second["confidence"] >= 0.5
        accepted = float_accepted | integer_accepted
        coordinate_errors.extend(distance.ravel().tolist())
        accepted_coordinate_errors.extend(distance[accepted].ravel().tolist())
        acceptance_changes.extend((float_accepted != integer_accepted).ravel().tolist())
        confidence_errors.extend(
            torch.abs(first["confidence"] - second["confidence"]).ravel().tolist()
        )

    if not coordinate_errors:
        raise ValueError("Quantization validation requires held-out images")

    p95 = float(np.quantile(coordinate_errors, 0.95))
    maximum = float(np.max(coordinate_errors))
    confidence_mae = float(np.mean(confidence_errors))
    acceptance_change_rate = float(np.mean(acceptance_changes))
    passes = (
        p95 <= 1.0
        and maximum <= 8.0
        and confidence_mae <= 0.03
        and acceptance_change_rate <= 0.01
    )
    return {
        "images": len(images_nhwc),
        "nodes": len(coordinate_errors),
        "coordinate_median_drift_px": float(np.median(coordinate_errors)),
        "coordinate_p95_drift_px": p95,
        "coordinate_p99_drift_px": float(np.quantile(coordinate_errors, 0.99)),
        "coordinate_max_drift_px": maximum,
        "coordinate_drift_over_3px_count": int(
            np.sum(np.asarray(coordinate_errors) > 3.0)
        ),
        "accepted_union_max_drift_px": (
            float(np.max(accepted_coordinate_errors))
            if accepted_coordinate_errors
            else None
        ),
        "accepted_union_p95_drift_px": (
            float(np.quantile(accepted_coordinate_errors, 0.95))
            if accepted_coordinate_errors
            else None
        ),
        "acceptance_change_rate": acceptance_change_rate,
        "confidence_mae": confidence_mae,
        "max_absolute_output_errors": output_maxima,
        "quality_gate": "pass" if passes else "fail",
        "quality_gate_limits": {
            "coordinate_p95_px": 1.0,
            "coordinate_max_px": 8.0,
            "confidence_mae": 0.03,
            "acceptance_change_rate": 0.01,
        },
        "tail_scope": "all nominal outputs, including rejected nodes",
        "coordinate_frame": "configured detector input pixels",
    }


def representative_indices(sample_count: int, limit: int) -> np.ndarray:
    if min(sample_count, limit) < 1:
        raise ValueError("Representative selection needs positive counts")

    return np.linspace(0, sample_count - 1, min(sample_count, limit), dtype=int)


def occluded_representative(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Cover a training capture to calibrate low-confidence activation ranges."""
    result = image.copy()
    height, width = result.shape[1:3]
    occluder_h = int(height * rng.uniform(0.65, 0.95))
    occluder_w = int(width * rng.uniform(0.65, 0.95))
    top = 0 if rng.random() < 0.5 else height - occluder_h
    left = 0 if rng.random() < 0.5 else width - occluder_w
    result[:, top : top + occluder_h, left : left + occluder_w] = rng.uniform(
        0.0, 0.08, size=(1, 1, 1, 3)
    )
    result *= rng.uniform(0.6, 1.2)
    return np.clip(result, 0.0, 1.0).astype(np.float32)


def export_checkpoint(
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    output_directory: str | Path,
    *,
    representative_count: int = 64,
    validation_count: int = 8,
    augment_representatives: bool = False,
    overwrite: bool = False,
) -> dict:
    if min(representative_count, validation_count) < 1:
        raise ValueError("Representative and validation sample counts must be positive")

    model, metadata = load_checkpoint(checkpoint_path)
    validate_checkpoint_manifest(metadata, manifest_path)
    native_input = metadata.get("training", {}).get("native_input", False)
    training = GridDataset(
        manifest_path, "train", model.config, native_input=native_input
    )
    validation = GridDataset(
        manifest_path, "validation", model.config, native_input=native_input
    )
    validate_checkpoint_split(metadata, validation.entries, "validation")

    if not len(training) or not len(validation):
        raise ValueError(
            "Export needs representative training and held-out validation data"
        )

    def images(dataset: GridDataset, limit: int) -> tuple[list[np.ndarray], list[str]]:
        size = model.config.image_size
        indices = representative_indices(len(dataset), limit)
        values = [
            prepare_detector_image(dataset.samples[index].image, size)[None].astype(
                np.float32
            )
            for index in indices
        ]
        identifiers = [dataset.entries[index]["id"] for index in indices]
        return values, identifiers

    representative, representative_ids = images(training, representative_count)
    held_out, held_out_ids = images(validation, validation_count)
    representative_transforms = ["identity"] * len(representative)

    if augment_representatives:
        rng = np.random.default_rng(2026)
        degraded = [occluded_representative(image, rng) for image in representative]
        representative.extend(degraded)
        representative_ids.extend(representative_ids.copy())
        representative_transforms.extend(["corner-occlusion+gain"] * len(degraded))

    if model.config.reference_tokens:
        representative = [
            encode_reference_tokens(image[0])[None] for image in representative
        ]
        held_out = [encode_reference_tokens(image[0])[None] for image in held_out]

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    onnx_path = output_directory / "detector.onnx"
    tflite_path = output_directory / "detector.int8.tflite"

    if not overwrite and (onnx_path.exists() or tflite_path.exists()):
        raise FileExistsError(
            "Export artifacts already exist; select a new output directory"
        )

    export_onnx(model, onnx_path)
    onnx_report = validate_onnx(model, onnx_path, held_out)
    tflite_report = export_tflite(model, tflite_path, representative)
    runner = TFLiteRunner(tflite_path)
    drift = quantization_drift(model, runner, held_out)
    report = {
        "config": model.config.to_dict(),
        "input_preprocessing": input_preprocessing_receipt(
            model.config.reference_tokens
        ),
        "preprocessing_order": "RGB resize, optional exposure/occlusion, then reference tokens",
        "checkpoint_sha256": hashlib.sha256(
            Path(checkpoint_path).read_bytes()
        ).hexdigest(),
        "manifest_sha256": metadata["manifest_sha256"],
        "training_data_kind": metadata.get("training_data_kind", "unspecified"),
        "onnx": {
            **onnx_report,
            "bytes": onnx_path.stat().st_size,
            "input_layout": "NCHW",
        },
        "tflite": {**tflite_report, "bytes": tflite_path.stat().st_size},
        "quantization_validation": drift,
        "tflite_cpu_latency": runner.benchmark(held_out[0]),
        "quantization_calibration_split": "train",
        "representative_selection": "uniform indices across all training captures",
        "representative_ids": representative_ids,
        "representative_transforms": representative_transforms,
        "representative_augmentation_seed": 2026 if augment_representatives else None,
        "validation_ids": held_out_ids,
        "quantization_validation_split": "validation",
    }
    write_json(output_directory / "export-report.json", report)
    return report
