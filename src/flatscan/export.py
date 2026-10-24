"""Verified ONNX and full-integer TFLite export of the same trained detector."""

import hashlib
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
import torch

from flatscan.data import write_json
from flatscan.grid import resize_points
from flatscan.model import (
    ConvNorm,
    DetectorConfig,
    TinyGridDetector,
    decode_torch,
    load_checkpoint,
)
from flatscan.resample import as_float_image
from flatscan.train import (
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
    onnx.checker.check_model(str(path))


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
            self.fusion = folded_convolution(model.fusion)
            self.heatmap = head_convolution(model.heatmap_head)
            self.offset = head_convolution(model.offset_head)
            self.confidence = linear(model.confidence_head)
            self.topology = linear(model.topology_head)
            self.coordinates = tf.constant(
                model.coordinates.detach().cpu().numpy().transpose(0, 2, 3, 1)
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
            feature = self.apply_convolution(image, self.stem)

            for block in self.downsample:
                feature = self.apply_separable(feature, block)

            for block in self.context:
                feature = self.apply_separable(feature, block)

            feature = tf.concat((feature, self.coordinates), axis=-1)
            feature = self.apply_convolution(feature, self.fusion)
            heatmap = self.apply_head(feature, self.heatmap)
            pooled = tf.reduce_mean(feature, axis=(1, 2))
            confidence = tf.linalg.matmul(pooled, self.confidence["kernel"])
            confidence = confidence + self.confidence["bias"]
            confidence = (
                confidence / config.confidence_temperature + config.confidence_bias
            )

            if self.offset is None:
                offsets = tf.zeros_like(tf.repeat(heatmap, 2, axis=-1))
            else:
                offsets = 0.5 * tf.math.tanh(self.apply_head(feature, self.offset))

            if self.topology is None:
                neighbors = tf.zeros([1, config.spec.count, 4], dtype=tf.float32)
            else:
                neighbors = tf.linalg.matmul(pooled, self.topology["kernel"])
                neighbors = neighbors + self.topology["bias"]
                neighbors = tf.reshape(neighbors, [1, config.spec.count, 4])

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
        resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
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


def export_checkpoint(
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    output_directory: str | Path,
    *,
    representative_count: int = 64,
    validation_count: int = 8,
    overwrite: bool = False,
) -> dict:
    if min(representative_count, validation_count) < 1:
        raise ValueError("Representative and validation sample counts must be positive")

    model, metadata = load_checkpoint(checkpoint_path)
    validate_checkpoint_manifest(metadata, manifest_path)
    training = GridDataset(manifest_path, "train", model.config)
    validation = GridDataset(manifest_path, "validation", model.config)
    validate_checkpoint_split(metadata, validation.entries, "validation")

    if not len(training) or not len(validation):
        raise ValueError(
            "Export needs representative training and held-out validation data"
        )

    def images(dataset: GridDataset, limit: int) -> list[np.ndarray]:
        size = model.config.image_size
        return [
            cv2.resize(sample.image, (size, size), interpolation=cv2.INTER_AREA)[
                None
            ].astype(np.float32)
            for sample in dataset.samples[:limit]
        ]

    representative = images(training, representative_count)
    held_out = images(validation, validation_count)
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
        "quantization_validation_split": "validation",
    }
    write_json(output_directory / "export-report.json", report)
    return report
