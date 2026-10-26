"""Float ONNX export and bounded resource accounting for the five RGB stages."""

from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn


@dataclass
class StageInputs:
    name: str
    model: nn.Module
    inputs: tuple[torch.Tensor, ...]
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]


def tensor_outputs(value):
    if isinstance(value, torch.Tensor):
        return [value]

    if isinstance(value, (tuple, list)):
        return [tensor for item in value for tensor in tensor_outputs(item)]

    if isinstance(value, dict):
        return [tensor for item in value.values() for tensor in tensor_outputs(item)]

    return []


def model_resources(stage):
    """Count arithmetic and individual tensors; this is not peak live memory."""
    macs = Counter()
    maximum_tensor_bytes = 0
    handles = []

    def observe(module, inputs, output):
        nonlocal maximum_tensor_bytes

        for tensor in tensor_outputs(output):
            maximum_tensor_bytes = max(
                maximum_tensor_bytes, tensor.numel() * tensor.element_size()
            )

        if isinstance(module, nn.Conv2d):
            products = module.in_channels // module.groups * np.prod(module.kernel_size)
            macs["conv2d"] += int(output.numel() * products)
        elif isinstance(module, nn.ConvTranspose2d):
            products = (
                module.out_channels // module.groups * np.prod(module.kernel_size)
            )
            macs["conv_transpose2d"] += int(inputs[0].numel() * products)
        elif isinstance(module, nn.Linear):
            macs["linear"] += int(output.numel() * module.in_features)

    for module in stage.model.modules():
        handles.append(module.register_forward_hook(observe))

    previous_training = stage.model.training
    stage.model.eval()

    try:
        with torch.inference_mode():
            output = stage.model(*stage.inputs)
    finally:
        for handle in handles:
            handle.remove()

        stage.model.train(previous_training)

    parameters = list(stage.model.parameters())
    return {
        "parameters": sum(value.numel() for value in parameters),
        "parameter_bytes": sum(
            value.numel() * value.element_size() for value in parameters
        ),
        "conv_linear_macs": sum(macs.values()),
        "mac_breakdown": dict(macs),
        "mac_scope": (
            "Conv2d, Linear and ConvTranspose2d only; transposed convolutions use "
            "input contributions, including padded contributions"
        ),
        "excluded_arithmetic": [
            "pooling and morphology",
            "interpolation",
            "normalization",
            "activations",
            "elementwise arithmetic",
            "SH basis evaluation",
            "classical geometry",
        ],
        "largest_observed_module_output_tensor_bytes": maximum_tensor_bytes,
        "memory_scope": (
            "largest individual module-output tensor, not live activation sum, "
            "workspace, allocator peak or process memory"
        ),
        "input_shapes": [list(value.shape) for value in stage.inputs],
        "output_shapes": [list(value.shape) for value in tensor_outputs(output)],
    }


def benchmark_stage(stage, *, warmup=2, repetitions=5):
    if warmup < 0 or repetitions < 1:
        raise ValueError("Profiling needs nonnegative warmup and positive repetitions")

    device = stage.inputs[0].device

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    stage.model.eval()

    with torch.inference_mode():
        for _ in range(warmup):
            stage.model(*stage.inputs)

        synchronize()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        samples = []

        for _ in range(repetitions):
            synchronize()
            started = time.perf_counter()
            output = stage.model(*stage.inputs)
            synchronize()
            samples.append(1000 * (time.perf_counter() - started))
            del output

    return {
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.quantile(samples, 0.95)),
        "repetitions": repetitions,
        "warmup": warmup,
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        ),
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "cuda_memory_scope": "process allocator peak; includes resident models and inputs",
        "includes_preprocessing_or_geometry": False,
        "mobile_latency_measured": False,
    }


def compare_outputs(expected, actual, names, *, atol=2e-4, rtol=2e-4):
    expected = tensor_outputs(expected)

    if len(expected) != len(actual) or len(names) != len(actual):
        raise ValueError("Export output count differs from the model contract")

    result = {}

    for name, reference, output in zip(names, expected, actual, strict=True):
        reference = reference.detach().cpu().numpy()
        output = np.asarray(output)

        if reference.shape != output.shape:
            raise ValueError(f"Export output shape differs for {name}")

        if not np.isfinite(reference).all() or not np.isfinite(output).all():
            raise FloatingPointError(f"Nonfinite export comparison for {name}")

        error = np.abs(reference.astype(float) - output)
        result[name] = {
            "max_absolute_error": float(error.max()),
            "mean_absolute_error": float(error.mean()),
            "allclose": bool(np.allclose(output, reference, atol=atol, rtol=rtol)),
        }

    return {
        "result": (
            "pass" if all(item["allclose"] for item in result.values()) else "fail"
        ),
        "atol": atol,
        "rtol": rtol,
        "outputs": result,
    }


def export_stage(stage, path):
    """Export the exact float forward graph; preserve failed parity evidence."""
    import onnx
    import onnxruntime as ort

    path = Path(path)

    if path.exists() or path.is_symlink():
        raise FileExistsError("Model exports require fresh artifact paths")

    model = stage.model.cpu().eval()
    inputs = tuple(value.detach().cpu() for value in stage.inputs)
    torch.onnx.export(
        model,
        inputs,
        str(path),
        input_names=list(stage.input_names),
        output_names=list(stage.output_names),
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    feed = {
        name: value.numpy()
        for name, value in zip(stage.input_names, inputs, strict=True)
    }

    with torch.inference_mode():
        reference = model(*inputs)

    actual = session.run(list(stage.output_names), feed)
    parity = compare_outputs(reference, actual, stage.output_names)
    operator_counts = Counter(node.op_type for node in graph.graph.node)
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "format": "ONNX float32, fixed input shapes, opset 17",
        "parity": parity,
        "operators": dict(sorted(operator_counts.items())),
        "onnxruntime_provider": "CPUExecutionProvider",
        "phone_delegate_validated": False,
        "integer_quantization_validated": False,
    }
