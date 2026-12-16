#!/usr/bin/env python3
"""Fine-tune the scanner's geometry and paper models on locally generated documents."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from urllib.request import Request, urlopen

import cv2
import numpy as np
import onnx
import torch
from torch.nn import functional as F

import synthetic_documents as documents


CHECKPOINTS = {
    "uvdoc": (
        "https://raw.githubusercontent.com/tanguymagne/UVDoc/4c9b82b537057aff2526e6dd118a847cdd072e82/model/best_model.pkl",
        32_158_393,
    ),
    "mbd": (
        "https://huggingface.co/spaces/qubvel-hf/documents-restoration/resolve/"
        "e9d734906ea26ec569a8daeac0bfd14f495990ab/data/MBD/checkpoint/mbd.pkl",
        712_981_585,
    ),
}
RECEIPT = "training.json"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(path, url, limit, *, sha256, length=None):
    """Verify cached files; stream new data to a temporary sibling, then rename."""
    if path.is_file():
        size = path.stat().st_size
        if 0 < size <= limit and (length is None or size == length):
            if file_hash(path) == sha256:
                return path

    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"Accept-Encoding": "identity"})
    for attempt in range(3):
        temporary = None
        try:
            with urlopen(request, timeout=45) as response:
                size_header = response.headers.get("Content-Length")
                if size_header is not None and int(size_header) > limit:
                    raise ValueError(f"Download exceeds the {limit}-byte bound: {url}")

                digest = hashlib.sha256()
                size = 0
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
                    temporary = Path(output.name)
                    while chunk := response.read(min(1024 * 1024, limit + 1 - size)):
                        size += len(chunk)
                        if size > limit:
                            raise ValueError(f"Download exceeds the {limit}-byte bound: {url}")
                        digest.update(chunk)
                        output.write(chunk)

                if not size or (length is not None and size != length):
                    raise OSError(f"Incomplete download: {url} ({size} bytes, expected {length})")
                if digest.hexdigest() != sha256:
                    raise ValueError(f"SHA-256 verification failed: {url}")

            temporary.replace(path)
            return path
        except (OSError, TimeoutError) as exc:
            if attempt == 2:
                raise RuntimeError(f"Could not download {url}: {exc}") from exc
            time.sleep(2**attempt)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def image_tensor(rgb):
    value = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    return torch.from_numpy(value).unsqueeze(0).float().div_(255)


def load_example(document, model_name):
    height, width = document.photo.shape[:2]
    rgb = cv2.cvtColor(document.photo, cv2.COLOR_BGR2RGB)
    if model_name == "uvdoc":
        rgb = cv2.resize(rgb.astype(np.float32), (488, 712), interpolation=cv2.INTER_LINEAR)
        # Match the scanner's endpoint-aligned pixel coordinates.
        scale = np.array([2 / (width - 1), 2 / (height - 1)], dtype=np.float32)
        xy = document.backward * scale - 1
        return image_tensor(rgb), torch.from_numpy(xy.transpose(2, 0, 1)).unsqueeze(0)

    rgb = cv2.resize(rgb, (448, 448), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.GaussianBlur(rgb, (15, 15), 0)
    labels = cv2.resize(document.paper, (448, 448), interpolation=cv2.INTER_NEAREST_EXACT)
    return image_tensor(rgb), torch.from_numpy(labels).unsqueeze(0).unsqueeze(0).float()


def load_exporter(cache):
    path = Path(__file__).with_name("export-models.py")
    spec = importlib.util.spec_from_file_location("export_models", path)
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)

    sources = {url: (name, digest) for name, (url, digest) in exporter.SOURCES.items()}

    def cached_source(url, timeout):
        name, digest = sources[url]
        return download(cache / "definitions" / f"{name}.py", url, 64 * 1024, sha256=digest).open("rb")

    # Reuse the exporter's verified architecture and scanner I/O contracts.
    exporter.urlopen = cached_source
    return exporter


def select_device(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda was requested, but CUDA is not available to PyTorch")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


@torch.no_grad()
def evaluate(model_name, model, dataset, samples, device, loss_fn):
    loss_sum = 0.0
    metric_sum = 0.0
    for sample in samples:
        document = dataset(*sample)
        rgb, target = load_example(document, model_name)
        target = target.to(device)
        prediction = model(rgb.to(device))
        loss_sum += float(loss_fn(prediction, target))

        if model_name == "uvdoc":
            h, w = document.photo.shape[:2]
            scale = prediction.new_tensor([(w - 1) / 2, (h - 1) / 2]).view(1, 2, 1, 1)
            metric_sum += float(torch.linalg.vector_norm((prediction - target) * scale, dim=1).mean())
        else:
            paper = prediction >= 0.5
            truth = target >= 0.5
            metric_sum += float((paper & truth).sum() / (paper | truth).sum().clamp_min(1))

    metric = "endpoint_error_pixels" if model_name == "uvdoc" else "paper_iou"
    result = {"loss": loss_sum / len(samples), metric: metric_sum / len(samples)}
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError(f"Nonfinite validation metric for {model_name}: {result}")
    return result


def train(model_name, model, head, dataset, train_samples, validation_samples, test_samples, args, device):
    # Leave the pretrained feature extractor, BatchNorm and dropout untouched.
    # Backpropagation through only the final convolution keeps CPU training small.
    model.to(device).eval().requires_grad_(False)
    head.requires_grad_(True)
    parameters = dict(head.named_parameters())
    initial = {key: value.detach().clone() for key, value in parameters.items()}
    learning_rate = 5e-6 if model_name == "uvdoc" else 2e-5
    loss_fn = F.l1_loss if model_name == "uvdoc" else F.binary_cross_entropy
    optimizer = torch.optim.Adam(parameters.values(), lr=learning_rate)
    baseline = evaluate(model_name, model, dataset, validation_samples, device, loss_fn)
    test_before = evaluate(model_name, model, dataset, test_samples, device, loss_fn)
    history = []
    best = None
    rng = random.Random(args.seed)

    for epoch in range(1, args.epochs + 1):
        current = list(train_samples)
        rng.shuffle(current)
        total = 0.0
        for sample in current:
            rgb, target = load_example(dataset(*sample), model_name)
            rgb, target = rgb.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)

            if model_name == "mbd":
                # Supervise the native decoder grid. Keep the bilinear resize
                # for inference, not its potentially nondeterministic CUDA backward.
                high, low = model.backbone(rgb)
                prediction = model.decoder(model.aspp(high), low)
                target = F.adaptive_avg_pool2d(target, prediction.shape[-2:])
            else:
                prediction = model(rgb)

            loss = loss_fn(prediction, target)
            numeric_loss = float(loss.detach())
            if not math.isfinite(numeric_loss):
                raise ValueError(f"Nonfinite training loss for {model_name} on {documents.sample_id(args.seed, *sample)}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += numeric_loss

        validation = evaluate(model_name, model, dataset, validation_samples, device, loss_fn)
        history.append({"epoch": epoch, "training_loss": total / len(current), "validation": validation})
        print(f"{model_name} epoch {epoch}: train loss {total / len(current):.6f}, validation {validation}", flush=True)
        if best is None or validation["loss"] < best[0]:
            best = validation["loss"], epoch, {k: v.detach().clone() for k, v in parameters.items()}

    _, epoch, trained = best
    displacement = max(float((trained[key] - value).abs().max()) for key, value in initial.items())
    if not math.isfinite(displacement) or displacement == 0:
        raise ValueError(f"Training did not update the {model_name} output head")

    head.load_state_dict(trained)
    return {
        "optimizer": "Adam",
        "learning_rate": learning_rate,
        "loss": loss_fn.__name__,
        "trainable_parameters": sum(p.numel() for p in parameters.values()),
        "optimizer_steps": args.epochs * len(train_samples),
        "max_parameter_change": displacement,
        "selected_epoch": epoch,
        "validation_before": baseline,
        "test_before": test_before,
        "test_after": evaluate(model_name, model, dataset, test_samples, device, loss_fn),
        "history": history,
    }


def export(model, shape, output_name, output_shape, output):
    model.cpu().eval().requires_grad_(False)
    input_tensor = torch.zeros(shape)
    with torch.no_grad():
        prediction = model(input_tensor)
    if tuple(prediction.shape) != output_shape or not torch.isfinite(prediction).all():
        raise ValueError(f"Invalid model output {output_name}: {tuple(prediction.shape)}")

    torch.onnx.export(
        model, input_tensor, str(output), input_names=["rgb"], output_names=[output_name],
        opset_version=17, dynamo=False,
    )
    onnx.checker.check_model(str(output))


def prepare_models(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = select_device(args.device)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    # Use the same portable CPU kernels as the upstream-weight exporter.
    torch.backends.mkldnn.enabled = False
    torch.backends.nnpack.set_flags(False)
    available_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    torch.set_num_threads(min(4, available_cpus))
    cv2.setNumThreads(1)
    config = documents.configuration(args.synthetic_config)
    training = [("train", index) for index in range(args.samples)]
    validation = [("validation", index) for index in range(args.held_out)]
    test = [("test", index) for index in range(args.held_out)]
    print(f"Training on {device} with {len(training)} generated training documents "
          f"and {args.held_out} each for validation and test", flush=True)

    def dataset(split, index):
        return documents.render(args.seed, split, index, config, grid_shape=(45, 31))

    exporter = load_exporter(args.cache)
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema_version": 1,
        "dataset": {
            "source": "synthetic_documents",
            "generator_version": documents.VERSION,
            "generator_sha256": file_hash(Path(documents.__file__)),
            "numpy_version": np.__version__,
            "opencv_version": cv2.__version__,
            "configuration": config,
            "splits": {
                split: [documents.sample_id(args.seed, *sample) for sample in samples]
                for split, samples in zip(documents.SPLITS, (training, validation, test))
            },
        },
        "seed": args.seed,
        "epochs": args.epochs,
        "device": str(device),
        "torch_version": torch.__version__,
        "onnx_version": onnx.__version__,
        "models": {},
    }

    with tempfile.TemporaryDirectory(prefix=".training-", dir=args.output) as temporary:
        stage = Path(temporary)
        for name, (url, size) in CHECKPOINTS.items():
            print(f"Preparing pinned {name} checkpoint", flush=True)
            digest = exporter.MODELS[name]
            if args.checkpoints is not None:
                weights = args.checkpoints / f"{name}.pkl"
                if file_hash(weights) != digest:
                    raise ValueError(f"SHA-256 verification failed: {weights}")
            else:
                weights = download(args.cache / "checkpoints" / f"{name}.pkl", url, size, sha256=digest, length=size)

            if name == "uvdoc":
                model = exporter.make_grid(weights)
                head = model.model.out_point_positions2D[-1]
                input_shape, output_name, output_shape = (1, 3, 712, 488), "grid", (1, 2, 45, 31)
            else:
                model = exporter.make_mask(weights)
                # The decoder's final sigmoid has no trainable parameters.
                head = model.decoder.last_conv[-2]
                input_shape, output_name, output_shape = (1, 3, 448, 448), "paper", (1, 1, 448, 448)

            details = train(name, model, head, dataset, training, validation, test, args, device)
            filename = f"{name}.onnx"
            export(model, input_shape, output_name, output_shape, stage / filename)
            receipt["models"][name] = {
                **details,
                "warm_start_url": url,
                "warm_start_sha256": digest,
                "onnx": filename,
                "onnx_sha256": file_hash(stage / filename),
                "input": {"name": "rgb", "shape": input_shape},
                "output": {"name": output_name, "shape": output_shape},
            }
            del head, model

        (stage / RECEIPT).write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        # The receipt is the success marker; publish it only after both exports.
        (args.output / RECEIPT).unlink(missing_ok=True)
        for filename in ("uvdoc.onnx", "mbd.onnx", RECEIPT):
            (stage / filename).replace(args.output / filename)

    print(f"Published uvdoc.onnx, mbd.onnx and {RECEIPT} to {args.output}", flush=True)


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def prepare_creases(args):
    spec = importlib.util.spec_from_file_location(
        "crease_detector", Path(__file__).with_name("crease-detector.py")
    )
    detector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(detector)
    cv2.setNumThreads(1)
    detector.train(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, help="cache directory for verified upstream files")
    parser.add_argument("--output", required=True, type=Path, help="directory for ONNX graphs and training.json")
    parser.add_argument("--samples", type=positive_int, default=64, help="number of generated training documents (default: 64)")
    parser.add_argument("--epochs", type=positive_int, default=1, help="number of training passes (default: 1)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="optimization device (default: auto)")
    parser.add_argument("--seed", type=int, default=202311, help="document generation and training seed")
    parser.add_argument("--checkpoints", type=Path, help="optional directory containing the pinned uvdoc.pkl and mbd.pkl")
    parser.add_argument("--crease-only", action="store_true", help="train the experimental crease detector")
    parser.add_argument("--held-out", type=positive_int, default=12, help="documents per validation and test split")
    parser.add_argument("--synthetic-config", type=Path, help="JSON overrides for document generation")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    try:
        if args.crease_only:
            prepare_creases(args)
        else:
            prepare_models(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
