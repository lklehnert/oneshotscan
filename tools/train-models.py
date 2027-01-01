#!/usr/bin/env python3
"""Fine-tune the scanner's geometry and paper models on the public UVDoc training release."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from urllib.request import Request, urlopen
import zipfile

import cv2
import h5py
import numpy as np
import onnx
import torch
from torch.nn import functional as F


ARCHIVE_URL = "https://igl.ethz.ch/projects/uvdoc/UVDoc_final.zip"
ARCHIVE_SIZE = 29_538_315_521
ARCHIVE_ETAG = '"6e09eed01-60872f2f7b8c9"'
# ZIP64 directory plus its footer, and contiguous local metadata records. The
# directory pins offsets, sizes and CRC32s for all the annotated sample members.
INDEX = (29_514_741_683, ARCHIVE_SIZE, "4235facacb279cc7fa2fd8d045984f7d82631b1267485cebab1bfd8e7686fe41")
METADATA = (11_703_856_490, 11_713_795_139, "6331f5c3c50304bdc2ea4eac22e9c65b9f796fa9a441805eae608791e1e3febc")
PREFIX = "UVDoc_final/"
TRAIN_SESSIONS = tuple(f"{n:02}" for n in range(8))
VALIDATION_SESSIONS = ("08", "10")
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


def download(path, url, limit, *, sha256=None, length=None, headers=None, content_range=None):
    """Verify cached files; stream new data to a temporary sibling, then rename."""
    if path.is_file():
        size = path.stat().st_size
        if 0 < size <= limit and (length is None or size == length):
            if sha256 is None or file_hash(path) == sha256:
                return path

    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"Accept-Encoding": "identity", **(headers or {})})
    for attempt in range(3):
        temporary = None
        try:
            with urlopen(request, timeout=45) as response:
                if content_range is not None and (
                    response.status != 206
                    or response.headers.get("Content-Range") != content_range
                    or response.headers.get("ETag") != ARCHIVE_ETAG
                ):
                    raise ValueError(f"Server did not return the pinned UVDoc byte range {content_range}")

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
                if sha256 is not None and digest.hexdigest() != sha256:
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


class ArchiveWindows:
    """Small cached windows presented to ZipFile at their true ZIP64 offsets."""

    def __init__(self):
        self.position = 0
        self.windows = []
        self.member = (0, b"")

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_CUR:
            offset += self.position
        elif whence == os.SEEK_END:
            offset += ARCHIVE_SIZE
        if offset < 0:
            raise OSError("Negative archive offset")
        self.position = offset
        return offset

    def seekable(self):
        return True

    def read(self, size=-1):
        if size < 0:
            size = ARCHIVE_SIZE - self.position
        size = min(size, max(0, ARCHIVE_SIZE - self.position))
        if not size:
            return b""

        for start, data in (*self.windows, self.member):
            offset = self.position - start
            if 0 <= offset and offset + size <= len(data):
                self.position += size
                return data[offset : offset + size]

        raise OSError(f"Unfetched UVDoc range at {self.position} ({size} bytes)")


@dataclass(frozen=True)
class Sample:
    id: str
    geometry: str
    texture: str
    background: str

    @property
    def group(self):
        # The final two fields are horizontal/vertical flips of the same capture.
        return self.geometry.rsplit("_", 2)[0]

    def members(self):
        return (f"img/{self.id}.png", f"grid2d/{self.geometry}.mat", f"seg/{self.geometry}.mat")


class Dataset:
    def __init__(self, cache):
        self.cache = cache
        self.reader = ArchiveWindows()
        for start, end, digest in (INDEX, METADATA):
            self.reader.windows.append((start, self.fetch_range(start, end, digest).read_bytes()))

        self.archive = zipfile.ZipFile(self.reader)
        entries = sorted(info.header_offset for info in self.archive.infolist())
        self.member_ends = dict(zip(entries, entries[1:] + [INDEX[0]]))

    def fetch_range(self, start, end, digest=None):
        if not 0 <= start < end <= ARCHIVE_SIZE or end - start > 24_000_000:
            raise ValueError(f"Unexpected UVDoc range [{start}, {end})")

        return download(
            self.cache / f"{start}-{end}.range",
            ARCHIVE_URL,
            end - start,
            length=end - start,
            sha256=digest,
            headers={"Range": f"bytes={start}-{end - 1}", "If-Match": ARCHIVE_ETAG},
            content_range=f"bytes {start}-{end - 1}/{ARCHIVE_SIZE}",
        )

    def fetch_member(self, name):
        info = self.archive.getinfo(PREFIX + name)
        start = info.header_offset
        end = self.member_ends[start]
        if end - start > 1024 * 1024 or info.file_size > 1024 * 1024:
            raise ValueError(f"Unexpected UVDoc member size: {name}")

        return self.fetch_range(start, end)

    def read_member(self, name):
        member = self.fetch_member(name)
        info = self.archive.getinfo(PREFIX + name)
        self.reader.member = (info.header_offset, member.read_bytes())
        try:
            # ZipFile verifies per-member CRC32 from the pinned directory.
            return self.archive.read(info)
        finally:
            self.reader.member = (0, b"")

    def catalogue(self):
        split = json.loads(self.read_member("split.json"))
        approved = {key: set(split[key]) for key in ("geoms", "textures", "backgrounds")}
        samples = []
        for entry in self.archive.infolist():
            match = re.fullmatch(PREFIX + r"metadata_sample/([0-9]{5})\.json", entry.filename)
            if not match:
                continue

            fields = json.loads(self.archive.read(entry))
            sample = Sample(fields["sample_id"], fields["geom_name"], fields["texture_name"], fields["background_name"])
            if (
                sample.id != match[1]
                or not re.fullmatch(r"[0-9]{2}_[0-9]{5}_1_[01]_[01]", sample.geometry)
                or sample.group not in approved["geoms"]
                or sample.texture not in approved["textures"]
                or sample.background not in approved["backgrounds"]
            ):
                raise ValueError(f"Invalid UVDoc training metadata in {entry.filename}")
            samples.append(sample)

        if len(samples) != 20_000:
            raise ValueError(f"Expected 20,000 published sample records, found {len(samples)}")
        return sorted(samples, key=lambda sample: sample.id)

    def prefetch(self, samples):
        members = sorted({name for sample in samples for name in sample.members()})
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in pool.map(self.fetch_member, members):
                pass


def select_samples(catalogue, sessions, count, seed, *, excluded=()):
    textures = {sample.texture for sample in excluded}
    backgrounds = {sample.background for sample in excluded}
    candidates = {session: [] for session in sessions}
    for sample in catalogue:
        session = sample.geometry[:2]
        if session in candidates and sample.texture not in textures and sample.background not in backgrounds:
            candidates[session].append(sample)

    rng = random.Random(seed)
    queues = []
    for session in sessions:
        rng.shuffle(candidates[session])
        queues.append(deque(candidates[session]))

    selection = []
    groups = set()
    while len(selection) < count and any(queues):
        for queue in queues:
            while queue:
                sample = queue.popleft()
                if sample.group not in groups:
                    selection.append(sample)
                    groups.add(sample.group)
                    break
            if len(selection) == count:
                break

    if len(selection) != count:
        raise ValueError(f"Requested {count} samples, but only {len(selection)} distinct captures fit this split")
    return selection


def image_tensor(rgb):
    value = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    return torch.from_numpy(value).unsqueeze(0).float().div_(255)


def mat_array(data, key):
    with h5py.File(io.BytesIO(data), "r") as source:
        return source[key][:]


def load_example(dataset, sample, model_name):
    image, grid, mask = sample.members()
    png = np.frombuffer(dataset.read_member(image), dtype=np.uint8)
    bgr = cv2.imdecode(png, cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (712, 488, 3):
        raise ValueError(f"Unexpected UVDoc image shape: {image}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if model_name == "uvdoc":
        # MATLAB's stored (2, W, H) array is (x/y, column, row).
        xy = mat_array(dataset.read_member(grid), "grid2d")
        if xy.shape != (2, 61, 89) or not np.isfinite(xy).all():
            raise ValueError(f"Invalid UVDoc grid: {grid}")

        # Match the scanner's pixel-center convention; include both endpoints.
        xy = xy.transpose(0, 2, 1)[:, ::2, ::2].astype(np.float32)
        xy *= np.array([2 / 487, 2 / 711], dtype=np.float32)[:, None, None]
        xy -= 1
        return image_tensor(rgb), torch.from_numpy(xy).unsqueeze(0)

    labels = mat_array(dataset.read_member(mask), "seg").T
    if labels.shape != (712, 488) or not np.isin(labels, [0, 1]).all() or np.min(labels) == np.max(labels):
        raise ValueError(f"Invalid UVDoc foreground mask: {mask}")

    rgb = cv2.resize(rgb, (448, 448), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.GaussianBlur(rgb, (15, 15), 0)
    labels = cv2.resize(labels, (448, 448), interpolation=cv2.INTER_NEAREST_EXACT)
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
    scale = torch.tensor([487 / 2, 711 / 2], device=device).view(1, 2, 1, 1)
    for sample in samples:
        rgb, target = load_example(dataset, sample, model_name)
        target = target.to(device)
        prediction = model(rgb.to(device))
        loss_sum += float(loss_fn(prediction, target))

        if model_name == "uvdoc":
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


def train(model_name, model, head, dataset, train_samples, validation_samples, args, device):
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
    history = []
    best = None
    rng = random.Random(args.seed)

    for epoch in range(1, args.epochs + 1):
        current = list(train_samples)
        rng.shuffle(current)
        total = 0.0
        for sample in current:
            rgb, target = load_example(dataset, sample, model_name)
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
                raise ValueError(f"Nonfinite training loss for {model_name} on UVDoc {sample.id}")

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
    print(f"Training on {device}; preparing ETH Zürich's UVDoc training archive", flush=True)

    dataset = Dataset(args.cache / "uvdoc-2023-10-24")
    catalogue = dataset.catalogue()
    validation = select_samples(catalogue, VALIDATION_SESSIONS, 4, args.seed + 1)
    training = select_samples(catalogue, TRAIN_SESSIONS, args.samples, args.seed, excluded=validation)
    print(f"Caching {len(training)} training and {len(validation)} held-out image/grid/mask triples", flush=True)
    dataset.prefetch(training + validation)

    exporter = load_exporter(args.cache)
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema_version": 1,
        "dataset": {
            "url": ARCHIVE_URL,
            "bytes": ARCHIVE_SIZE,
            "etag": ARCHIVE_ETAG,
            "zip_directory_sha256": INDEX[2],
            "sample_metadata_sha256": METADATA[2],
            "train_sessions": TRAIN_SESSIONS,
            "validation_sessions": VALIDATION_SESSIONS,
            "validation_note": "Capture sessions, textures and backgrounds are disjoint for these updates; "
                               "the published warm-starts may already have seen these examples. "
                               "No benchmark images were used.",
            "training": [asdict(sample) for sample in training],
            "validation": [asdict(sample) for sample in validation],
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

            details = train(name, model, head, dataset, training, validation, args, device)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, help="cache directory for verified upstream files")
    parser.add_argument("--output", required=True, type=Path, help="directory for ONNX graphs and training.json")
    parser.add_argument("--samples", type=positive_int, default=8, help="number of distinct training captures (default: 8)")
    parser.add_argument("--epochs", type=positive_int, default=1, help="number of training passes (default: 1)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="optimization device (default: auto)")
    parser.add_argument("--seed", type=int, default=202311, help="sample selection and training seed")
    parser.add_argument("--checkpoints", type=Path, help="optional directory containing the pinned uvdoc.pkl and mbd.pkl")
    args = parser.parse_args()
    try:
        prepare_models(args)
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
