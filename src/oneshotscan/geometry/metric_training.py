"""From-scratch metric-field training and fixed-training learnability controls."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import torch

from oneshotscan.data.rgb_data import file_hash, load_rgb_manifest
from oneshotscan.geometry.metric_data import (
    MetricTrainingPages,
    metric_training_example,
)
from oneshotscan.geometry.metric_estimator import (
    MetricEstimator,
    metric_estimation_loss,
)


SCHEMA = "oneshotscan-intrinsic-metric-training-v1"


def _json_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def _write_checkpoint(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _source_hashes():
    package = Path(__file__).resolve().parents[1]
    paths = [
        "geometry/metric_training.py",
        "geometry/metric_data.py",
        "geometry/metric_estimator.py",
        "geometry/metric_rectangle.py",
        "data/rgb_data.py",
        "data/io.py",
        "aspect/shape.py",
    ]
    return {name: file_hash(package / name) for name in paths}


def fixed_training_ids(manifest, per_source=4):
    if type(per_source) is not int or per_source < 1:
        raise ValueError("A fixed training control needs a positive count per source")

    payload = load_rgb_manifest(manifest)
    selected = []

    for source in ("doc3d", "uvdoc"):
        entries = sorted(
            (
                entry
                for entry in payload["samples"]
                if entry["split"] == "train"
                and entry["source_dataset"].startswith(source)
            ),
            key=lambda entry: entry["id"],
        )

        if len(entries) < per_source:
            raise ValueError(
                "The fixed control requires enough captures from each source"
            )

        positions = np.linspace(0, len(entries) - 1, per_source).round().astype(int)
        selected.extend(entries[position]["id"] for position in positions)

    return selected


class BalancedMetricSampler:
    def __init__(self, entries, seed):
        self.groups = {}

        for index, entry in enumerate(entries):
            source = "doc3d" if entry["source_dataset"] == "doc3d" else "uvdoc"
            self.groups.setdefault(source, []).append(index)

        self.names = sorted(self.groups)
        self.remaining = {name: [] for name in self.names}
        self.rng = np.random.default_rng(seed)
        self.cursor = 0

    def sample(self, count):
        result = []

        for _ in range(count):
            name = self.names[self.cursor % len(self.names)]
            self.cursor += 1

            if not self.remaining[name]:
                self.remaining[name] = self.rng.permutation(self.groups[name]).tolist()

            result.append(self.remaining[name].pop())

        return result

    def state(self):
        return {
            "remaining": self.remaining,
            "rng": self.rng.bit_generator.state,
            "cursor": self.cursor,
        }

    def restore(self, state):
        if set(state["remaining"]) != set(self.groups):
            raise ValueError("The resumed sampler has different source groups")

        self.remaining = state["remaining"]
        self.rng.bit_generator.state = state["rng"]
        self.cursor = state["cursor"]


def _tensor_batch(examples, device):
    return {
        name: torch.from_numpy(np.stack([example[name] for example in examples])).to(
            device
        )
        for name in ("image", "log_metric", "metric_supported", "foreground")
    }


def _fixed_probe(model, examples, output, device):
    model.eval()
    records = []
    errors = []
    directory = output / "fixed-training-predictions"
    directory.mkdir(exist_ok=False)

    with torch.inference_mode():
        for example in examples:
            batch = _tensor_batch([example], device)
            prediction = model(batch["image"])
            coefficients = prediction["log_metric"][0].cpu().numpy()
            probability = (
                torch.sigmoid(prediction["foreground_logits"])[0].cpu().numpy()
            )
            supported = example["metric_supported"][0] > 0.5
            error = np.linalg.norm(coefficients - example["log_metric"], axis=0)[
                supported
            ]
            foreground = example["foreground"][0] >= 0.5
            predicted = probability[0] >= 0.5
            intersection = (foreground & predicted).sum()
            union = (foreground | predicted).sum()
            errors.append(error)
            records.append(
                {
                    "id": example["id"],
                    "supported_pixels": int(supported.sum()),
                    "log_metric_error_median": float(np.median(error)),
                    "log_metric_error_p95": float(np.quantile(error, 0.95)),
                    "foreground_iou": float(intersection / max(union, 1)),
                }
            )
            np.savez_compressed(
                directory / (example["id"] + ".npz"),
                image=example["image"],
                predicted_log_metric=coefficients,
                predicted_foreground=probability,
                target_log_metric=example["log_metric"],
                target_foreground=example["foreground"],
                metric_supported=example["metric_supported"],
            )

    pooled = np.concatenate(errors)
    return {
        "scope": "fixed training captures; log-metric units, not native mapping pixels",
        "captures": records,
        "log_metric_error_median": float(np.median(pooled)),
        "log_metric_error_p95": float(np.quantile(pooled, 0.95)),
    }


def train_metric_estimator(
    manifest,
    output,
    *,
    steps=25000,
    batch_size=4,
    input_size=640,
    base_channels=24,
    learning_rate=0.0003,
    seed=1123,
    fixed_per_source=0,
    checkpoint_every=100,
    device="cuda",
    mixed_precision=True,
    resume=False,
):
    if (
        type(steps) is not int
        or steps < 1
        or type(batch_size) is not int
        or not 1 <= batch_size <= 16
        or type(input_size) is not int
        or not 32 <= input_size <= 1024
        or type(checkpoint_every) is not int
        or checkpoint_every < 1
        or type(fixed_per_source) is not int
        or fixed_per_source < 0
        or not np.isfinite(learning_rate)
        or not 0 < learning_rate < 0.1
        or device not in {"cpu", "cuda"}
    ):
        raise ValueError("Invalid metric training configuration")

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The requested CUDA runtime is unavailable; no CPU fallback")

    torch.manual_seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    identifiers = (
        fixed_training_ids(manifest, fixed_per_source) if fixed_per_source else None
    )
    pages = MetricTrainingPages(manifest, seed=seed, identifiers=identifiers)
    source_hashes = _source_hashes()
    configuration = {
        "schema": SCHEMA,
        "manifest_sha256": pages.manifest_sha256,
        "source_sha256": source_hashes,
        "training_ids": [entry["id"] for entry in pages.entries],
        "training_geometry_ids": [entry["geometry_id"] for entry in pages.entries],
        "source_counts": dict(
            Counter(entry["source_dataset"] for entry in pages.entries)
        ),
        "steps": steps,
        "batch_size": batch_size,
        "input_size": input_size,
        "base_channels": base_channels,
        "learning_rate": learning_rate,
        "seed": seed,
        "fixed_per_source": fixed_per_source,
        "mixed_precision": bool(mixed_precision and device == "cuda"),
        "device_kind": device,
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "checkpoint_selection": "final step; best rolling training loss also retained",
        "inference_inputs": ["ordinary unmarked RGB"],
        "geometry_annotation_role": "training targets only",
        "initialization": "all random; no pretrained or frozen coarse model",
    }
    identity = _json_hash(configuration)
    output = Path(output)
    protocol = output / "protocol.json"
    checkpoint_path = output / "last.pt"

    if resume:
        if not protocol.is_file() or not checkpoint_path.is_file():
            raise ValueError("Resume requires an existing protocol and checkpoint")

        if (output / "summary.json").exists():
            raise ValueError("The experiment already completed; do not replay it")

        previous = json.loads(protocol.read_text())

        if previous["identity_sha256"] != identity:
            raise ValueError(
                "The resumed source, dataset or training configuration differs"
            )
    else:
        output.mkdir(parents=False, exist_ok=False)
        _write_json(
            protocol, {"identity_sha256": identity, "configuration": configuration}
        )

    model = MetricEstimator(base_channels).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0 if fixed_per_source else 0.0001,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=learning_rate * 0.05
    )
    scaler = torch.amp.GradScaler("cuda", enabled=configuration["mixed_precision"])
    sampler = BalancedMetricSampler(pages.entries, seed + 1)
    start_step = 0
    updates = 0
    overflow_skips = 0
    best = float("inf")
    loss_window = []
    seen_ids = set()
    previous_wall = 0.0

    if resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

        if checkpoint["identity_sha256"] != identity:
            raise ValueError("Checkpoint and current training identities differ")

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        sampler.restore(checkpoint["sampler"])
        pages.rng.bit_generator.state = checkpoint["pages_rng"]
        torch.set_rng_state(checkpoint["torch_rng"].cpu())

        if device == "cuda":
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in checkpoint["cuda_rng"]]
            )

        start_step = checkpoint["step"]
        updates = checkpoint["optimizer_updates"]
        overflow_skips = checkpoint["amp_overflow_skips"]
        best = checkpoint["best_training_loss"]
        loss_window = checkpoint["loss_window"]
        seen_ids = set(checkpoint["seen_ids"])
        previous_wall = checkpoint["training_wall_seconds"]

    if start_step >= steps:
        raise ValueError("Checkpoint already contains the requested number of steps")

    fixed_examples = None

    if fixed_per_source:
        fixed_examples = [
            metric_training_example(
                pages, index, input_size=input_size, fixed_seed=seed + index
            )
            for index in range(len(pages))
        ]

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    started = time.monotonic()
    model.train()

    for step in range(start_step + 1, steps + 1):
        indices = sampler.sample(batch_size)
        examples = [
            (
                fixed_examples[index]
                if fixed_examples is not None
                else metric_training_example(pages, index, input_size=input_size)
            )
            for index in indices
        ]
        seen_ids.update(example["id"] for example in examples)
        batch = _tensor_batch(examples, device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device,
            dtype=torch.float16 if device == "cuda" else torch.bfloat16,
            enabled=configuration["mixed_precision"],
        ):
            prediction = model(batch["image"])
            loss, terms = metric_estimation_loss(prediction, batch)

        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Metric training produced a nonfinite loss")

        previous_scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        skipped = scaler.get_scale() < previous_scale
        overflow_skips += int(skipped)
        updates += int(not skipped)

        if not skipped:
            scheduler.step()

        loss_window.append(float(loss.detach()))
        loss_window = loss_window[-100:]

        if step % checkpoint_every == 0 or step == steps:
            rolling_loss = float(np.mean(loss_window))
            improved = rolling_loss < best
            best = min(best, rolling_loss)
            elapsed = previous_wall + time.monotonic() - started
            progress = {
                "step": step,
                "optimizer_updates": updates,
                "amp_overflow_skips": overflow_skips,
                "training_loss_rolling_100": rolling_loss,
                "terms": {name: float(value) for name, value in terms.items()},
                "unique_training_ids_seen": len(seen_ids),
                "training_wall_seconds": elapsed,
            }
            checkpoint = {
                "identity_sha256": identity,
                "configuration": configuration,
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "sampler": sampler.state(),
                "pages_rng": pages.rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else [],
                "optimizer_updates": updates,
                "amp_overflow_skips": overflow_skips,
                "best_training_loss": best,
                "loss_window": loss_window,
                "seen_ids": sorted(seen_ids),
                "training_wall_seconds": elapsed,
            }
            _write_checkpoint(checkpoint_path, checkpoint)

            if improved:
                _write_checkpoint(output / "best.pt", checkpoint)

            _write_json(output / "progress.json", progress)
            print(json.dumps(progress, sort_keys=True), flush=True)

    if _source_hashes() != source_hashes:
        raise RuntimeError("Training source files changed during the experiment")

    resources = {
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "training_wall_seconds": previous_wall + time.monotonic() - started,
        "peak_process_ram_bytes": int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        ),
        "peak_cuda_allocated_bytes": (
            torch.cuda.max_memory_allocated() if device == "cuda" else 0
        ),
    }
    summary = {
        "schema": SCHEMA,
        "identity_sha256": identity,
        "configuration": configuration,
        "completed_steps": steps,
        "optimizer_updates": updates,
        "amp_overflow_skips": overflow_skips,
        "unique_training_ids_seen": sorted(seen_ids),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "final_checkpoint": str(checkpoint_path),
        "final_checkpoint_sha256": file_hash(checkpoint_path),
        "resources": resources,
        "scope": "training only; a full native RGB scanner evaluation is still required",
    }

    if fixed_examples is not None:
        summary["fixed_training_probe"] = _fixed_probe(
            model, fixed_examples, output, device
        )

    _write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=1123)
    parser.add_argument("--fixed-per-source", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--no-mixed-precision", dest="mixed_precision", action="store_false"
    )
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    summary = train_metric_estimator(**vars(arguments))
    print("SUMMARY", str(Path(arguments.output) / "summary.json"), flush=True)
    print("IDENTITY", summary["identity_sha256"], flush=True)
    print("FINAL_CHECKPOINT_SHA256", summary["final_checkpoint_sha256"], flush=True)


if __name__ == "__main__":
    main()
