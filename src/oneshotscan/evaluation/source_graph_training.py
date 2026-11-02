"""Reproducible training and fixed-capture controls for RGB source graphs."""

import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from oneshotscan.data.source_graph_data import load_training_data
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.source_graph import (
    SourceGraphConfig,
    SourceGraphGeometry,
    source_graph_loss,
)
from oneshotscan.geometry.source_regions import TriangleTransfer


SCHEMA = "oneshotscan-source-graph-training-v1"
SOURCE_FILES = (
    "geometry/source_graph.py",
    "geometry/source_regions.py",
    "data/source_graph_data.py",
    "evaluation/source_graph_training.py",
)


def file_hash(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def source_hashes():
    package = Path(__file__).resolve().parents[1]
    return {name: file_hash(package / name) for name in SOURCE_FILES}


class TrainingGraphs:
    def __init__(self, directory, *, cache_entries=64):
        self.directory = Path(directory)
        self.report, self.images = load_training_data(directory)
        self.records = self.report["records"]
        self.cache_entries = cache_entries
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.records)

    def graph(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]

        path = self.directory / self.records[index]["graph"]["path"]

        with np.load(path, allow_pickle=False) as archive:
            graph = {name: archive[name].copy() for name in archive.files}

        self.cache[index] = graph

        while len(self.cache) > self.cache_entries:
            self.cache.popitem(last=False)

        return graph

    def batch(self, indices, device):
        graphs = [self.graph(int(index)) for index in indices]
        records = [self.records[int(index)] for index in indices]
        images = np.stack([self.images[record["row"]] for record in records])
        return graph_batch(images, graphs, device)


def graph_batch(images, graphs, device):
    """Pad variable node counts; padded nodes never enter losses or context."""
    if len(images) != len(graphs) or not graphs:
        raise ValueError("Every RGB row needs a nonempty matching graph")

    counts = [len(graph["points"]) for graph in graphs]
    maximum = max(counts)
    batch = len(graphs)
    neighbors = graphs[0]["neighbors"].shape[1]
    arrays = {
        "points": np.zeros((batch, maximum, 2), dtype=np.float32),
        "attributes": np.zeros((batch, maximum, 7), dtype=np.float32),
        "neighbors": np.zeros((batch, maximum, neighbors), dtype=np.int64),
        "uv": np.zeros((batch, maximum, 2), dtype=np.float32),
        "foreground": np.zeros((batch, maximum), dtype=bool),
        "node_mask": np.zeros((batch, maximum), dtype=bool),
        "log_aspect": np.array(
            [graph["log_aspect"] for graph in graphs], dtype=np.float32
        ),
    }

    for index, (graph, count) in enumerate(zip(graphs, counts, strict=True)):
        for name in ("points", "attributes", "neighbors", "uv", "foreground"):
            arrays[name][index, :count] = graph[name]

        arrays["node_mask"][index, :count] = True

    tensors = {
        name: torch.from_numpy(value).to(device) for name, value in arrays.items()
    }
    tensors["image"] = torch.from_numpy(np.array(images, copy=True)).to(device)
    tensors["image"] = tensors["image"].float() / 255
    inputs = tuple(
        tensors[name]
        for name in ("image", "points", "attributes", "neighbors", "node_mask")
    )
    labels = tuple(
        tensors[name] for name in ("uv", "foreground", "node_mask", "log_aspect")
    )
    return inputs, labels, counts


def inverse_predictions(uv, points, faces, queries):
    inverse = TriangleTransfer(uv, points, faces, reject_flips=True)
    recovered, supported = inverse(queries)
    supported &= np.isfinite(recovered).all(axis=-1)
    supported &= ((recovered >= 0) & (recovered <= 1)).all(axis=-1)
    return recovered, supported, len(inverse.faces) / inverse.total_faces


@torch.no_grad()
def measure_training_maps(model, dataset, device, *, maximum_captures=8):
    """Measure frozen training views in a square640 frame, retaining holes."""
    model.eval()
    queries = unit_lattice((89, 61))
    records = []
    all_errors = []
    uv_errors = []

    for index in range(min(len(dataset), maximum_captures)):
        inputs, _, counts = dataset.batch([index], device)
        prediction = model(*inputs)
        graph = dataset.graph(index)
        uv = prediction["uv"][0, : counts[0]].cpu().numpy()
        expected = sample_grid(graph["reference_xy"], queries)
        error = np.full(queries.shape[:2], np.hypot(640, 640))
        failure = None

        try:
            recovered, supported, retained = inverse_predictions(
                uv, graph["points"], graph["faces"], queries
            )
            error[supported] = np.linalg.norm(
                (recovered[supported] - expected[supported]) * 640, axis=-1
            )
        except ValueError as exception:
            failure = str(exception)
            retained = 0.0
            supported = np.zeros(queries.shape[:2], dtype=bool)

        foreground = graph["foreground"]
        residual = np.linalg.norm(uv[foreground] - graph["uv"][foreground], axis=-1)
        uv_errors.append(residual)
        all_errors.append(error.ravel())
        records.append(
            {
                "id": dataset.records[index]["id"],
                "mapping_analysis640_px": distribution(error.ravel()),
                "supported_fraction": float(supported.mean()),
                "retained_triangle_fraction": float(retained),
                "failure": failure,
            }
        )

    return {
        "scope": "frozen training compositions; square640 source frame",
        "qualifies_scanner_accuracy": False,
        "mapping_analysis640_px": distribution(np.concatenate(all_errors)),
        "foreground_material_uv_error": distribution(np.concatenate(uv_errors)),
        "per_capture": records,
    }


def load_model(checkpoint, *, device="cpu"):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)

    if payload.get("schema") != SCHEMA:
        raise ValueError("The checkpoint is not a source-graph model")

    model = SourceGraphGeometry(SourceGraphConfig(**payload["configuration"]))
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval(), payload


def save_checkpoint(path, model, optimizer, identity, step):
    temporary = path.with_suffix(".temporary")
    torch.save(
        {
            "schema": SCHEMA,
            "configuration": model.config.to_dict(),
            "identity": identity,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
        },
        temporary,
    )
    temporary.replace(path)


def train(
    data,
    output,
    *,
    steps=10000,
    batch=2,
    seed=27241,
    device="cuda",
    learning_rate=0.0002,
    resume=False,
    checkpoint_interval=500,
):
    data, output = Path(data), Path(output)

    if any(
        type(value) is not int or value < 1
        for value in (steps, batch, checkpoint_interval)
    ):
        raise ValueError("Steps, batch size and checkpoint interval must be positive")

    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("The learning rate must be finite and positive")

    if output.exists() != resume:
        raise FileExistsError("Inspect output state and select an explicit resume mode")

    if resume and (output / "summary.json").exists():
        raise ValueError("A completed graph trial cannot be resumed")

    torch.set_num_threads(4)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    dataset = TrainingGraphs(data)
    config = SourceGraphConfig(**dataset.report["identity"]["configuration"])
    model = SourceGraphGeometry(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-5
    )
    identity = {
        "schema": SCHEMA,
        "data_report_sha256": file_hash(data / "report.json"),
        "configuration": config.to_dict(),
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "learning_rate": learning_rate,
        "checkpoint_interval": checkpoint_interval,
        "device_type": torch.device(device).type,
        "source_sha256": source_hashes(),
        "objective": "material UV norm plus foreground BCE and absolute log aspect",
        "initialization": "from scratch; no previous geometry weights",
    }
    start = 0

    if resume:
        payload = torch.load(output / "last.pt", map_location=device, weights_only=True)

        if payload["identity"] != identity:
            raise ValueError("The source-graph resume identity changed")

        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        start = payload["step"]

        if start >= steps:
            raise ValueError("The verified checkpoint already reached its step budget")
    else:
        output.mkdir(parents=True)
        (output / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")

    started = time.monotonic()
    seen = set()

    if resume:
        for step in range(start):
            indices = np.random.default_rng(seed + step).integers(
                len(dataset), size=batch
            )
            seen.update(int(index) for index in indices)

    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    with (output / "training.jsonl").open("a" if resume else "x") as journal:
        for step in range(start, steps):
            model.train()
            indices = np.random.default_rng(seed + step).integers(
                len(dataset), size=batch
            )
            seen.update(int(index) for index in indices)
            inputs, labels, _ = dataset.batch(indices, device)
            fraction = (step + 1) / steps
            rate = learning_rate * (0.1 + 0.9 * (1 + np.cos(np.pi * fraction)) / 2)

            for group in optimizer.param_groups:
                group["lr"] = float(rate)

            optimizer.zero_grad(set_to_none=True)
            prediction = model(*inputs)
            loss, terms = source_graph_loss(prediction, *labels)

            if not torch.isfinite(loss):
                raise ValueError("Source-graph training produced a nonfinite loss")

            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1000, error_if_nonfinite=True
            )
            optimizer.step()

            if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
                record = {
                    "step": step + 1,
                    "loss": float(loss.detach()),
                    "terms": {
                        name: float(value.detach()) for name, value in terms.items()
                    },
                    "gradient_norm_before_clip": float(norm),
                    "learning_rate": float(rate),
                    "seen_training_captures": len(
                        {dataset.records[i]["id"] for i in seen}
                    ),
                    "compositions_presented": (step + 1) * batch,
                    "segment_wall_seconds": time.monotonic() - started,
                }
                journal.write(json.dumps(record, allow_nan=False) + "\n")
                journal.flush()
                print(json.dumps(record), flush=True)

            if (step + 1) % checkpoint_interval == 0 or step + 1 == steps:
                save_checkpoint(
                    output / "last.pt", model, optimizer, identity, step + 1
                )

    measured = measure_training_maps(model, dataset, device)
    assert source_hashes() == identity["source_sha256"]
    selected = {dataset.records[index]["id"] for index in seen}
    summary = {
        "identity": identity,
        "complete": True,
        "completed_steps": steps,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "seen_training_captures": len(selected),
        "seen_training_captures_by_source": {
            source: len(
                {
                    record["id"]
                    for record in dataset.records
                    if record["id"] in selected and record["source_dataset"] == source
                }
            )
            for source in ("doc3d", "uvdoc-raw")
        },
        "training_map_control": measured,
        "checkpoint_sha256": file_hash(output / "last.pt"),
        "resources": {
            "device": (
                torch.cuda.get_device_name()
                if str(device).startswith("cuda")
                else str(device)
            ),
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated()
                if str(device).startswith("cuda")
                else 0
            ),
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "segment_wall_seconds": time.monotonic() - started,
        },
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print("SUMMARY", output / "summary.json", file_hash(output / "summary.json"))
    print("TRAINING_ONLY_CONTROL", json.dumps(measured))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=27241)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
