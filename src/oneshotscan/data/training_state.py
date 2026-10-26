"""Replayable shuffled batches and atomic recovery for supervised experiments."""

import hashlib
import json
from pathlib import Path

import torch


class BatchOrder:
    """Retain the current permutation and offset, including short final batches."""

    def __init__(self, length, batch_size, seed):
        if (
            type(length) is not int
            or length < 1
            or type(batch_size) is not int
            or batch_size < 1
        ):
            raise ValueError("Batch order needs positive dataset and batch sizes")

        self.length = length
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.empty(0, dtype=torch.long)
        self.offset = 0

    def next_indices(self):
        if self.offset == len(self.order):
            self.order = torch.randperm(self.length, generator=self.generator)
            self.offset = 0

        stop = min(self.offset + self.batch_size, self.length)
        indices = self.order[self.offset : stop].tolist()
        self.offset = stop
        return indices

    def state_dict(self):
        return {
            "length": self.length,
            "batch_size": self.batch_size,
            "generator": self.generator.get_state(),
            "order": self.order,
            "offset": self.offset,
        }

    def load_state_dict(self, state):
        order = state["order"]

        if (
            state["length"] != self.length
            or state["batch_size"] != self.batch_size
            or len(order) not in (0, self.length)
            or not 0 <= state["offset"] <= len(order)
            or (
                len(order)
                and not torch.equal(order.sort().values, torch.arange(self.length))
            )
        ):
            raise ValueError("Recovery batch order does not match the dataset")

        self.order = order.clone()
        self.offset = state["offset"]
        self.generator.set_state(state["generator"])


def next_accepted_batch(
    dataset, order, collate_fn, *, record_rejection, max_batches=32
):
    """Advance replayable batches without spending optimizer steps on rejections."""
    if type(max_batches) is not int or max_batches < 1:
        raise ValueError("The rejected-batch limit must be a positive integer")

    for attempt in range(1, max_batches + 1):
        batch, rejected = collate_fn([dataset[index] for index in order.next_indices()])

        for item in rejected:
            record_rejection({**item, "batch_attempt": attempt})

        if batch is not None:
            return batch

    raise RuntimeError(
        f"No accepted captures in {max_batches} consecutive training batches"
    )


def experiment_identity(metadata):
    encoded = json.dumps(metadata, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def save_progress(
    path,
    *,
    metadata,
    model,
    optimizer,
    scheduler,
    order,
    dataset_rng,
    step,
    summary,
    query_generator=None,
):
    """One replaceable recovery file; best-quality weights remain separate."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "schema": "oneshotscan-training-recovery-v1",
            "identity": experiment_identity(metadata),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "order": order.state_dict(),
            "dataset_rng": dataset_rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            ),
            "query_rng": (
                None if query_generator is None else query_generator.get_state()
            ),
            "step": step,
            "summary": summary,
        },
        temporary,
    )
    temporary.replace(path)


def restore_progress(
    path,
    *,
    metadata,
    model,
    optimizer,
    scheduler,
    order,
    dataset_rng,
    query_generator=None,
):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != "oneshotscan-training-recovery-v1" or checkpoint.get(
        "identity"
    ) != experiment_identity(metadata):
        raise ValueError(
            "Recovery requires identical source, corpus and experiment settings"
        )

    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    order.load_state_dict(checkpoint["order"])
    dataset_rng.bit_generator.state = checkpoint["dataset_rng"]
    torch.set_rng_state(checkpoint["torch_rng"])

    if checkpoint["cuda_rng"]:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])

    if query_generator is not None:
        query_generator.set_state(checkpoint["query_rng"])

    return checkpoint["step"], checkpoint["summary"]
