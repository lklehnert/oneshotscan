"""Graph batching, safe checkpoints and exact interrupted-training replay."""

import hashlib

import numpy as np
import pytest
import torch

from oneshotscan.data.source_graph_data import graph_arrays
from oneshotscan.evaluation.photo_geometry import unit_lattice
from oneshotscan.evaluation.source_graph_training import (
    graph_batch,
    inverse_predictions,
    load_model,
    train,
)
from oneshotscan.geometry.source_graph import SourceGraphConfig


def fixture():
    config = SourceGraphConfig(
        image_edge=32,
        region_size=8,
        channels=16,
        blocks=1,
        patch_size=2,
        context_grid=2,
    )
    image = np.full((32, 32, 3), 0.3, dtype=np.float32)
    image[6:26, 6:26] = 0.9
    xy = unit_lattice((9, 7)) * 20 + 6
    graph = graph_arrays(image, xy, image.shape[:2], 0, config)
    encoded = np.rint(image * 255).astype(np.uint8).transpose(2, 0, 1)
    return config, graph, encoded


class FakeDataset:
    def __init__(self, directory):
        config, graph, image = fixture()
        self.report = {"identity": {"configuration": config.to_dict()}}
        self.records = [
            {"id": "training-doc", "source_dataset": "doc3d"},
            {"id": "training-uv", "source_dataset": "uvdoc-raw"},
        ]
        self.value = graph
        self.image = image

    def __len__(self):
        return len(self.records)

    def graph(self, index):
        return self.value

    def batch(self, indices, device):
        images = np.stack([self.image for _ in indices])
        return graph_batch(images, [self.value for _ in indices], device)


def install_dataset(monkeypatch, tmp_path):
    import oneshotscan.evaluation.source_graph_training as implementation

    monkeypatch.setattr(implementation, "TrainingGraphs", FakeDataset)
    data = tmp_path / "data"
    data.mkdir()
    (data / "report.json").write_text("{}")
    return data


def test_variable_graph_batch_keeps_padding_out_of_labels_and_context():
    _, graph, image = fixture()
    short = {name: value.copy() for name, value in graph.items()}
    count = len(graph["points"]) - 3

    for name in ("points", "attributes", "neighbors", "uv", "foreground"):
        short[name] = short[name][:count]

    short["neighbors"] %= count
    inputs, labels, counts = graph_batch(
        np.stack((image, image)), [graph, short], "cpu"
    )
    assert counts == [len(graph["points"]), count]
    assert not inputs[-1][1, count:].any()
    torch.testing.assert_close(labels[0][0], torch.from_numpy(graph["uv"]))
    assert inputs[0].min() >= 0 and inputs[0].max() <= 1
    assert inputs[3].dtype == torch.long


def test_inverse_of_affine_training_chart_is_exact():
    _, graph, _ = fixture()
    queries = unit_lattice((17, 13))
    recovered, supported, retained = inverse_predictions(
        graph["uv"], graph["points"], graph["faces"], queries
    )
    assert supported.all()
    assert retained == 1
    np.testing.assert_allclose(recovered, (queries * 20 + 6.5) / 32, atol=5e-7)


def test_training_saves_safe_checkpoint_and_refuses_completed_resume(
    monkeypatch, tmp_path
):
    data = install_dataset(monkeypatch, tmp_path)
    output = tmp_path / "trial"
    summary = train(data, output, steps=2, batch=2, device="cpu", checkpoint_interval=1)
    model, payload = load_model(output / "last.pt")
    assert payload["step"] == summary["completed_steps"] == 2
    assert model.config.channels == 16
    assert summary["training_map_control"]["qualifies_scanner_accuracy"] is False
    assert (
        summary["checkpoint_sha256"]
        == hashlib.sha256((output / "last.pt").read_bytes()).hexdigest()
    )

    with pytest.raises(ValueError, match="completed"):
        train(
            data,
            output,
            steps=2,
            batch=2,
            device="cpu",
            resume=True,
            checkpoint_interval=1,
        )


def test_interrupted_resume_replays_identical_final_parameters(monkeypatch, tmp_path):
    import oneshotscan.evaluation.source_graph_training as implementation

    data = install_dataset(monkeypatch, tmp_path)
    baseline = tmp_path / "baseline"
    train(data, baseline, steps=4, batch=2, device="cpu", checkpoint_interval=2)
    original_save = implementation.save_checkpoint

    def interrupted_save(path, model, optimizer, identity, step):
        original_save(path, model, optimizer, identity, step)

        if step == 2:
            raise RuntimeError("intentional interruption")

    monkeypatch.setattr(implementation, "save_checkpoint", interrupted_save)
    resumed = tmp_path / "resumed"

    with pytest.raises(RuntimeError, match="intentional interruption"):
        train(data, resumed, steps=4, batch=2, device="cpu", checkpoint_interval=2)

    monkeypatch.setattr(implementation, "save_checkpoint", original_save)
    train(
        data,
        resumed,
        steps=4,
        batch=2,
        device="cpu",
        checkpoint_interval=2,
        resume=True,
    )
    expected, _ = load_model(baseline / "last.pt")
    actual, _ = load_model(resumed / "last.pt")

    for name, value in expected.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[name], value, rtol=0, atol=0)


def test_resume_rejects_changed_identity(monkeypatch, tmp_path):
    import oneshotscan.evaluation.source_graph_training as implementation

    data = install_dataset(monkeypatch, tmp_path)
    original_save = implementation.save_checkpoint

    def interrupted_save(path, model, optimizer, identity, step):
        original_save(path, model, optimizer, identity, step)
        raise RuntimeError("intentional interruption")

    monkeypatch.setattr(implementation, "save_checkpoint", interrupted_save)
    output = tmp_path / "trial"

    with pytest.raises(RuntimeError):
        train(data, output, steps=4, device="cpu", checkpoint_interval=1)

    with pytest.raises(ValueError, match="identity changed"):
        train(
            data,
            output,
            steps=4,
            device="cpu",
            checkpoint_interval=1,
            seed=59,
            resume=True,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_training_lifecycle(monkeypatch, tmp_path):
    data = install_dataset(monkeypatch, tmp_path)
    report = train(
        data, tmp_path / "cuda", steps=2, batch=2, device="cuda", checkpoint_interval=1
    )
    assert report["resources"]["peak_cuda_allocated_bytes"] > 0
    assert report["completed_steps"] == 2
