from dataclasses import replace

import numpy as np
import pytest
import torch

from oneshotscan.data.training_state import BatchOrder, restore_progress, save_progress


def test_recovery_replays_batches_compositions_queries_and_optimizer(tmp_path):
    torch.manual_seed(17)
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 100)
    order = BatchOrder(11, 4, 23)
    dataset_rng = np.random.default_rng(29)
    query_generator = torch.Generator().manual_seed(31)
    first_epoch = [order.next_indices() for _ in range(3)]
    assert sorted(sum(first_epoch, [])) == list(range(11))
    assert [len(batch) for batch in first_epoch] == [4, 4, 3]
    optimizer.zero_grad(set_to_none=True)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    scheduler.step()
    path = tmp_path / "latest.pt"
    metadata = {"corpus_sha256": "known", "source_sha256": "fixed"}
    save_progress(
        path,
        metadata=metadata,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        order=order,
        dataset_rng=dataset_rng,
        query_generator=query_generator,
        step=100,
        summary={"pages_seen": 11},
    )
    expected_batches = [order.next_indices() for _ in range(5)]
    expected_composition = dataset_rng.random(30)
    expected_queries = torch.rand(1, 17, 2, generator=query_generator)
    expected_torch = torch.rand(30)
    expected_weights = {
        name: value.clone() for name, value in model.state_dict().items()
    }

    with torch.no_grad():
        model.weight.fill_(3)

    step, summary = restore_progress(
        path,
        metadata=metadata,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        order=order,
        dataset_rng=dataset_rng,
        query_generator=query_generator,
    )
    assert step == 100
    assert summary == {"pages_seen": 11}
    assert [order.next_indices() for _ in range(5)] == expected_batches
    np.testing.assert_array_equal(dataset_rng.random(30), expected_composition)
    torch.testing.assert_close(
        torch.rand(1, 17, 2, generator=query_generator),
        expected_queries,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(torch.rand(30), expected_torch, rtol=0, atol=0)

    for name, expected in expected_weights.items():
        torch.testing.assert_close(model.state_dict()[name], expected, rtol=0, atol=0)

    assert scheduler.last_epoch == 1
    assert len(optimizer.state) == 2
    assert not path.with_suffix(".pt.tmp").exists()

    with pytest.raises(ValueError, match="identical source"):
        restore_progress(
            path,
            metadata={**metadata, "source_sha256": "changed"},
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            order=order,
            dataset_rng=dataset_rng,
            query_generator=query_generator,
        )
