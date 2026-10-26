import numpy as np
import pytest
import torch

from oneshotscan.data.training_state import BatchOrder, next_accepted_batch


class Pages:
    def __init__(self, accepted):
        self.accepted = set(accepted)
        self.rng = np.random.default_rng(29)

    def __getitem__(self, index):
        return {
            "id": str(index),
            "accepted": index in self.accepted,
            "composition": float(self.rng.random()),
        }


def collate(items):
    accepted = [item for item in items if item["accepted"]]
    rejected = [
        {"id": item["id"], "rejected": True, "reason": "predicted boundary"}
        for item in items
        if not item["accepted"]
    ]
    return accepted or None, rejected


def test_short_rejected_batch_advances_without_spending_optimizer_step():
    order = BatchOrder(7, 3, 17)
    probe = BatchOrder(7, 3, 17)
    first = probe.next_indices()
    second = probe.next_indices()
    last = probe.next_indices()
    pages = Pages(last)
    rejections = []
    batch = next_accepted_batch(
        pages, order, collate, record_rejection=rejections.append
    )
    assert [item["id"] for item in batch] == [str(last[0])]
    assert [item["id"] for item in rejections] == [
        str(index) for index in first + second
    ]
    assert [item["batch_attempt"] for item in rejections] == [1, 1, 1, 2, 2, 2]
    assert order.offset == 7


def test_partial_batch_keeps_accepted_items_and_logs_every_rejection():
    order = BatchOrder(7, 3, 17)
    first = BatchOrder(7, 3, 17).next_indices()
    pages = Pages([first[0]])
    rejections = []
    batch = next_accepted_batch(
        pages, order, collate, record_rejection=rejections.append
    )
    assert len(batch) == 1
    assert batch[0]["id"] == str(first[0])
    assert [item["id"] for item in rejections] == [str(i) for i in first[1:]]
    assert all(item["batch_attempt"] == 1 for item in rejections)


def test_all_bad_dataset_stops_at_bound_and_retains_rejection_reasons():
    order = BatchOrder(2, 2, 17)
    rejections = []

    with pytest.raises(RuntimeError, match="4 consecutive training batches"):
        next_accepted_batch(
            Pages([]),
            order,
            collate,
            max_batches=4,
            record_rejection=rejections.append,
        )

    assert len(rejections) == 8
    assert {item["id"] for item in rejections} == {"0", "1"}
    assert all(item["reason"] == "predicted boundary" for item in rejections)
    assert [item["batch_attempt"] for item in rejections] == [1, 1, 2, 2, 3, 3, 4, 4]


def test_recovery_replays_rejected_batches_compositions_and_queries():
    order = BatchOrder(7, 3, 17)
    probe = BatchOrder(7, 3, 17)
    probe.next_indices()
    probe.next_indices()
    pages = Pages(probe.next_indices())
    generator = torch.Generator().manual_seed(31)
    state = order.state_dict()
    rng_state = pages.rng.bit_generator.state
    query_state = generator.get_state()
    first_rejections = []
    expected = next_accepted_batch(
        pages, order, collate, record_rejection=first_rejections.append
    )
    expected_queries = torch.rand(1, 19, 2, generator=generator)
    order.load_state_dict(state)
    pages.rng.bit_generator.state = rng_state
    generator.set_state(query_state)
    actual_rejections = []
    actual = next_accepted_batch(
        pages, order, collate, record_rejection=actual_rejections.append
    )
    assert actual == expected
    assert actual_rejections == first_rejections
    torch.testing.assert_close(
        torch.rand(1, 19, 2, generator=generator), expected_queries, rtol=0, atol=0
    )


@pytest.mark.parametrize("maximum", [0, -1, True, 1.5])
def test_invalid_rejection_bound_fails_before_loading_data(maximum):
    class UnreadablePages:
        def __getitem__(self, index):
            raise AssertionError("must not load data with an invalid batch bound")

    with pytest.raises(ValueError, match="positive integer"):
        next_accepted_batch(
            UnreadablePages(),
            BatchOrder(7, 3, 17),
            collate,
            max_batches=maximum,
            record_rejection=lambda item: None,
        )
