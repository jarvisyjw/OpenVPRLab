import torch

from src.utils.distributed import gather_indexed_tensors, order_and_deduplicate


def test_order_and_deduplicate_sampler_padding():
    indices = torch.tensor([2, 0, 1, 0])
    values = torch.tensor([[20.0], [0.0], [10.0], [999.0]])
    ordered_indices, ordered_values = order_and_deduplicate(indices, values)
    assert ordered_indices.tolist() == [0, 1, 2]
    assert ordered_values.flatten().tolist() == [0.0, 10.0, 20.0]


def test_gather_is_local_noop_without_process_group():
    indices = torch.tensor([1, 0])
    values = torch.tensor([[1.0], [0.0]])
    ordered_indices, ordered_values = gather_indexed_tensors(indices, values)
    assert ordered_indices.tolist() == [0, 1]
    assert ordered_values.flatten().tolist() == [0.0, 1.0]
