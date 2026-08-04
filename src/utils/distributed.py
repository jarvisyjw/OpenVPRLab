from __future__ import annotations

import torch
import torch.distributed as dist


def distributed_is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def order_and_deduplicate(
    indices: torch.Tensor,
    values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sort by dataset index and remove DDP sampler padding duplicates."""
    indices = indices.reshape(-1).to(dtype=torch.long)
    if values.shape[0] != indices.numel():
        raise ValueError("indices and values have different leading dimensions")
    if indices.numel() == 0:
        return indices, values

    order = torch.argsort(indices, stable=True)
    indices = indices[order]
    values = values[order]
    keep = torch.ones_like(indices, dtype=torch.bool)
    keep[1:] = indices[1:] != indices[:-1]
    return indices[keep], values[keep]


def gather_indexed_tensors(
    indices: torch.Tensor,
    values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Gather variable-length indexed tensors on every rank.

    DistributedSampler may pad validation/test datasets with duplicated samples.
    The returned tensors are sorted by the original dataset index and deduplicated.
    """
    indices = indices.reshape(-1).to(device=values.device, dtype=torch.long)
    if values.shape[0] != indices.numel():
        raise ValueError("indices and values have different leading dimensions")
    if not distributed_is_initialized():
        return order_and_deduplicate(indices, values)

    world_size = dist.get_world_size()
    local_size = torch.tensor([indices.numel()], device=values.device, dtype=torch.long)
    gathered_sizes = [torch.zeros_like(local_size) for _ in range(world_size)]
    dist.all_gather(gathered_sizes, local_size)
    sizes = [int(size.item()) for size in gathered_sizes]
    max_size = max(sizes)

    padded_indices = torch.full(
        (max_size,),
        -1,
        device=values.device,
        dtype=torch.long,
    )
    padded_values = torch.zeros(
        (max_size, *values.shape[1:]),
        device=values.device,
        dtype=values.dtype,
    )
    if local_size.item():
        padded_indices[: local_size.item()] = indices
        padded_values[: local_size.item()] = values

    gathered_indices = [torch.empty_like(padded_indices) for _ in range(world_size)]
    gathered_values = [torch.empty_like(padded_values) for _ in range(world_size)]
    dist.all_gather(gathered_indices, padded_indices)
    dist.all_gather(gathered_values, padded_values)

    all_indices = torch.cat(
        [rank_indices[:size] for rank_indices, size in zip(gathered_indices, sizes)]
    )
    all_values = torch.cat(
        [rank_values[:size] for rank_values, size in zip(gathered_values, sizes)]
    )
    return order_and_deduplicate(all_indices, all_values)


def broadcast_metrics(
    metrics: dict[int, float] | None,
    k_values: list[int],
    device: torch.device,
) -> dict[int, float]:
    """Broadcast rank-zero retrieval metrics to all processes."""
    tensor = torch.zeros(len(k_values), device=device, dtype=torch.float64)
    if metrics is not None:
        tensor.copy_(
            torch.tensor([metrics[k] for k in k_values], device=device, dtype=tensor.dtype)
        )
    if distributed_is_initialized():
        dist.broadcast(tensor, src=0)
    return {k: float(value) for k, value in zip(k_values, tensor.cpu().tolist())}
