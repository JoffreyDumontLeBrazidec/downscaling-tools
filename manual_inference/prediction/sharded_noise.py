"""One noise field per draw when a model is split over several GPUs.

The pristine model draws its initial noise (``torch.randn``) and its churn noise (``torch.randn_like``) AFTER the
output grid is split over the ranks, each rank for its own part. ``seed_draw`` gives every rank the same seed for a
draw (rule 31), so all parts of the globe got the SAME noise (found 17 Nov 2026 in the kits, 1 Jan 2027 here).

Inside ``full_grid_noise`` each rank draws the noise of the whole grid and keeps its own part. With the same seed on
every rank this is the draw of a 1-GPU run; with a different seed per rank the parts are independent. Models that
already draw the whole grid themselves are left alone, and so is a run on one GPU.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch


def _shard_sizes(n_grid: int, world: int) -> list[int]:
    # the split of anemoi.models.distributed (get_shard_sizes): sizes differ by at most 1, larger ones first
    base, extra = divmod(n_grid, world)
    return [base + 1] * extra + [base] * (world - extra)


@contextmanager
def full_grid_noise(n_grid: int, world: int, rank: int):
    """Replace ``torch.randn`` / ``torch.randn_like`` for draws whose grid axis (-2) is this rank's part."""
    if world <= 1:
        yield
        return
    sizes = _shard_sizes(int(n_grid), int(world))
    mine, start = sizes[rank], sum(sizes[:rank])
    randn, randn_like = torch.randn, torch.randn_like
    grid_draws, other_shapes = 0, []

    def draw(shape, **kwargs):
        nonlocal grid_draws
        shape = tuple(int(n) for n in shape)
        if len(shape) >= 2 and shape[-2] == mine:
            grid_draws += 1
            return randn((*shape[:-2], int(n_grid), shape[-1]), **kwargs).narrow(-2, start, mine).contiguous()
        if len(shape) >= 2 and shape[-2] == n_grid:
            grid_draws += 1
        else:
            other_shapes.append(shape)
        return randn(shape, **kwargs)

    def sharded_randn(*size, **kwargs):
        if not size:
            size = kwargs.pop("size")
        elif len(size) == 1 and not isinstance(size[0], int):
            size = size[0]
        return draw(size, **kwargs)

    def sharded_randn_like(tensor, *, dtype=None, device=None, **kwargs):
        return draw(tensor.shape, dtype=dtype or tensor.dtype, device=device or tensor.device, **kwargs)

    torch.randn, torch.randn_like = sharded_randn, sharded_randn_like
    try:
        yield
    finally:
        torch.randn, torch.randn_like = randn, randn_like
    if other_shapes and not grid_draws:
        raise RuntimeError(
            f"noise drawn with shapes {other_shapes[:3]}, none with the whole grid ({n_grid}) or this rank's part "
            f"({mine}) on axis -2: cannot tell whether the {world} GPUs drew different noise"
        )
