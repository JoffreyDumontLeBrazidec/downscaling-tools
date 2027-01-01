"""A draw split over several GPUs must use the noise of the 1-GPU draw, not the same noise on every part."""

import pytest
import torch

from manual_inference.prediction import predict
from manual_inference.prediction.sharded_noise import full_grid_noise

N_GRID, N_VARS, WORLD = 103, 3, 4  # 103 does not divide by 4: the parts have different sizes


class ShardingModel:
    """Draws like the pristine model: split first, then initial noise (randn) and churn noise (randn_like)."""

    def __init__(self, world, rank):
        self.world, self.rank = world, rank

    def predict_step(self, batch, model_comm_group=None, noise_scheduler_params=None, sampler_params=None):
        x = torch.tensor_split(batch["in_hres"], self.world, dim=-2)[self.rank]
        y = torch.randn((1, 1, 1, x.shape[-2], N_VARS), device=x.device, dtype=torch.float64)
        for _ in range(2):
            y = y + 0.5 * torch.randn_like(y)
        return y


def draw(monkeypatch, world, rank):
    import torch.distributed as dist

    monkeypatch.setattr(dist, "get_world_size", lambda group=None: world)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: rank)
    torch.manual_seed(1234)  # seed_draw: the same seed on every rank
    return predict._predict_with_compatible_kwargs(
        inference_model=ShardingModel(world, rank),
        batch={"in_hres": torch.zeros(1, 1, 1, N_GRID, 2)},
        model_comm_group=None if world == 1 else "group",
        extra_args={},
    )


def test_parts_of_a_split_draw_make_the_one_gpu_draw(monkeypatch):
    randn = torch.randn
    parts = [draw(monkeypatch, WORLD, rank) for rank in range(WORLD)]
    assert torch.equal(torch.cat(parts, dim=-2), draw(monkeypatch, 1, 0))
    assert not torch.equal(parts[1][..., :25, :], parts[2][..., :25, :])
    assert torch.randn is randn


def test_a_model_that_draws_the_whole_grid_itself_is_left_alone():
    torch.manual_seed(7)
    expected = torch.randn(1, 1, 1, N_GRID, N_VARS)
    torch.manual_seed(7)
    with full_grid_noise(N_GRID, WORLD, 2):
        assert torch.equal(torch.randn((1, 1, 1, N_GRID, N_VARS)), expected)


def test_noise_of_an_unknown_shape_is_refused():
    with pytest.raises(RuntimeError, match="cannot tell"):
        with full_grid_noise(N_GRID, WORLD, 0):
            torch.randn(1, 1, 7, N_VARS)


@pytest.mark.parametrize(("visible", "expected"), [(4, "cuda:3"), (1, "cuda:0")])
def test_device_of_a_task_that_sees_all_gpus_or_only_its_own(monkeypatch, visible, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: visible)
    assert predict._resolve_device("cuda", 3) == expected
