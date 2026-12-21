import pytest
import torch
from torch import nn

from src.core.vpr_framework import VPRFramework


class DummyLoss(nn.Module):
    def forward(self, descriptors, labels):
        return descriptors.sum(), 0.0


def build_framework(**kwargs):
    backbone = nn.Linear(2, 2)
    backbone.requires_grad_(False)
    return VPRFramework(
        backbone=backbone,
        aggregator=nn.Linear(2, 2),
        loss_function=DummyLoss(),
        verbose=False,
        **kwargs,
    )


def test_default_linear_scheduler_is_step_based():
    model = build_framework(
        lr=6e-5,
        weight_decay=9.5e-9,
        warmup_steps=0,
        lr_sched="linear",
        lr_sched_args={
            "start_factor": 1.0,
            "end_factor": 0.2,
            "total_iters": 4000,
        },
    )
    configured = model.configure_optimizers()
    optimizer = configured["optimizer"]
    scheduler = configured["lr_scheduler"]["scheduler"]

    assert isinstance(scheduler, torch.optim.lr_scheduler.LinearLR)
    assert configured["lr_scheduler"]["interval"] == "step"
    assert optimizer.param_groups[0]["lr"] == pytest.approx(6e-5)

    for _ in range(4000):
        optimizer.step()
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1.2e-5)


def test_multistep_scheduler_remains_available():
    model = build_framework(
        lr=1e-4,
        warmup_steps=0,
        lr_sched="multistep",
        milestones=(10, 20),
        lr_mult=0.1,
    )
    configured = model.configure_optimizers()
    scheduler = configured["lr_scheduler"]["scheduler"]

    assert isinstance(scheduler, torch.optim.lr_scheduler.MultiStepLR)
    assert configured["lr_scheduler"]["interval"] == "epoch"


def test_linear_scheduler_rejects_independent_warmup():
    with pytest.raises(ValueError, match="warmup_steps must be 0"):
        build_framework(lr_sched="linear", warmup_steps=10)


def test_auto_linear_scheduler_spans_the_actual_run():
    from types import SimpleNamespace

    model = build_framework(
        lr=6e-5,
        warmup_steps=0,
        lr_sched="linear",
        lr_sched_args={"start_factor": 1.0, "end_factor": 0.2, "total_iters": "auto"},
    )
    object.__setattr__(model, "_trainer", SimpleNamespace(estimated_stepping_batches=5210, global_rank=0))
    configured = model.configure_optimizers()
    optimizer = configured["optimizer"]
    scheduler = configured["lr_scheduler"]["scheduler"]
    assert scheduler.total_iters == 5210
    for _ in range(5210):
        optimizer.step()
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1.2e-5)
