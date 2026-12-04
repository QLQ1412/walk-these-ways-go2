"""Trainable eager WTW actor initialized exactly from the released JIT models."""
from pathlib import Path

import torch
from torch import nn
from rsl_rl.models import MLPModel


def network(widths):
    layers = []
    for index, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(inputs, outputs))
        if index < len(widths) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class WtwNetwork(nn.Module):
    def __init__(self, checkpoint_dir):
        super().__init__()
        directory = Path(checkpoint_dir)
        self.adaptation = network([2100, 256, 128, 2])
        self.body = network([2102, 512, 256, 128, 12])
        for target, filename in ((self.adaptation, "adaptation_module_latest.jit"),
                                 (self.body, "body_latest.jit")):
            released = torch.jit.load(str(directory / filename), map_location="cpu")
            target.load_state_dict(released.state_dict(), strict=True)

    def forward(self, history):
        return self.body(torch.cat((history, self.adaptation(history)), dim=-1))


class WtwActor(MLPModel):
    def __init__(self, *args, checkpoint_dir, **kwargs):
        super().__init__(*args, **kwargs)
        if self.obs_dim != 2100 or self.obs_normalization:
            raise ValueError("Released WTW weights require the unchanged 2100-dimensional history.")
        self.mlp = WtwNetwork(checkpoint_dir)
