"""Trainable eager WTW actor initialized exactly from the released JIT models."""
from pathlib import Path

import torch
from torch import nn
from rsl_rl.models import MLPModel

WTW_FRAME_SIZE, WTW_HISTORY = 70, 30
WTW_VELOCITY_SIZE = 3


def network(widths):
    layers = []
    for index, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(inputs, outputs))
        if index < len(widths) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class WtwNetwork(nn.Module):
    def __init__(self, checkpoint_dir, paper_residual=False, base_velocity=False):
        super().__init__()
        self.frame_size = WTW_FRAME_SIZE + (WTW_VELOCITY_SIZE if base_velocity else 0)
        self.history_size = self.frame_size * WTW_HISTORY
        self.adaptation = network([self.history_size, 256, 128, 2])
        self.body = network([self.history_size + 2, 512, 256, 128, 12])
        if checkpoint_dir is not None:
            directory = Path(checkpoint_dir)
            for target, filename in ((self.adaptation, "adaptation_module_latest.jit"),
                                     (self.body, "body_latest.jit")):
                released = torch.jit.load(str(directory / filename), map_location="cpu")
                weights = released.state_dict()
                if base_velocity:
                    self._expand_history_weights(weights, target[0].weight.shape[1])
                target.load_state_dict(weights, strict=True)
        self.paper_residual = None
        if paper_residual:
            from paper_locomotion import PAPER_LOCOMOTION_DIM

            self.paper_residual = network([PAPER_LOCOMOTION_DIM, 128, 128, 12])
            nn.init.zeros_(self.paper_residual[-1].weight)
            nn.init.zeros_(self.paper_residual[-1].bias)
            scales = torch.tensor([1.] * 15 + [.25] * 3 + [.05] * 12 + [.5] * 6 + [.05] * 12
                                  + [1.] * 21)
            self.register_buffer('paper_scales', scales)

    def _expand_history_weights(self, weights, input_size):
        old_weight = weights['0.weight']
        original_history = WTW_HISTORY * WTW_FRAME_SIZE
        original_columns = torch.arange(self.history_size).reshape(WTW_HISTORY, self.frame_size)[:, :WTW_FRAME_SIZE]
        expanded = old_weight.new_zeros(old_weight.shape[0], input_size)
        expanded[:, original_columns.flatten()] = old_weight[:, :original_history]
        # The body appends the two adaptation outputs after the full history.
        expanded[:, self.history_size:] = old_weight[:, original_history:]
        weights['0.weight'] = expanded

    def forward(self, observations):
        history = observations if self.paper_residual is None else observations[:, :self.history_size]
        action = self.body(torch.cat((history, self.adaptation(history)), dim=-1))
        if self.paper_residual is not None:
            action = action + self.paper_residual(observations[:, self.history_size:] * self.paper_scales)
        return action


class WtwActor(MLPModel):
    def __init__(self, *args, checkpoint_dir, paper_residual=False, base_velocity=False, **kwargs):
        super().__init__(*args, **kwargs)
        if paper_residual:
            from paper_locomotion import PAPER_LOCOMOTION_DIM
        else:
            PAPER_LOCOMOTION_DIM = 0
        history_size = WTW_HISTORY * (WTW_FRAME_SIZE + (WTW_VELOCITY_SIZE if base_velocity else 0))
        if self.obs_dim != history_size + PAPER_LOCOMOTION_DIM or self.obs_normalization:
            raise ValueError("WTW observation size must match its configured frame width and history.")
        self.mlp = WtwNetwork(checkpoint_dir, paper_residual=paper_residual, base_velocity=base_velocity)
