"""All learned models map physical inputs to a change in velocity in m/s."""

import torch
from torch import nn
from torch.nn import functional as F

LEARNED = ("mlp", "feature", "structured")
MODELS = (*LEARNED, "analytical")


def physical_features(inputs, kind):
    if kind == "feature":
        drive = inputs[..., 1:2] / inputs[..., 2:3]
        return torch.cat([inputs, drive], dim=-1)
    if kind == "structured":
        return inputs[..., :1]
    return inputs


class WorldModel(nn.Module):
    def __init__(self, kind, dt, gravity):
        super().__init__()
        columns = {"mlp": 4, "feature": 5, "structured": 1}[kind]
        width = 24 if kind == "structured" else 23
        self.kind, self.dt, self.gravity = kind, dt, gravity
        self.network = nn.Sequential(
            nn.Linear(columns, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, 1),
        )
        self.register_buffer("input_mean", torch.zeros(columns))
        self.register_buffer("input_std", torch.ones(columns))
        self.register_buffer("target_mean", torch.tensor(0.))
        self.register_buffer("target_std", torch.tensor(1.))
        if kind == "structured":
            self.log_drive_gain = nn.Parameter(torch.tensor(0.))

    @torch.no_grad()
    def fit_normalization(self, inputs, target):
        features = physical_features(inputs, self.kind)
        self.input_mean.copy_(features.mean(dim=0))
        self.input_std.copy_(features.std(dim=0, unbiased=False).clamp_min(1e-8))
        self.target_mean.copy_(target.mean())
        self.target_std.copy_(target.std(unbiased=False).clamp_min(1e-8))

    def mechanisms(self, inputs, contact_output):
        _, force, mass, friction = inputs.unbind(dim=-1)
        drive = self.log_drive_gain.exp() * force / mass
        opposition = friction * self.gravity * F.softplus(contact_output)
        return drive, opposition

    def forward(self, inputs):
        features = physical_features(inputs, self.kind)
        output = self.network((features - self.input_mean) / self.input_std).squeeze(-1)
        if self.kind == "structured":
            drive, opposition = self.mechanisms(inputs, output)
            return self.dt * (drive - opposition)
        return self.target_mean + self.target_std * output


class CoulombReference(nn.Module):
    def __init__(self, dt, gravity):
        super().__init__()
        self.dt, self.gravity = dt, gravity

    def forward(self, inputs):
        _, force, mass, friction = inputs.unbind(dim=-1)
        return self.dt * (force / mass - friction * self.gravity)
