"""Open-loop target-position planning over a common constant-force grid."""

import numpy as np
import torch

from .simulation import integrate


def select_action(model, data, target, candidates, cfg):
    """Minimize predicted terminal distance for each initial state."""
    initial_x = torch.as_tensor(data["position0"][:, None], dtype=torch.float32)
    initial_v = torch.as_tensor(data["velocity0"][:, None], dtype=torch.float32)
    x, v = [tensor.expand(-1, len(candidates)) for tensor in (initial_x, initial_v)]
    mass = torch.as_tensor(data["mass"][:, None], dtype=torch.float32).expand_as(x)
    friction = torch.as_tensor(data["friction"][:, None], dtype=torch.float32).expand_as(x)
    force = torch.as_tensor(candidates[None, :], dtype=torch.float32).expand_as(x)
    with torch.inference_mode():
        for _ in range(cfg["steps"]):
            features = torch.stack([v, force, mass, friction], dim=-1)
            x, v = integrate(x, v, model(features), cfg["dt"])
        terminal = x.numpy()
    selected = np.abs(terminal - target[:, None]).argmin(axis=1)
    return candidates[selected], terminal[np.arange(len(selected)), selected]
