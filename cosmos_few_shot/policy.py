"""The policy: features and robot states -> a chunk of 16 actions (the MLP and training settings of R3M)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cosmos_few_shot.data import select
from cosmos_few_shot.methods import PROTOCOL, feature_file
from cosmos_few_shot.representations import Features, Spec

STD_EPS = 1e-6


class MLP(nn.Module):
    """BatchNorm, two 256-unit tanh layers, and an output layer that starts 100 times smaller than usual."""

    def __init__(self, input_dim: int, action_dim: int) -> None:
        super().__init__()
        sizes = (input_dim, *PROTOCOL.hidden, PROTOCOL.chunk * action_dim)
        self.action_dim = action_dim
        self.norm = nn.BatchNorm1d(input_dim)
        self.layers = nn.ModuleList(nn.Linear(n, m) for n, m in zip(sizes, sizes[1:]))
        with torch.no_grad():
            self.layers[-1].weight.mul_(1e-2)
            self.layers[-1].bias.mul_(1e-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        for layer in self.layers[:-1]:
            x = torch.tanh(layer(x))
        return self.layers[-1](x).view(-1, PROTOCOL.chunk, self.action_dim)


@dataclass
class Policy:
    """A trained MLP with everything that is needed to run it."""

    method: str
    benchmark: str
    task: str
    k: int
    data_seed: int
    spec: Spec                        # of the features it was trained on
    mlp: MLP
    action_mean: torch.Tensor         # [action_dim], of the training windows
    action_std: torch.Tensor

    @torch.inference_mode()
    def act(self, features: Features, states: np.ndarray) -> np.ndarray:
        """A chunk of actions [16, action_dim] from the representation's features and the states at t - 1 and t."""
        device = self.action_mean.device
        parts = [torch.as_tensor(states, dtype=torch.float32, device=device).flatten()]
        if feature_file(self.method):
            parts.insert(0, select(self.method, features[feature_file(self.method)]).to(device))
        chunk = self.mlp(torch.cat(parts)[None])[0]
        return (chunk * (self.action_std + STD_EPS) + self.action_mean).cpu().numpy()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"method": self.method, "benchmark": self.benchmark, "task": self.task, "k": self.k,
                  "data_seed": self.data_seed, "spec": self.spec.to_dict(), "mlp": self.mlp.state_dict(),
                  "action_mean": self.action_mean, "action_std": self.action_std}
        partial = path.with_name(f"{path.name}.{os.getpid()}.partial")     # an interrupted save must not look like one
        torch.save({key: _to_cpu(value) for key, value in record.items()}, partial)
        partial.replace(path)

    @classmethod
    def load(cls, path: Path, device: str = "cuda") -> Policy:
        try:
            record = torch.load(path, map_location="cpu", weights_only=True)
        except (EOFError, RuntimeError) as error:
            raise SystemExit(f"{path} is damaged: delete it to train it again ({error})") from error
        record["spec"] = Spec.from_dict(record["spec"])
        weights = record["mlp"]
        mlp = MLP(len(weights["norm.weight"]), len(record["action_mean"]))
        mlp.load_state_dict(weights)
        record["mlp"] = mlp.to(device).eval()
        record |= {key: record[key].to(device) for key in ("action_mean", "action_std")}
        return cls(**record)


def _to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.cpu()
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    return value
