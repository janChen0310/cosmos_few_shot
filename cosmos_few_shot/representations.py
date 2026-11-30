"""From an observation to the features a policy reads.  Extraction and closed-loop evaluation both use this module.

A `Spec` holds everything that determines the features of a task.  It is stored with the extracted features and with
every policy trained on them, and evaluation builds the representation from the policy's own Spec.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from cosmos_few_shot.data import conditioning
from cosmos_few_shot.methods import LAYERS, SOURCES, feature_file, source_of


@dataclass(frozen=True)
class Spec:
    """The inputs of a source (a key of SOURCES, cosmos_policy_map, or "" for proprio) besides the frame and states."""

    source: str
    prompt: str                                   # the instruction
    fps: int = 0                                  # policy mode: the frame rate given to Cosmos
    state_rows: bool = False                      # policy mode: are the robot states in Cosmos's input?
    state_low: tuple[float, ...] = ()             # ... and the joint limits that scale them
    state_high: tuple[float, ...] = ()
    action_channels: int = 0                      # policy mode: how many of the 64 action channels are noised

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> Spec:
        return cls(**{key: tuple(value) if isinstance(value, list) else value for key, value in values.items()})


def make_spec(source: str, root: Path, benchmark: str, task: str) -> Spec:
    """The Spec of the paper's experiments, for a task of the dataset."""
    task_input = conditioning(root, benchmark, task)
    if source in ("cosmos_policy", "cosmos_policy_map"):
        return Spec(source, task_input["prompt"], task_input["fps"], True, task_input["state_low"],
                    task_input["state_high"], action_channels=64)
    if source == "cosmos_policy_nostate":
        return Spec(source, task_input["prompt"], task_input["fps"], action_channels=64)
    if source == "cosmos_official":               # the framework's own setting for the borrowed DROID embodiment
        return Spec(source, task_input["prompt"], task_input["fps"], action_channels=10)
    return Spec(source, task_input["prompt"])


Features = dict[str, torch.Tensor]                # feature file -> [dim], or [layer, dim] for Cosmos (LAYERS)
Representation = Callable[[np.ndarray, np.ndarray], Features]


def build(spec: Spec, files: tuple[str, ...] | None = None, device: str = "cuda") -> Representation:
    """The representation: (frame uint8 [256, 256, 3], robot states [2, P]) -> features.

    `files` limits the work to these feature files of the source (default: all of them).
    """
    files = files or SOURCES[spec.source]
    if not spec.source.startswith("cosmos"):
        from cosmos_few_shot.encoders import Encoder

        encoder = Encoder(spec.source, device)
        return lambda frame, states: {spec.source: encoder(frame)}

    from cosmos_few_shot.cosmos import policy, reasoner
    from cosmos_few_shot.cosmos.model import load_cosmos
    from cosmos_few_shot.encoders import center_crop

    model = load_cosmos()
    if spec.source == "cosmos_vlm":
        return lambda frame, states: {
            "cosmos_vlm": reasoner.image_token_means(model, center_crop(frame), spec.prompt, LAYERS)}

    def batch(frame: np.ndarray, states: np.ndarray) -> dict:
        rows = policy.scale_states(states, spec.state_low, spec.state_high) if spec.state_rows else None
        return policy.make_batch(model, frame, spec.prompt, spec.fps, spec.action_channels, rows)

    if spec.source == "cosmos_official":
        steps = [int(name.removeprefix("cosmos_official_step")) for name in files]

        def sampled(frame: np.ndarray, states: np.ndarray) -> Features:
            means, _ = policy.official_sampler(model, batch(frame, states), LAYERS, sorted(steps))
            return {f"cosmos_official_step{step}": tokens for step, tokens in zip(sorted(steps), means["action"])}

        return sampled

    def forward(frame: np.ndarray, states: np.ndarray) -> Features:
        means = policy.one_pass(model, batch(frame, states), LAYERS, align_noise=not spec.state_rows)
        return {name: means["action" if "action" in name else "vision"][0] for name in files}

    return forward


def build_for(method: str, spec: Spec, device: str = "cuda") -> Representation:
    """The representation of one method; proprio has none and gives no features."""
    if spec.source != (source_of(method) or ""):
        raise ValueError(f"{method} reads {source_of(method)}, not {spec.source}")
    if method == "proprio":
        return lambda frame, states: {}
    return build(spec, (feature_file(method),), device)
