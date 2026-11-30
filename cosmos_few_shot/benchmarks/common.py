"""What the three benchmarks share: task descriptions, evaluation environments, and demonstrations on disk."""
from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cosmos_few_shot.methods import PROTOCOL

FRAME_SIZE = 256                      # every camera image is 256 x 256 RGB
PREFIX = {"metaworld": "mw", "kitchen": "kitchen", "adroit": "adroit"}      # of the window ids


@dataclass(frozen=True)
class Task:
    benchmark: str
    name: str
    prompt: str                       # the instruction given to Cosmos
    fps: int                          # the frame rate given to Cosmos
    horizon: int                      # environment steps of an evaluation episode
    goal_steps: int                   # an episode succeeds if the goal holds on more than this many steps
    state_dim: int
    action_dim: int
    targets: tuple[str, ...]          # what the probe targets of a frame are (labels/ in the dataset)

    def window_name(self, episode: int, step: int) -> str:
        return f"{PREFIX[self.benchmark]}_{self.name}_ep{episode:06d}_t{step:06d}"


class Env:
    """A task's evaluation environment around a Gymnasium one (Kitchen overrides the last two methods)."""

    def __init__(self, task: Task, env: Any) -> None:
        self.task, self.env = task, env
        self.steps_at_goal = 0

    def reset(self, seed: int) -> np.ndarray:
        """Start an episode; returns the robot state."""
        self.steps_at_goal = 0
        observation, _ = self.env.reset(seed=seed)
        return self.state_of(observation)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, bool]:
        """Execute one action, clipped to the action space; returns the robot state and whether the episode is over."""
        space = self.env.action_space
        action = np.clip(action, space.low, space.high).astype(np.float32)
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.steps_at_goal += self.at_goal(reward, info)
        return self.state_of(observation), bool(terminated or truncated)

    @property
    def success(self) -> bool:
        return self.steps_at_goal > self.task.goal_steps

    def close(self) -> None:
        self.env.close()

    def frame(self) -> np.ndarray:
        """The current camera image, uint8 [256, 256, 3]."""
        return resize(self.env.render())

    def state_of(self, observation: Any) -> np.ndarray:
        """The robot state, float32 [state_dim]."""
        return np.asarray(observation, dtype=np.float32)[:self.task.state_dim]

    def at_goal(self, reward: float, info: dict) -> bool:
        """Whether the goal holds after a step."""
        return bool(info.get("success", False))


def resize(image: np.ndarray) -> np.ndarray:
    """A camera image at 256 x 256, as uint8 (bicubic, only if it has another size)."""
    image = np.ascontiguousarray(image, dtype=np.uint8)
    if image.shape[:2] == (FRAME_SIZE, FRAME_SIZE):
        return image
    from PIL import Image

    return np.asarray(Image.fromarray(image).resize((FRAME_SIZE, FRAME_SIZE), Image.BICUBIC))


# ---------------------------------------------------------------- demonstrations

@dataclass(frozen=True)
class Demonstration:
    """One demonstration of T steps."""

    states: np.ndarray                # float32 [T, state_dim]
    actions: np.ndarray               # float32 [T, action_dim]
    objects: np.ndarray | None        # float64 [T, len(task.targets)]: the object / goal state of every step
    frames: dict[int, np.ndarray]     # step -> camera image, for the steps where windows start
    source: dict[str, Any]            # where it comes from


def window_steps(n_steps: int) -> range:
    """The steps at which windows start: every 4th, as long as a full 16-step action chunk fits."""
    return range(0, n_steps - PROTOCOL.chunk + 1, PROTOCOL.window_stride)


def state_history(states: np.ndarray, step: int) -> np.ndarray:
    """The robot states at step - 1 and step; step 0 repeats its own."""
    rows = [max(step - lag, 0) for lag in reversed(range(PROTOCOL.state_history))]
    return states[rows]


def write_demonstrations(folder: Path, task: Task, demonstrations: Iterable[Demonstration],
                         limits: tuple[np.ndarray, np.ndarray] | None) -> int:
    """Write demonstrations in the layout of the dataset's demos/<benchmark>/<task>/; returns the number of windows.

    `limits` are the joint limits of proprio_limits.json (Kitchen and Adroit).
    """
    from PIL import Image

    for name in ("media", "q_history", "action"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    rows, sources = [], []
    for episode, demo in enumerate(demonstrations):
        sources.append(demo.source)
        for step in window_steps(len(demo.actions)):
            name = task.window_name(episode, step)
            paths = {"vision_path": f"media/{name}.png", "q_hist": f"q_history/{name}.npy",
                     "action_chunk": f"action/{name}.npy"}
            Image.fromarray(demo.frames[step]).save(folder / paths["vision_path"])
            np.save(folder / paths["q_hist"], state_history(demo.states, step))
            np.save(folder / paths["action_chunk"], demo.actions[step:step + PROTOCOL.chunk])
            rows.append({
                "name": name,
                "cosmos_sample": {"prompt": task.prompt, "fps": task.fps, "raw_action_dim": task.action_dim,
                                  "vision_path": paths["vision_path"]},
                "sidecars": {"q_hist": paths["q_hist"], "action_chunk": paths["action_chunk"]},
                "task_meta": {"task": f"{task.benchmark}:{task.name}", "episode_id": episode, "timestep": step}})
        print(f"{task.benchmark}/{task.name}: episode {episode}, {len(demo.actions)} steps", flush=True)
    (folder / "cache_manifest.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    metadata = {"train_episodes": list(range(len(sources))), "num_entries": len(rows),
                "stride": PROTOCOL.window_stride, "action_horizon": PROTOCOL.chunk, "sources": sources}
    (folder / "manifest_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if limits is not None:
        low, high = ([float(x) for x in side] for side in limits)
        (folder / "proprio_limits.json").write_text(json.dumps({"lo": low, "hi": high}, indent=2) + "\n")
    return len(rows)
