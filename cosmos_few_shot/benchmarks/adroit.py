"""Adroit hand: Gymnasium-Robotics' pen and relocate, with demonstrations from D4RL's hand_dapg_v1 expert files.

Horizon and success are R3M's: pen 100 steps, relocate 200, and an episode succeeds if the goal is achieved on more than
20 (pen) or 25 (relocate) steps in total.  Gymnasium registers 200 steps for both, so the horizon is set explicitly.

The source holds states, no images.  Frames are rendered by writing each recorded state into the simulator.  Replaying
the recorded actions would not work: the experts were trained under other dynamics (mujoco-py).
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np

from cosmos_few_shot.benchmarks.common import Demonstration, Env, Task, resize, window_steps

N_DEMONSTRATIONS = 200
ENV_ID = {"pen": "AdroitHandPen-v1", "relocate": "AdroitHandRelocate-v1"}
D4RL_URL = "https://rail.eecs.berkeley.edu/datasets/offline_rl/hand_dapg_v1/{}-expert-v1.hdf5"
D4RL_SHA256 = {"pen": "3791b8ca6a802061770af2977c051ac3ae261488210ce73788760a5b8308f374",
               "relocate": "ab13714637424e636e768fff1351900dbe5155c5c4529eace97fa1f97a2fd03b"}
CAMERA_POSITION, CAMERA_EULER = (-0.8, -0.8, 0.8), (0.785, -0.785, -0.785)      # R3M's "view_1"


def _xyz(*names: str) -> tuple[str, ...]:
    return tuple(f"{name}_{axis}" for name in names for axis in "xyz")


TASKS = {t.name: t for t in (
    Task("adroit", "pen", "reorient the pen to match the target orientation", fps=10, horizon=100, goal_steps=20,
         state_dim=24, action_dim=24, targets=_xyz("pen", "pen_axis", "target_axis")),
    Task("adroit", "relocate", "pick up the ball and move it to the target position", fps=10, horizon=200,
         goal_steps=25, state_dim=30, action_dim=30, targets=_xyz("ball", "target")),
)}


def _gym_env(task: Task, render: bool = True) -> Any:
    import gymnasium
    import gymnasium_robotics
    import mujoco

    gymnasium.register_envs(gymnasium_robotics)
    options: dict[str, Any] = {"max_episode_steps": task.horizon}
    if render:
        options |= {"render_mode": "rgb_array", "width": 256, "height": 256, "camera_name": "fixed"}
    env = gymnasium.make(ENV_ID[task.name], **options)
    model = env.unwrapped.model       # move the model's one fixed camera to R3M's view
    camera = model.camera("fixed").id
    orientation = np.zeros(4)
    mujoco.mju_euler2Quat(orientation, np.array(CAMERA_EULER), "xyz")
    model.cam_pos[camera], model.cam_quat[camera] = CAMERA_POSITION, orientation
    return env


def make_env(task: Task) -> Env:
    """The seed changes the target orientation (pen) or the ball and target positions (relocate)."""
    return Env(task, _gym_env(task))


def state_limits(task: Task) -> tuple[np.ndarray, np.ndarray]:
    """The joint limits of the simulator model, which scale the state rows given to Cosmos."""
    env = _gym_env(task, render=False)
    limits = env.unwrapped.model.jnt_range[:task.state_dim].copy()
    env.close()
    return limits[:, 0], limits[:, 1]


# ---------------------------------------------------------------- demonstrations

def d4rl_file(task: Task) -> Path:
    """The D4RL expert file of a task in $D4RL_DIR (default ~/.d4rl), downloaded if it is missing (0.3 or 0.7 GB)."""
    path = Path(os.environ.get("D4RL_DIR", "~/.d4rl")).expanduser() / f"{task.name}-expert-v1.hdf5"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {path}", flush=True)
        partial = path.with_name(path.name + ".partial")
        urllib.request.urlretrieve(D4RL_URL.format(task.name), partial)
        partial.replace(path)
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 24):
            digest.update(block)
    if digest.hexdigest() != D4RL_SHA256[task.name]:
        raise SystemExit(f"{path} is not the file the paper used (sha256 {digest.hexdigest()}): delete it to download "
                         "it again")
    return path


def solved(task: Task, observations: np.ndarray) -> np.ndarray:
    """Whether the goal is achieved at each step [T], from the recorded observations, as the environment decides it."""
    if task.name == "pen":
        distance = np.linalg.norm(observations[:, 39:42], axis=1)
        alignment = np.einsum("ij,ij->i", observations[:, 33:36], observations[:, 36:39])
        return (distance < 0.075) & (alignment > 0.95)
    return np.linalg.norm(observations[:, 36:39], axis=1) < 0.1


def recorded_episodes(task: Task) -> Iterator[dict[str, Any]]:
    """The expert episodes that run the full horizon, are not solved at the start and succeed, in file order."""
    import h5py

    with h5py.File(d4rl_file(task), "r") as file:
        ends = np.flatnonzero(file["timeouts"][:] | file["terminals"][:])
        starts = np.r_[0, ends[:-1] + 1]
        for number, (start, end) in enumerate(zip(starts, ends + 1)):
            if end - start != task.horizon:
                continue
            observations = file["observations"][start:end].astype(np.float64)
            at_goal = solved(task, observations)
            if at_goal[0] or at_goal.sum() <= task.goal_steps:
                continue
            yield {"episode": number, "observations": observations,
                   "actions": np.clip(file["actions"][start:end].astype(np.float32), -1, 1),
                   **{key: file[f"infos/{key}"][start:end].astype(np.float64)
                      for key in ("qpos", "qvel", "desired_orien") if f"infos/{key}" in file}}


def place_objects(env: Any, episode: dict[str, Any]) -> None:
    """Relocate: put the ball and the target where they were in this episode.

    They are not part of the recorded state, and D4RL stores one constant for all episodes.  The first observation holds
    palm - ball (30:33) and palm - target (33:36), and the palm follows from the joint angles.
    """
    u = env.unwrapped
    ball, target = u.model.body("Object").id, u.model.site("target").id
    u.set_state(episode["qpos"][0], episode["qvel"][0])
    palm = u.data.site_xpos[u.model.site("S_grasp").id].copy()
    first = episode["observations"][0]
    u.model.body_pos[ball] = palm - first[30:33] - episode["qpos"][0][30:33]      # less the ball's own joints
    u.model.site_pos[target] = palm - first[33:36]


def inject_state(env: Any, task: Task, episode: dict[str, Any], step: int) -> None:
    """Write a recorded step's full state into the simulator."""
    if task.name == "pen":            # the target orientation belongs to the state
        env.unwrapped.set_env_state({key: episode[key][step] for key in ("qpos", "qvel", "desired_orien")})
    else:
        env.unwrapped.set_state(episode["qpos"][step], episode["qvel"][step])


def object_state(env: Any, task: Task) -> np.ndarray:
    """The probe targets in the simulator's current state."""
    model, data = env.unwrapped.model, env.unwrapped.data

    def site(name: str) -> np.ndarray:
        return data.site_xpos[model.site(name).id]

    position = data.xpos[model.body("Object").id]
    if task.name == "relocate":
        return np.concatenate([position, site("target")])
    axes = [site(f"{name}_top") - site(f"{name}_bottom") for name in ("object", "target")]
    return np.concatenate([position, *(axis / np.linalg.norm(axis) for axis in axes)])


def demonstrations(task: Task, render: bool = True) -> Iterator[Demonstration]:
    """The first 200 qualifying episodes."""
    env = _gym_env(task, render)
    env.reset(seed=0)
    for episode in islice(recorded_episodes(task), N_DEMONSTRATIONS):
        if task.name == "relocate":
            place_objects(env, episode)
        n_steps = len(episode["actions"])
        objects, frames = np.empty((n_steps, len(task.targets))), {}
        for step in range(n_steps):
            inject_state(env, task, episode, step)
            objects[step] = object_state(env, task)
            if render and step in window_steps(n_steps):
                frames[step] = resize(env.render())
        yield Demonstration(states=episode["observations"][:, :task.state_dim].astype(np.float32),
                            actions=episode["actions"], objects=objects, frames=frames,
                            source={"dataset": f"hand_dapg_v1/{task.name}-expert-v1.hdf5",
                                    "episode": episode["episode"]})
    env.close()
