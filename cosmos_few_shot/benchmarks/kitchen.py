"""Franka Kitchen: Gymnasium-Robotics' FrankaKitchen-v1, with demonstrations from Minari's D4RL/kitchen/partial-v2.

The demonstrations are human teleoperation trajectories of several subtasks each (Relay Policy Learning), re-recorded in
this environment by Minari.  Three subtasks are ever completed first, that is, from the state an evaluation episode
starts in: these are the tasks.

The source holds states, no images.  Frames are rendered by writing each recorded state into the simulator.  Replaying
the recorded actions would drift, because the controller acts on the noisy observation.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from cosmos_few_shot.benchmarks.common import Demonstration, Env, Task, resize, window_steps

DATASET = "D4RL/kitchen/partial-v2"
N_DEMONSTRATIONS = 50
KEEP_AFTER_SUCCESS = 8                # a demonstration is cut this many steps after the subtask is completed
GOAL_DISTANCE = 0.3                   # the environment's own completion threshold (joint coordinates)


def _task(name: str, prompt: str, horizon: int, targets: tuple[str, ...]) -> Task:
    # Success is R3M's rule: the subtask is complete on more than 5 steps of the episode.
    return Task("kitchen", name, prompt, fps=12, horizon=horizon, goal_steps=5, state_dim=9, action_dim=9,
                targets=targets)


TASKS = {t.name: t for t in (
    _task("microwave", "open the microwave door", 150, ("microwave_door_angle",)),
    _task("kettle", "move the kettle onto the back burner", 150, ("kettle_x", "kettle_y", "kettle_z")),
    _task("bottom-burner", "turn on the bottom burner knob", 200, ("bottom_left_knob_angle",)),
)}


def element(task: Task) -> str:
    """The environment's name of the subtask."""
    return task.name.replace("-", " ")


def _gym_env(task: Task, render: bool = True) -> Any:
    import gymnasium
    import gymnasium_robotics

    gymnasium.register_envs(gymnasium_robotics)
    # With these two options the reward is 1 on every step on which the subtask is complete, and the episode goes on.
    options: dict[str, Any] = {"tasks_to_complete": [element(task)], "terminate_on_tasks_completed": False,
                               "remove_task_when_completed": False, "max_episode_steps": task.horizon}
    if render:                        # the environment's default free camera
        options |= {"render_mode": "rgb_array", "width": 256, "height": 256}
    return gymnasium.make("FrankaKitchen-v1", **options)


class KitchenEnv(Env):
    """The seed changes the observation noise only; every episode starts from the same state."""

    def state_of(self, observation: Any) -> np.ndarray:
        return super().state_of(observation["observation"])     # 7 arm joints, 2 finger joints

    def at_goal(self, reward: float, info: dict) -> bool:
        return reward > 0


def make_env(task: Task) -> KitchenEnv:
    return KitchenEnv(task, _gym_env(task))


def state_limits(task: Task) -> tuple[np.ndarray, np.ndarray]:
    """The joint limits of the simulator model, which scale the state rows given to Cosmos."""
    env = _gym_env(task, render=False)
    limits = env.unwrapped.robot_env.model.jnt_range[:task.state_dim].copy()
    env.close()
    return limits[:, 0], limits[:, 1]


# ---------------------------------------------------------------- demonstrations

def first_completed(observations: np.ndarray) -> tuple[int, str] | None:
    """(step, element) of the first subtask a recorded trajectory [T, 59] completes."""
    from gymnasium_robotics.envs.franka_kitchen.kitchen_env import OBS_ELEMENT_GOALS, OBS_ELEMENT_INDICES

    completed = []
    for name, indices in OBS_ELEMENT_INDICES.items():
        joints = observations[:, np.asarray(indices) + 9]        # simulator joint q is column q + 9
        done = np.linalg.norm(joints - OBS_ELEMENT_GOALS[name], axis=1) < GOAL_DISTANCE
        if done.any():
            completed.append((int(np.argmax(done)), name))
    return min(completed, default=None)


def recorded_episodes(task: Task) -> Iterator[tuple[int, np.ndarray, np.ndarray, int]]:
    """(id, observations, actions, number of steps to keep) of the episodes that complete the subtask first."""
    import minari

    for episode in minari.load_dataset(DATASET, download=True).iterate_episodes():
        observations = np.asarray(episode.observations["observation"], dtype=np.float64)
        first = first_completed(observations)
        if first is None or first[1] != element(task) or first[0] == 0:      # 0: complete from the start
            continue
        yield (episode.id, observations, np.asarray(episode.actions, dtype=np.float32),
               min(first[0] + KEEP_AFTER_SUCCESS, len(episode.actions)))


def inject_state(env: Any, observation: np.ndarray) -> None:
    """Write a recorded step's full state into the simulator."""
    import mujoco

    robot = env.unwrapped.robot_env
    robot.data.qpos[:9], robot.data.qpos[9:30] = observation[0:9], observation[18:39]
    robot.data.qvel[:9], robot.data.qvel[9:29] = observation[9:18], observation[39:59]
    mujoco.mj_forward(robot.model, robot.data)


def demonstrations(task: Task, render: bool = True) -> Iterator[Demonstration]:
    """The first 50 qualifying episodes, in the dataset's order."""
    from itertools import islice

    from gymnasium_robotics.envs.franka_kitchen.kitchen_env import OBS_ELEMENT_INDICES

    columns = np.asarray(OBS_ELEMENT_INDICES[element(task)])[:len(task.targets)] + 9
    env = _gym_env(task, render)
    env.reset(seed=0)
    for number, observations, actions, n_steps in islice(recorded_episodes(task), N_DEMONSTRATIONS):
        frames = {}
        for step in window_steps(n_steps) if render else ():
            inject_state(env, observations[step])
            frames[step] = resize(env.render())
        yield Demonstration(states=observations[:n_steps, :task.state_dim].astype(np.float32),
                            actions=actions[:n_steps], objects=observations[:n_steps, columns], frames=frames,
                            source={"dataset": DATASET, "episode": int(number)})
    env.close()
