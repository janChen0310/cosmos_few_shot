"""MetaWorld: Meta-World 3.1.1's goal-observable v3 environments, with demonstrations by its scripted experts.

Two properties of these environments matter for an evaluation:

- They ignore the seed given to reset() and draw every scene from NumPy's global generator, which the paper's
  evaluations did not seed.  The released demonstrations cannot be generated again; `demonstrations` makes new ones in
  the same way.
- The images come from MuJoCo's free camera, which looks at the median geom position of the first scene it renders.  In
  hammer, button-press and drawer-open this point depends on the scene.  It differs by up to 2.2 cm between
  environments, from that of the demonstrations too, and stays as it is for the life of an environment.  As in the
  paper, every evaluation seed should get its own environment.  The shift costs success, on hammer most: `r3m` (k = 25)
  succeeded in 19% of 300 episodes in environments with their own camera and in 91% with the demonstrations' camera.
"""
from __future__ import annotations

import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np

from cosmos_few_shot.benchmarks.common import Demonstration, Env, Task
from cosmos_few_shot.methods import PROTOCOL

N_DEMONSTRATIONS = 40
MAX_STEPS = 175                       # of a demonstration
KEEP_SUCCESS_STEPS = 8                # a demonstration ends at its 8th successful step


def _task(name: str, prompt: str, targets: tuple[str, ...]) -> Task:
    # The state is the end-effector position and the gripper opening; an episode succeeds if any step does.
    return Task("metaworld", name, prompt, fps=10, horizon=500, goal_steps=0, state_dim=4, action_dim=4,
                targets=targets)


TASKS = {t.name: t for t in (
    _task("assembly", "assemble the ring onto the peg",
          ("wrench_handle_x", "wrench_handle_y", "wrench_handle_z", "peg_x", "peg_y")),
    _task("bin-picking", "pick up the block and place it in the bin", ("cube_x", "cube_y", "cube_z")),
    _task("button-press", "press the button", ("button_x", "button_y")),
    _task("drawer-open", "open the drawer", ("drawer_handle_x", "drawer_handle_y")),
    _task("hammer", "hammer the nail", ("hammer_x", "hammer_y", "hammer_z")),
)}


def _metaworld_env(task: Task, render: bool = True) -> Any:
    import metaworld

    env = metaworld.ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE[f"{task.name}-v3-goal-observable"](
        render_mode="rgb_array" if render else None)
    env._freeze_rand_vec = False      # draw a new scene at every reset
    return env


def expert(task: Task) -> Any:
    """The scripted expert: observation -> action."""
    import metaworld.policies

    warnings.filterwarnings("ignore", message=r"Constant\(s\) may be too high")     # the experts saturate on purpose
    return metaworld.policies.ENV_POLICY_MAP[f"{task.name}-v3"]()


def make_env(task: Task) -> Env:
    """The seed of reset() has no effect."""
    return Env(task, _metaworld_env(task))


# ---------------------------------------------------------------- demonstrations

def demonstrations(task: Task, render: bool = True) -> Iterator[Demonstration]:
    """New rollouts of the scripted expert: the first 40 that succeed."""
    env, policy = make_env(task), expert(task)
    kept = attempt = 0
    while kept < N_DEMONSTRATIONS:
        np.random.seed(attempt)
        observation = np.asarray(env.env.reset(seed=attempt)[0], dtype=np.float32)
        states, actions, frames, successes = [], [], {}, 0
        for step in range(MAX_STEPS):
            actions.append(np.asarray(policy.get_action(observation), dtype=np.float32))      # stored unclipped
            states.append(observation[:task.state_dim])
            if render and step % PROTOCOL.window_stride == 0:
                frames[step] = env.frame()
            observation, _, _, _, info = env.env.step(np.clip(actions[-1], -1, 1))
            observation = np.asarray(observation, dtype=np.float32)
            successes += env.at_goal(0.0, info)
            if successes == KEEP_SUCCESS_STEPS:
                break
        if successes:
            yield Demonstration(np.array(states), np.array(actions), None, frames, {"seed": attempt})
            kept += 1
        attempt += 1
    env.close()


def replay(task: Task, draws: list[list[float]], states: dict[int, np.ndarray], actions: np.ndarray,
           last_step: int) -> np.ndarray:
    """The object state at steps 0 ... last_step of a released demonstration, by replaying the expert.

    The released demonstrations stored no simulator state.  `draws` are the two scene draws of the episode's reset
    (labels/metaworld_scenes.json in the dataset).  Meta-World runs the episode on the second.  Frame 0 of assembly and
    drawer-open still shows the first, so its targets come from the first as well; in the other tasks the first has no
    effect and is stored as a copy of the second.

    The scenes were recovered from the recorded actions (the peg of assembly's first draw: from frame 0).  On such a
    scene, the expert must reproduce the recorded states ({step: state}) and actions [steps, 4].  This checks the
    second draw, because the expert reads the object's position at every step.
    """
    env, policy = _metaworld_env(task, render=False), expert(task)
    scenes = iter(draws)

    def next_scene() -> np.ndarray:
        env._last_rand_vec = np.array(next(scenes))
        return env._last_rand_vec

    env._get_state_rand_vec = next_scene
    observation = np.asarray(env.reset()[0], dtype=np.float64)
    objects = []
    for step in range(last_step + 1):
        seen = observation.astype(np.float32)
        action = np.asarray(policy.get_action(seen), dtype=np.float32)
        error = np.abs(action - actions[step]).max()
        if step in states:
            error = max(error, np.abs(seen[:task.state_dim] - states[step]).max())
        if error > 1e-4:
            raise ValueError(f"{task.name}: the replay differs from the demonstration by {error:.2g} at step {step}")
        peg = draws[0 if step == 0 else 1][3:5] if task.name == "assembly" else []
        objects.append([*observation[4:4 + len(task.targets) - len(peg)], *peg])
        observation = np.asarray(env.step(np.clip(action, -1, 1))[0], dtype=np.float64)
    env.close()
    return np.array(objects)
