"""The probe targets of Fig. 2: where the task's object (and goal) is in every probe frame.

- Kitchen and Adroit: the recorded state of the source demonstrations (Adroit: forward kinematics of it).
- MetaWorld: the demonstrations stored no simulator state.  labels/metaworld_scenes.json of the dataset holds the scene
  of every released episode; replaying the scripted expert on it must reproduce the recorded states and actions, and
  gives the object's position (benchmarks/metaworld.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cosmos_few_shot.benchmarks import get_task, module
from cosmos_few_shot.data import parse_window_id, task_dir
from cosmos_few_shot.methods import PROTOCOL
from cosmos_few_shot.probe import make_folds
from cosmos_few_shot.splits import union_windows


def probe_labels(root: Path, benchmark: str, task: str) -> dict[str, np.ndarray]:
    """The arrays of labels/<benchmark>/<task>.npz: names, obj [N, d], obj_dims, obj_valid, fold."""
    names = [window["name"] for window in union_windows(root, benchmark, task)]
    steps = {}                        # episode -> {step of a probe frame}
    for name in names:
        episode, step = parse_window_id(name)
        steps.setdefault(episode, []).append(step)
    objects = (metaworld_objects if benchmark == "metaworld" else source_objects)(root, benchmark, task, steps)
    obj = np.array([objects[episode][step] for episode, step in map(parse_window_id, names)])
    return {"names": np.array(names), "obj": obj, "obj_dims": np.array(get_task(benchmark, task).targets),
            "obj_valid": np.ones(len(names), dtype=bool), "fold": make_folds(names).astype(np.int8)}


def source_objects(root: Path, benchmark: str, task: str, steps: dict[int, list[int]]) -> dict[int, np.ndarray]:
    """{episode: object state of every step}, from the source; the released states and actions must be the source's."""
    bench, folder = module(benchmark), task_dir(root, benchmark, task)
    objects = {}
    for episode, demo in enumerate(bench.demonstrations(bench.TASKS[task], render=False)):
        for step in steps.get(episode, ()):
            name = bench.TASKS[task].window_name(episode, step)
            q_history, action = (np.load(folder / kind / f"{name}.npy") for kind in ("q_history", "action"))
            if not (np.array_equal(q_history[-1], demo.states[step])
                    and np.array_equal(action, demo.actions[step:step + PROTOCOL.chunk])):
                raise ValueError(f"{name}: the released window is not the source's")
        objects[episode] = demo.objects
    return objects


def metaworld_objects(root: Path, benchmark: str, task: str, steps: dict[int, list[int]]) -> dict[int, np.ndarray]:
    """{episode: object state of every step up to the last probe frame}, by replaying the scripted expert."""
    bench, folder = module(benchmark), task_dir(root, benchmark, task)
    scenes = json.loads((root / "labels" / "metaworld_scenes.json").read_text())[task]
    objects = {}
    for episode, episode_steps in steps.items():
        states, actions = {}, {}
        for step in episode_steps:    # the windows hold the states at step - 1 and step, and 16 actions
            name = bench.TASKS[task].window_name(episode, step)
            states[max(step - 1, 0)], states[step] = np.load(folder / "q_history" / f"{name}.npy")
            actions |= dict(enumerate(np.load(folder / "action" / f"{name}.npy"), start=step))
        objects[episode] = bench.replay(bench.TASKS[task], scenes[str(episode)], states,
                                        np.array([actions[step] for step in range(len(actions))]), max(episode_steps))
    return objects
