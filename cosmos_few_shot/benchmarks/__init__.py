"""The three simulation benchmarks: evaluation environments and demonstrations."""
from __future__ import annotations

from importlib import import_module
from types import ModuleType

from cosmos_few_shot.benchmarks.common import Env, Task

__all__ = ["Env", "Task", "get_task", "make_env", "module"]


def module(benchmark: str) -> ModuleType:
    """The module of a benchmark (imported on demand, so that one benchmark does not need the others' simulators)."""
    return import_module(f"cosmos_few_shot.benchmarks.{benchmark}")


def get_task(benchmark: str, task: str) -> Task:
    return module(benchmark).TASKS[task]


def make_env(benchmark: str, task: str) -> Env:
    """The evaluation environment of a task.

    Render one environment at a time per process: close() it, and drop every reference to it, before the next one
    renders.  Otherwise MuJoCo's OpenGL contexts get mixed up, and frames turn wrong or black without an error.
    """
    return module(benchmark).make_env(get_task(benchmark, task))
