"""Closed-loop evaluation: predict 16 actions, execute the first 8, observe, predict again."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable

import numpy as np

from cosmos_few_shot.benchmarks import Env
from cosmos_few_shot.methods import PROTOCOL

Act = Callable[[np.ndarray, np.ndarray], np.ndarray]      # (frame, states [2, P]) -> action chunk [16, A]


def run_episode(env: Env, act: Act, seed: int) -> bool:
    """Whether one episode succeeds."""
    state = env.reset(seed)
    history = deque([state] * PROTOCOL.state_history, maxlen=PROTOCOL.state_history)
    steps, over = 0, False
    while not over:
        chunk = act(env.frame(), np.stack(history))
        for action in chunk[:PROTOCOL.execute]:
            state, over = env.step(action)
            history.append(state)
            steps += 1
            over = over or steps == env.task.horizon
            if over:
                break
    return env.success


def evaluate(env: Env, act: Act, eval_seed: int, episodes: int = PROTOCOL.episodes_per_eval_seed) -> list[bool]:
    """The outcomes of the episodes of one evaluation seed: episode i is reset with seed eval_seed + i."""
    return [run_episode(env, act, eval_seed + i) for i in range(episodes)]
