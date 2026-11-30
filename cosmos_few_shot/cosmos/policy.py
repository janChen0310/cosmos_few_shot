"""Cosmos3-Nano in policy mode: it denoises the future frames and a 16-step action chunk, given the current frame, the
instruction and (optionally) two robot states.

Two ways to run it:

- one forward pass at the highest noise level (timestep 1000) with fixed noise: the cosmos_policy_* methods;
- the framework's own sampler (UniPC, 30 steps, shift 10, guidance 1), read at chosen steps: cosmos_official_* and the
  layer x step maps of Fig. 2.

Cosmos has no embodiment for the three benchmarks, so the samples borrow the one of DROID (a Franka arm).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from cosmos_few_shot.cosmos.capture import StopSampling, TokenMeans
from cosmos_few_shot.methods import PROTOCOL

SEED = 0                              # of the noise; the features depend strongly on it
NOISE_LEVEL_1 = 1000.0                # the timestep of the one forward pass
SAMPLER_STEPS, SAMPLER_SHIFT = 30, 10.0      # the framework's defaults for policy mode


def noise_levels() -> np.ndarray:
    """The noise level (sigma, 1 to 0) of each sampler step.  The network is told int(1000 sigma): 999 to 256."""
    linear = 0.999 * (1 - np.arange(SAMPLER_STEPS) / SAMPLER_STEPS)
    return (SAMPLER_SHIFT * linear / (1 + (SAMPLER_SHIFT - 1) * linear)).astype(np.float32)


def scale_states(states: np.ndarray, low: Sequence[float], high: Sequence[float]) -> torch.Tensor:
    """Robot states [2, P] scaled by the joint limits to [-1, 1], as Cosmos expects action values."""
    q, lo, hi = (torch.as_tensor(np.asarray(x, dtype=np.float32)) for x in (states, low, high))
    return 2.0 * (q - lo) / (hi - lo) - 1.0


def make_batch(model: Any, frame: np.ndarray, prompt: str, fps: int, action_channels: int,
               state_rows: torch.Tensor | None) -> dict:
    """The framework's input for one sample: current frame uint8 [256, 256, 3], instruction, optional state rows [2, P].

    The state rows are zero-padded to the action width (64) and put in front of the 16 action rows, as given (not
    predicted) rows.  Action channels beyond `action_channels` are masked by the framework.
    """
    from cosmos_framework.data.vfm.action.transforms import build_sequence_plan_from_mode
    from cosmos_framework.inference.action import build_action_batch
    from cosmos_framework.inference.args import ModelMode
    from cosmos_framework.inference.inference import _finalize_data_batch

    action = torch.zeros(PROTOCOL.chunk, model.config.max_action_dim)
    batch = build_action_batch(
        video=torch.from_numpy(frame.copy()).permute(2, 0, 1).unsqueeze(1).contiguous(),        # [3, 1, H, W]
        action=action, raw_action_dim=action_channels, prompt=prompt, view_point="third_person_view",
        domain_name="droid_lerobot", model_mode=ModelMode.POLICY, action_chunk_size=PROTOCOL.chunk, fps=fps,
        resolution="256", input_video_key=model.input_video_key, batch_size=1, device="cuda")
    if state_rows is not None:
        rows = torch.zeros(len(state_rows), action.shape[1])
        rows[:, :state_rows.shape[1]] = state_rows
        batch["action"] = [[torch.cat([rows, action])]]
        batch["sequence_plan"] = [build_sequence_plan_from_mode(
            mode="policy", video_length=PROTOCOL.chunk + 1, action_length=PROTOCOL.chunk + len(rows), has_text=True,
            num_history_actions=len(rows))]
    return _finalize_data_batch(data_batch=batch, batch_size=1, model=model)


@torch.inference_mode()
def one_pass(model: Any, batch: dict, layers: Sequence[str], align_noise: bool) -> dict[str, torch.Tensor]:
    """Token means [1, layer, 4096] of one forward pass at noise level 1.

    With `align_noise`, the 16 action rows get the noise they would have behind two state rows.  (The framework fills
    the action rows from one random stream, so removing the state rows would also change the noise of the others.)
    """
    plans, clean, text, _, noise = model._prepare_inference_data(batch, seed=[SEED], has_negative_prompt=False)
    if align_noise:
        from cosmos_framework.utils.misc import arch_invariant_rand

        rows, width = clean.x0_tokens_action[0].shape                # the action noise is the end of the flat vector
        drawn = arch_invariant_rand((rows + PROTOCOL.state_history, width), noise[0].dtype, noise[0].device, SEED)
        drawn[:, clean.raw_action_dim[0]:] = 0                       # the channels that the framework masks
        noise[0][-rows * width:] = drawn[PROTOCOL.state_history:].reshape(-1)
    with TokenMeans(model, layers, evaluations=(1,)) as means:
        model._get_velocity(noise_x=noise, timestep=torch.full((1, 1), NOISE_LEVEL_1), text_tokens=text,
                            sequence_plans=plans, gen_data_clean=clean)
    return means.result()


@torch.inference_mode()
def official_sampler(model: Any, batch: dict, layers: Sequence[str],
                     steps: Sequence[int]) -> tuple[dict[str, torch.Tensor], list[float]]:
    """Token means [step, layer, 4096] at the given sampler steps (1-30), and the timesteps of these steps.

    Guidance 1 means one network evaluation per step.  The sampler is left after the last step that is read, because
    later steps cannot change it.
    """
    with TokenMeans(model, layers, steps, stop=max(steps) < SAMPLER_STEPS) as means:
        try:
            model.generate_samples_from_batch(batch, guidance=1.0, seed=[SEED], n_sample=1, num_steps=SAMPLER_STEPS,
                                              shift=SAMPLER_SHIFT)
        except StopSampling:
            pass
    if means.evaluation not in (max(steps), SAMPLER_STEPS):
        raise RuntimeError(f"{means.evaluation} network evaluations: not one per sampler step")
    return means.result(), [means.timesteps[step - 1] for step in steps]
