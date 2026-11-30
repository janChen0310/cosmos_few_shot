"""Read hidden states while cosmos-framework runs the network.  The hooks only listen; they change nothing."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from cosmos_few_shot.methods import PROTOCOL


class StopSampling(Exception):
    """Leaves the sampler after the last evaluation that is read."""


def token_rows(packed: Any) -> dict[str, list[int]]:
    """Rows of the packed token sequence: {"action": the 16 action tokens, "vision": the tokens of the current frame}.

    The framework lists the tokens the model predicts.  Of the action rows these must be the last 16 (the state rows
    come before them); of the image tokens they are the future frames, and the rest is the current frame.
    """
    def ints(values: Any) -> list[int]:
        return [int(v) for v in (values.tolist() if hasattr(values, "tolist") else values)]

    action = ints(packed.action.mse_loss_indexes)
    if action != ints(packed.action.sequence_indexes)[-PROTOCOL.chunk:]:
        raise RuntimeError(f"the predicted action rows {action} are not the last {PROTOCOL.chunk} action rows")
    future = set(ints(packed.vision.mse_loss_indexes))
    current = [row for row in ints(packed.vision.sequence_indexes) if row not in future]
    _, height, width = ints(packed.vision.token_shapes[0])
    if len(current) != height * width:
        raise RuntimeError(f"{len(current)} image tokens are not predicted, but one frame has {height} x {width}")
    return {"action": action, "vision": current}


class TokenMeans:
    """The mean over the action tokens and over the current frame's tokens, per network evaluation and layer.

        with TokenMeans(model, ("layer_08", "final"), evaluations=(1, 30)) as means:
            ...                           # anything that runs model.net
        means.result()["action"]          # float32 [evaluation, layer, 4096]

    "layer_08" is the output of block 8, before the final normalization; "final" is the network's normalized output.
    Evaluations count from 1.  With `stop`, StopSampling is raised right after the last one that is read.
    """

    def __init__(self, model: Any, layers: Sequence[str], evaluations: Sequence[int], stop: bool = False) -> None:
        self.model, self.layers, self.evaluations, self.stop = model, tuple(layers), tuple(evaluations), stop
        self.evaluation = 0                             # the one that is running, or the last one
        self.timesteps: list[float] = []                # of every evaluation
        self._rows: dict[str, torch.Tensor] = {}
        self._means: dict[tuple[str, int, str], torch.Tensor] = {}
        self._hooks: list[Any] = []

    def __enter__(self) -> TokenMeans:
        net = self.model.net
        blocks = net.language_model.model.layers
        self._hooks = [net.register_forward_pre_hook(self._before, with_kwargs=True),
                       net.register_forward_hook(self._after, with_kwargs=True)]
        for layer in self.layers:
            if layer != "final":
                block = blocks[int(layer.removeprefix("layer_"))]
                self._hooks.append(block.register_forward_hook(self._block_hook(layer)))
        return self

    def __exit__(self, *exception: object) -> None:
        for hook in self._hooks:
            hook.remove()

    def result(self) -> dict[str, torch.Tensor]:
        """{"action": ..., "vision": ...}, float32 [evaluation, layer, 4096]; a KeyError if something was never read."""
        return {view: torch.stack([torch.stack([self._means[view, e, layer] for layer in self.layers])
                                   for e in self.evaluations]) for view in ("action", "vision")}

    def _before(self, net: Any, args: tuple, kwargs: dict) -> None:
        packed = kwargs["packed_seq"]
        self.evaluation += 1
        self.timesteps.append(float(packed.action.timesteps.flatten()[0]))
        if self.evaluation in self.evaluations:
            self._rows = {view: torch.tensor(rows) for view, rows in token_rows(packed).items()}

    def _block_hook(self, layer: str) -> Any:
        from cosmos_framework.model.vfm.mot.context_parallel_utils import get_context_parallel_last_hidden_state

        def hook(block: Any, args: tuple, output: Any) -> None:
            if self.evaluation in self.evaluations:
                pack = output[0] if isinstance(output, tuple) else output
                self._keep(layer, get_context_parallel_last_hidden_state(
                    packed_outputs=pack, parallel_dims=getattr(self.model, "parallel_dims", None)))

        return hook

    def _after(self, net: Any, args: tuple, kwargs: dict, output: dict) -> None:
        if self.evaluation in self.evaluations and "final" in self.layers:
            self._keep("final", output["last_hidden_state"])
        if self.stop and self.evaluation == max(self.evaluations):
            raise StopSampling

    def _keep(self, layer: str, hidden: torch.Tensor) -> None:
        for view, rows in self._rows.items():
            self._means[view, self.evaluation, layer] = hidden[rows.to(hidden.device)].float().mean(dim=0)
