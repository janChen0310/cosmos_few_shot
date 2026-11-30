"""Cosmos3-Nano in reasoner mode: a vision-language model (its visual encoder and its understanding tower).

The image precedes the instruction and attention is causal, so the image tokens read here do not depend on the
instruction.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

IMAGE_TOKENS = 64                     # the model's processor enlarges the 224-pixel crop to 256: 8 x 8 tokens


@torch.inference_mode()
def image_token_means(model: Any, crop: np.ndarray, prompt: str, layers: Sequence[str]) -> torch.Tensor:
    """Mean over the 64 image tokens at each layer, float32 [layer, 4096], for a crop uint8 [224, 224, 3].

    Runs the framework's text generation with one new token, which is a single pass over the prompt.  In this mode the
    blocks are not called as modules, so "layer_08" is read where block 9 normalizes its input (the same tensor: block
    8's output).  Below layer 3 that tensor also holds visual features that the framework adds in between.
    """
    from PIL import Image

    language_model = model.net.language_model
    text_model = language_model.model
    states: dict[str, torch.Tensor] = {}
    calls: dict[str, int] = {}

    def keep(name: str, state: torch.Tensor) -> None:
        states[name] = state
        calls[name] = calls.get(name, 0) + 1

    hooks = [text_model.embed_tokens.register_forward_hook(lambda module, args, output: keep("ids", args[0])),
             text_model.norm.register_forward_hook(lambda module, args, output: keep("final", output))]
    for layer in layers:
        if layer != "final":
            successor = text_model.layers[int(layer.removeprefix("layer_")) + 1]
            hooks.append(successor.input_layernorm.register_forward_pre_hook(
                lambda module, args, name=layer: keep(name, args[0])))
    try:
        model.generate_reasoner_text([prompt], 1, images=[Image.fromarray(crop)], do_sample=False)
    finally:
        for hook in hooks:
            hook.remove()
    if set(calls) != {"ids", "final", *layers} or set(calls.values()) != {1}:
        raise RuntimeError(f"expected one pass over the prompt, but the hooks were called {calls} times")

    is_image = states["ids"][0] == language_model.config.image_token_id
    if int(is_image.sum()) != IMAGE_TOKENS:
        raise RuntimeError(f"{int(is_image.sum())} image tokens in the prompt, expected {IMAGE_TOKENS}")
    return torch.stack([states[layer][0, is_image].float().mean(dim=0) for layer in layers])
