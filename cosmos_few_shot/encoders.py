"""The five frozen image encoders of the baselines: a frame -> the mean of its patch tokens (R3M: its embedding).

All encoders and the reasoner mode of Cosmos see the same pixels: the frame resized to 256 (bicubic) and the central
224 x 224 crop.  They differ only in how the values are scaled, as each model expects.
"""
from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from cosmos_few_shot.data import REPO

EXTERNAL = REPO / "external"          # R3M and TIPS (external/fetch.sh)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DINOV2_REVISION = "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
RESNET50_REVISION = "34c2154c194f829b11125337b98c8f5f9965ff19"
DINOV3_REVISION = "30c1109559f65dea34316b0d4842d35c5771fe11"
TIPS_FILE = "tips_v2_oss_l14_vision.npz"
TIPS_URL = f"https://storage.googleapis.com/tips_data/v2_0/checkpoints/pytorch/{TIPS_FILE}"


def center_crop(frame: np.ndarray) -> np.ndarray:
    """uint8 [224, 224, 3]: the frame resized to 256 x 256 (bicubic), and its center."""
    from PIL import Image

    return np.asarray(Image.fromarray(frame).resize((256, 256), Image.BICUBIC))[16:240, 16:240]


class Encoder:
    """A frozen image encoder by its method id."""

    def __init__(self, name: str, device: str = "cuda") -> None:
        load, self.scaling = ENCODERS[name]
        self.device = torch.device(device)
        self.model, self.tokens = load()
        self.model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, frame: np.ndarray) -> torch.Tensor:
        """Features [dim] (float32) of a frame, uint8 [H, W, 3]."""
        pixels = torch.from_numpy(center_crop(frame).copy()).to(self.device).permute(2, 0, 1)[None].float()
        tokens = self.tokens(self.model, self.scaling(pixels))                  # [tokens, dim]
        return tokens.float().mean(dim=0)


# ---------------------------------------------------------------- value scaling of pixels 0-255

def unscaled(pixels: torch.Tensor) -> torch.Tensor:
    return pixels


def to_unit(pixels: torch.Tensor) -> torch.Tensor:
    return pixels / 255.0


def imagenet(pixels: torch.Tensor) -> torch.Tensor:
    mean, std = (torch.tensor(x, device=pixels.device).view(1, 3, 1, 1) for x in (IMAGENET_MEAN, IMAGENET_STD))
    return (pixels / 255.0 - mean) / std


# ---------------------------------------------------------------- models: () -> (model, its tokens of some pixels)

Loaded = tuple[torch.nn.Module, Callable[[torch.nn.Module, torch.Tensor], torch.Tensor]]


def _r3m() -> Loaded:
    _need(EXTERNAL / "r3m" / "r3m" / "__init__.py")
    sys.path.insert(0, str(EXTERNAL / "r3m"))
    from r3m import load_r3m          # downloads the weights to ~/.r3m on first use

    return load_r3m("resnet50").module, lambda model, pixels: model(pixels)     # one embedding; normalizes inside


def _tipsv2() -> Loaded:
    _need(EXTERNAL / "tips" / "pytorch" / "image_encoder.py")
    sys.path.insert(0, str(EXTERNAL))
    from tips.pytorch import image_encoder

    folder = Path(os.environ.get("TIPS_CHECKPOINT_DIR", "~/.cache/tips")).expanduser()
    if not (folder / TIPS_FILE).is_file():
        raise SystemExit(f"{folder / TIPS_FILE} is missing (download {TIPS_URL}, or set TIPS_CHECKPOINT_DIR)")
    # The settings of TIPS's own inference script.  The model is native to 448 pixels; at 224 it interpolates its
    # position embedding.
    model = image_encoder.vit_large(img_size=448, patch_size=14, ffn_layer="mlp", block_chunks=0, init_values=1.0,
                                    interpolate_antialias=True, interpolate_offset=0.0)
    with np.load(folder / TIPS_FILE) as weights:
        model.load_state_dict({key: torch.from_numpy(weights[key]) for key in weights.files})
    return model, lambda model, pixels: model.forward_features(pixels)["x_norm_patchtokens"][0]


def _resnet50() -> Loaded:
    from transformers import AutoModel

    model = AutoModel.from_pretrained("microsoft/resnet-50", revision=RESNET50_REVISION)
    return model, lambda model, pixels: model(pixel_values=pixels).last_hidden_state[0].flatten(1).T     # 7 x 7 map


def _dinov2() -> Loaded:
    from transformers import AutoModel

    model = AutoModel.from_pretrained("facebook/dinov2-large", revision=DINOV2_REVISION)
    return model, lambda model, pixels: model(pixel_values=pixels).last_hidden_state[0, 1:]              # without CLS


def _dinov3() -> Loaded:
    import timm

    # timm's copy of Meta's weights (Meta's own Hugging Face repository is gated).  The DINOv3 License applies to both.
    name = "vit_large_patch16_dinov3.lvd1689m"
    model = timm.create_model(name, pretrained=True, num_classes=0,
                              pretrained_cfg_overlay={"hf_hub_id": f"timm/{name}@{DINOV3_REVISION}"})
    prefix = model.num_prefix_tokens                                            # CLS and 4 register tokens
    return model, lambda model, pixels: model.forward_features(pixels)[0, prefix:]


def _need(path: Path) -> None:
    if not path.is_file():
        raise SystemExit(f"{path} is missing: run external/fetch.sh")


ENCODERS = {                          # method id -> (loader, value scaling)
    "r3m": (_r3m, unscaled), "tipsv2": (_tipsv2, to_unit), "resnet50": (_resnet50, imagenet),
    "dinov2": (_dinov2, imagenet), "dinov3": (_dinov3, imagenet),
}
