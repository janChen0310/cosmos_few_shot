"""Load Cosmos3-Nano frozen, through NVIDIA's cosmos-framework (README.md, step 1)."""
from __future__ import annotations

from functools import cache
from typing import Any

from cosmos_few_shot.data import REPO

# of nvidia/Cosmos3-Nano (weights, tokenizer and image processor); the framework would take "main"
REVISION = "7a312c868bcce8e40b3eb40861300a9d0ba3fde1"


@cache
def load_cosmos() -> Any:
    """The framework's model object, in evaluation mode and without gradients (34 GB of GPU memory, two minutes).

    The first call downloads the weights.  The framework runs the `hf` command through `uvx` for that, so uv must be on
    the PATH even when the weights are already there.
    """
    from cosmos_framework.inference.args import OmniSetupOverrides

    name, checkpoints = "Cosmos3-Nano", OmniSetupOverrides.CHECKPOINTS
    hub = checkpoints[name].hf.model_copy(update={"revision": REVISION})
    checkpoints[name] = checkpoints[name].model_copy(update={"hf": hub, "vlm_processor_from_checkpoint": True})
    setup = OmniSetupOverrides(checkpoint_path=name, output_dir=REPO / "outputs" / "cosmos_framework",
                               parallelism_preset="latency", use_torch_compile=False, guardrails=False,
                               max_num_seqs=1).build_setup()
    model = setup.get_inference_cls().create(setup).model
    model.eval()
    model.requires_grad_(False)
    model.net.eval()
    return model
