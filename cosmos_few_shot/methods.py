"""Names, labels and protocol constants: the one place everything else reads them from.

Method ids follow the paper. A method is one frozen representation plus the MLP trained on it.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Protocol:
    """The experiment protocol: Secs. 2 and 3 of the paper, and the seeds and the window stride of its runs."""

    budgets: tuple[int, ...] = (5, 10, 25)          # demonstrations per task
    data_seeds: tuple[int, ...] = (0, 1, 2)          # which demonstrations are drawn
    eval_seeds: tuple[int, ...] = (0, 1000)          # two sets of evaluation episodes
    episodes_per_eval_seed: int = 25
    chunk: int = 16                                  # actions predicted per query
    execute: int = 8                                 # actions executed before re-planning
    window_stride: int = 4                           # environment steps between training windows
    state_history: int = 2                           # the policy sees the states at t-1 and t
    hidden: tuple[int, ...] = (256, 256)             # MLP: BatchNorm, then 256-unit tanh layers
    learning_rate: float = 1e-3                      # Adam
    batch_size: int = 32
    updates: int = 20_000


PROTOCOL = Protocol()


LAYERS = ("layer_08", "layer_17", "layer_26", "final")     # the depths of Cosmos that the paper reads


@dataclass(frozen=True)
class Method:
    name: str               # id used in results/ and on the command line
    table_label: str        # row label in Table 1 (the id, for methods that are not in it)
    mode: str               # baseline | reasoner (VLM) | policy (one forward pass) | sampler (official sampler)
    figure_label: str = ""  # label in Figs. 1b, 2a and 3 (empty if in none of them)
    layers: tuple[str, ...] = ()     # Cosmos only: the depths that are concatenated


METHODS: tuple[Method, ...] = (
    Method("r3m", "R3M", "baseline", "R3M"),
    Method("tipsv2", "TIPSv2", "baseline", "TIPSv2"),
    Method("resnet50", "ResNet-50", "baseline", "ResNet-50"),
    Method("dinov2", "DINOv2", "baseline", "DINOv2"),
    Method("dinov3", "DINOv3", "baseline", "DINOv3"),
    Method("proprio", "Proprio. only", "baseline"),
    Method("cosmos_vlm", "cosmos_vlm", "reasoner", "Cosmos-VLM", layers=("final",)),
    Method("cosmos_vlm_l08", "cosmos_vlm_l08", "reasoner", layers=("layer_08",)),
    Method("cosmos_vlm_l17", "cosmos_vlm_l17", "reasoner", layers=("layer_17",)),
    Method("cosmos_vlm_l26", "cosmos_vlm_l26", "reasoner", layers=("layer_26",)),
    Method("cosmos_vlm_concat", "cosmos_vlm_concat", "reasoner", layers=LAYERS),
    Method("cosmos_policy_vision", "cosmos_policy_vision", "policy", "Cosmos-V", layers=LAYERS),
    Method("cosmos_policy_action", "cosmos_policy_action", "policy", "Cosmos-A", layers=LAYERS),
    Method("cosmos_policy_vision_nostate", "cosmos_policy_vision_nostate", "policy", layers=LAYERS),
    Method("cosmos_policy_action_nostate", "cosmos_policy_action_nostate", "policy", layers=LAYERS),
    Method("cosmos_official_step1", "cosmos_official_step1", "sampler", "Early (1)", layers=LAYERS),
    Method("cosmos_official_step30", "cosmos_official_step30", "sampler", "Late (30)", layers=LAYERS),
)
BY_NAME = {m.name: m for m in METHODS}

# What one extraction run computes: source -> the feature files it writes (cosmos_few_shot/representations.py).
SOURCES: dict[str, tuple[str, ...]] = {
    "r3m": ("r3m",), "tipsv2": ("tipsv2",), "resnet50": ("resnet50",), "dinov2": ("dinov2",), "dinov3": ("dinov3",),
    "cosmos_vlm": ("cosmos_vlm",),                                              # all five reasoner methods read it
    "cosmos_policy": ("cosmos_policy_action", "cosmos_policy_vision"),          # two readouts of one forward pass
    "cosmos_policy_nostate": ("cosmos_policy_action_nostate", "cosmos_policy_vision_nostate"),
    "cosmos_official": ("cosmos_official_step1", "cosmos_official_step30"),     # two steps of one sampler run
}


def feature_file(method: str) -> str | None:
    """Name of the feature file a method reads; None for proprio, which reads the robot states alone."""
    if method == "proprio":
        return None
    return "cosmos_vlm" if BY_NAME[method].mode == "reasoner" else method


def source_of(method: str) -> str | None:
    """The source that computes a method's features; None for proprio."""
    return next((source for source, files in SOURCES.items() if feature_file(method) in files), None)


# The five visual baselines of Table 3 (Proprio. only is not one of them).
VISUAL_BASELINES = ("r3m", "tipsv2", "resnet50", "dinov2", "dinov3")

# Table 1 rows, top to bottom; the two blocks are separated by a rule in the paper.
TABLE1_BLOCKS = (
    ("r3m", "tipsv2", "resnet50", "dinov2", "dinov3", "proprio"),
    ("cosmos_vlm_l08", "cosmos_vlm_concat", "cosmos_policy_vision", "cosmos_policy_action"),
)

# Fig. 1a: reasoner readouts, left to right (the paper's L8, L17, L26, Final, Concat).
FIG1A_READOUTS = ("cosmos_vlm_l08", "cosmos_vlm_l17", "cosmos_vlm_l26", "cosmos_vlm", "cosmos_vlm_concat")

# Table 2 merges the variants that differ only in the layers read or in the two state rows.
LATENCY_FAMILIES = (
    ("R3M", ("r3m",)), ("TIPSv2", ("tipsv2",)), ("ResNet-50", ("resnet50",)), ("DINOv2", ("dinov2",)),
    ("DINOv3", ("dinov3",)), ("Proprio. only", ("proprio",)),
    ("cosmos_vlm", ("cosmos_vlm", "cosmos_vlm_l08", "cosmos_vlm_l17", "cosmos_vlm_l26", "cosmos_vlm_concat")),
    ("cosmos_policy_vision", ("cosmos_policy_vision", "cosmos_policy_vision_nostate")),
    ("cosmos_policy_action", ("cosmos_policy_action", "cosmos_policy_action_nostate")),
    ("Full denoising (30 steps)", ("cosmos_official_step30",)),
)

# Fig. 2a rows, top to bottom.
FIG2A_ROWS = ("cosmos_policy_action", "cosmos_policy_vision", "cosmos_vlm", "r3m", "resnet50", "dinov2", "dinov3",
              "tipsv2")

BENCHMARKS: dict[str, tuple[str, ...]] = {
    "metaworld": ("assembly", "bin-picking", "button-press", "drawer-open", "hammer"),
    "kitchen": ("microwave", "kettle", "bottom-burner"),
    "adroit": ("pen", "relocate"),
}
TASKS = tuple((benchmark, task) for benchmark, tasks in BENCHMARKS.items() for task in tasks)    # in the paper's order


def chosen_tasks(benchmark: str | None, task: str | None) -> list[tuple[str, str]]:
    """The (benchmark, task) pairs that the options --benchmark and --task choose (None: all)."""
    chosen = [(b, t) for b, t in TASKS if benchmark in (None, b) and task in (None, t)]
    if not chosen:
        raise SystemExit(f"{task} is not a task of {benchmark} ({', '.join(BENCHMARKS[benchmark])})")
    return chosen


BENCHMARK_LABEL = {"metaworld": "MetaWorld", "kitchen": "Franka Kitchen", "adroit": "Adroit"}
SHORT_LABEL = {**BENCHMARK_LABEL, "kitchen": "Kitchen"}     # figures and Table 3

# closed_loop.csv `batch` values: the paper's evaluations ran in four batches.
#   round1          the baselines, cosmos_vlm, _l17, _concat, cosmos_official_step1, _step30, cosmos_policy_action
#   round2          cosmos_policy_vision; cosmos_policy_action_nostate on MetaWorld
#   vlm_layers      cosmos_vlm_l08, cosmos_vlm_l26
#   state_ablation  cosmos_policy_action, _vision and their _nostate variants, evaluated together (Fig. 1c); apart from
#                   cosmos_policy_vision_nostate, these are policies of the other batches evaluated again
# Compare methods within one batch: on MetaWorld, a method in two batches scores 2.3 to 2.8 points higher in
# state_ablation.  The episodes are not reproducible, and the two evaluation seeds of a row are two sets of 25 episodes
# of one policy, so the unit of a test is (task, k, data seed).
BATCHES = ("round1", "round2", "vlm_layers", "state_ablation")


def table_batch(method: str, benchmark: str) -> str:
    """The batch that Tables 1 and 3 and Fig. 1a, 1b read for `method` on `benchmark` (Fig. 1c: state_ablation)."""
    if method in ("cosmos_vlm_l08", "cosmos_vlm_l26"):
        return "vlm_layers"
    if method == "cosmos_policy_vision":
        return "round2"
    if method == "cosmos_policy_vision_nostate":
        return "state_ablation"
    if method == "cosmos_policy_action_nostate":
        return "round2" if benchmark == "metaworld" else "state_ablation"
    return "round1"
