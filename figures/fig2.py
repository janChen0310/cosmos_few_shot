"""Fig. 2: state encoding across readouts.

    python figures/fig2.py      draw results/probe_r2.csv and probe_layer_step.csv to figures/out/fig2.pdf and fig2.png

(a) Held-out R2 of a ridge probe from each representation to the object and goal state of a frame, averaged over the
    tasks of a benchmark with equal weight.
(b, c) The same probe on single layers of policy-mode Cosmos with robot-state rows, for the mean of the action tokens
    (b) and of the current-frame tokens (c): denoising steps 1-30 (rows) by layers 0-35 and the final output (columns),
    averaged over the ten tasks with equal weight.

The R2 values come from scripts/probe.py; nothing is fitted here.

Use matplotlib 3.10.8, the version behind the paper's figure: 3.11 moves the axis labels onto the panel titles.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repository root, for `python figures/fig2.py`

from cosmos_few_shot.data import REPO  # noqa: E402
from cosmos_few_shot.methods import BENCHMARKS, BY_NAME, FIG2A_ROWS, SHORT_LABEL, TASKS  # noqa: E402
from figures.style import COLORS, FONT_FAMILY, save_figure, use_font  # noqa: E402
from figures.tables import Probes, load_probes  # noqa: E402

RESULTS = REPO / "results"
OUT = REPO / "figures" / "out"

STEPS = range(1, 31)                                        # denoising steps: the rows of a heat map
LAYERS = (*(f"{i:02d}" for i in range(36)), "final")        # the 37 single depths: its columns

MARKERS = {"metaworld": "o", "kitchen": "s", "adroit": "^"}
WIDTH, HEIGHT = 7.4, 2.30                                   # inches, before cropping
CROP = (22.6991, 4.71088, 523.825, 156.62)                  # the paper's crop in points: left, bottom, right, top
PPI = 350                                                   # of the PNG
INK = "#343434"
HEAT_COLORS = ("#1B3A4B", "#1F6F8B", "#5BA8A0", "#E6B15A", "#C4513C")       # low to high R2
HEAT_RANGE = (0.80, 0.96)


# ---------------------------------------------------------------- numbers

def benchmark_means(r2: Probes) -> np.ndarray:
    """Panel (a): mean R2 [representation (FIG2A_ROWS), benchmark] over the tasks of the benchmark."""
    return np.array([[np.mean([r2[method, task] for task in tasks]) for tasks in BENCHMARKS.values()]
                     for method in FIG2A_ROWS])


def layer_step_grids(r2: Probes) -> dict[str, np.ndarray]:
    """Panels (b, c): mean R2 [step, layer] over the ten tasks, for the views "action" and "vision".

    The four-layer concatenation in the CSV ("concat4") is not a single depth and is left out.
    """
    return {view: np.array([[np.mean([r2[view, step, layer, task] for _, task in TASKS]) for layer in LAYERS]
                            for step in STEPS]) for view in ("action", "vision")}


# ---------------------------------------------------------------- drawing

def draw_means(fig, means: np.ndarray) -> None:
    """(a) One row per representation; the benchmarks are shifted vertically so that their marks do not overlap."""
    from matplotlib.lines import Line2D

    ax = fig.add_axes((0.124, 0.235, 0.247, 0.61))
    rows = np.arange(len(FIG2A_ROWS))
    for benchmark, values, shift in zip(BENCHMARKS, means.T, (-0.18, 0, 0.18)):
        ax.scatter(values, rows + shift, s=28, c=COLORS[benchmark], marker=MARKERS[benchmark], edgecolors="white",
                   linewidths=0.3, zorder=3)
    ax.set_yticks(rows, [BY_NAME[method].figure_label for method in FIG2A_ROWS])
    ax.set_ylim(7.6, -0.6)
    ax.set_xlim(0.75, 1.005)
    ax.set_xticks([0.75, 0.85, 0.95, 1.0], ["0.75", "0.85", "0.95", "1.00"])
    ax.set_xlabel("Held-out $R^2$", labelpad=3)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.grid(axis="x", color="#E6E4E0", linewidth=0.5, zorder=0)
    ax.axhline(2.5, color="#D7D4CF", ls=(0, (3, 3)), linewidth=0.5)       # Cosmos above, the visual baselines below
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [Line2D([], [], marker=MARKERS[b], color=COLORS[b], linestyle="none", markersize=4.5,
                      label=SHORT_LABEL[b]) for b in BENCHMARKS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.236, 0.955), ncol=3, frameon=False, fontsize=6.5,
               handletextpad=0.35, columnspacing=0.9, borderaxespad=0)


def draw_grid(fig, grid: np.ndarray, left: float):
    """(b, c) One heat map, one cell per step and layer.  Returns the mesh."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    ax = fig.add_axes((left, 0.235, 0.204, 0.61))
    mesh = ax.pcolormesh(np.arange(38) - 0.5, np.arange(31) - 0.5, grid, norm=Normalize(*HEAT_RANGE),
                         cmap=LinearSegmentedColormap.from_list("readout", HEAT_COLORS), linewidth=0,
                         edgecolors="none", antialiased=False)
    ax.set_ylim(29.5, -0.5)
    ax.set_xlim(-0.5, 36.5)
    ax.set_xticks([8, 17, 26, 36], ["8", "17", "26", "Final"])
    ax.set_yticks([0, 9, 19, 29], ["1", "10", "20", "30"])
    ax.set_xlabel("Layer", labelpad=3)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
    return mesh


def draw_color_bar(fig, mesh) -> None:
    """The color scale of both heat maps, to the right of (c)."""
    bar = fig.colorbar(mesh, cax=fig.add_axes((0.929, 0.235, 0.012, 0.61)), ticks=[0.80, 0.88, 0.96])
    bar.solids.set_rasterized(False)                     # keep the PDF free of bitmaps
    bar.ax.set_yticklabels(["0.80", "0.88", "0.96"])
    bar.ax.tick_params(labelsize=6.5, pad=2, length=2)
    bar.set_label("$R^2$", fontsize=7, labelpad=2)
    bar.outline.set_linewidth(0.5)


def make_figure(means: np.ndarray, grids: dict[str, np.ndarray]):
    """The matplotlib figure: three panels, with their titles below."""
    import matplotlib
    from matplotlib.figure import Figure

    matplotlib.rcdefaults()                              # do not depend on the user's matplotlibrc
    use_font()
    matplotlib.rcParams.update({
        "mathtext.fontset": "custom", "mathtext.rm": FONT_FAMILY, "mathtext.it": f"{FONT_FAMILY}:italic",
        "mathtext.cal": FONT_FAMILY,                     # unused, but its default font is often missing (a warning)
        "font.size": 7.5, "axes.labelsize": 7.3, "axes.linewidth": 0.6,
        "xtick.labelsize": 7, "xtick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.labelsize": 7, "ytick.major.width": 0.6, "ytick.major.size": 2.5,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    fig = Figure(figsize=(WIDTH, HEIGHT))
    draw_means(fig, means)
    action = draw_grid(fig, grids["action"], left=0.460)
    action.axes.set_ylabel("Denoising evaluation", labelpad=4)
    vision = draw_grid(fig, grids["vision"], left=0.708)
    draw_color_bar(fig, vision)
    for x, title in ((0.236, "(a) Task-state probe"), (0.562, "(b) Action readout"), (0.810, "(c) Vision readout")):
        fig.text(x, 0.035, title, ha="center", va="bottom", fontsize=8, fontweight="bold")
    return fig


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    r2 = load_probes(RESULTS)
    save_figure(make_figure(benchmark_means(r2), layer_step_grids(r2)), OUT / "fig2", PPI, CROP)


if __name__ == "__main__":
    main()
