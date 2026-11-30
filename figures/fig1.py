"""Fig. 1: representation extraction ablations.

    python figures/fig1.py        draw results/closed_loop.csv to figures/out/fig1.pdf and fig1.png

(a) Reasoner readout: image tokens read at layer 8, 17, 26, at the final layer, or at all four (concatenated).
(b) Denoising stage: action tokens read at the first and at the last of the 30 steps of the official sampler, which
    gets no robot-state rows.
(c) State conditioning: the gain in success from the two robot-state rows in Cosmos's input, for the action and the
    vision readout.  The MLP receives the robot state in either case.

The 27 plotted pairs of mean and standard deviation are computed from the CSV.  Per data seed, success is averaged over
the tasks of a benchmark, the three budgets and the two evaluation seeds; the figure shows the mean and the sample
standard deviation of the three data seeds, rounded to 0.1 point as in the paper.  Panel (c) takes the difference
within each data seed first, in the one batch that evaluated all four methods together (state_ablation).  Panel (a)
takes L8 and L26 from one evaluation batch (vlm_layers) and the other readouts from another (round1), so small
differences between these two groups are inconclusive (BATCHES in cosmos_few_shot/methods.py).

Use matplotlib 3.10.8, the version behind the paper's figure: 3.11 moves the axis labels towards the panel titles.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repository root, for `python figures/fig1.py`

from cosmos_few_shot.data import REPO  # noqa: E402
from cosmos_few_shot.methods import BENCHMARKS, BY_NAME, FIG1A_READOUTS, SHORT_LABEL  # noqa: E402
from figures.style import COLORS, save_figure, use_font  # noqa: E402
from figures.tables import Rates, Seeds, load, minus, per_seed  # noqa: E402

RESULTS = REPO / "results"
OUT = REPO / "figures" / "out"

READOUT_LABELS = ("L8", "L17", "L26", "Final", "Concat")                # (a): of FIG1A_READOUTS
STAGES = ("cosmos_official_step1", "cosmos_official_step30")            # (b): early, late
STATE_READOUTS = ("cosmos_policy_action", "cosmos_policy_vision")       # (c): action, vision

WIDTH, HEIGHT = 7.4, 2.45                                   # inches, before cropping
CROP = (5.98056, 8.94434, 527.069, 169.379)                 # the paper's crop in points: left, bottom, right, top
PPI = 350                                                   # of the PNG
GRAY, GRID, AXIS, TICK, INK = "#6E6E6E", "#EBEBE8", "#696969", "#303030", "#202020"
ROWS = (2.0, 1.0, 0.0)                                      # vertical position of the benchmarks in (b) and (c)

Pair = tuple[float, float]                                  # mean, sample standard deviation
Panel = dict[str, list[Pair]]                               # benchmark -> one pair per condition


# ---------------------------------------------------------------- numbers

def mean_sd(seeds: Seeds) -> Pair:
    """Mean and sample standard deviation of the data seeds, rounded to 0.1 point."""
    return round(float(mean(seeds)), 1), round(stdev(seeds), 1)


def reasoner_readouts(rates: Rates) -> Panel:
    """Panel (a): the five readouts of FIG1A_READOUTS."""
    return {b: [mean_sd(per_seed(rates, m, b)) for m in FIG1A_READOUTS] for b in BENCHMARKS}


def denoising_stages(rates: Rates) -> Panel:
    """Panel (b): sampler step 1, sampler step 30."""
    return {b: [mean_sd(per_seed(rates, m, b)) for m in STAGES] for b in BENCHMARKS}


def state_gains(rates: Rates) -> Panel:
    """Panel (c): success with minus without the state rows, for the action and the vision readout."""
    def gain(benchmark: str, method: str) -> Pair:
        with_rows = per_seed(rates, method, benchmark, batch="state_ablation")
        without = per_seed(rates, f"{method}_nostate", benchmark, batch="state_ablation")
        return mean_sd(minus(with_rows, without))

    return {b: [gain(b, m) for m in STATE_READOUTS] for b in BENCHMARKS}


# ---------------------------------------------------------------- drawing

def style_axes(ax, grid_axis: str) -> None:
    """Axis lines at the left and the bottom only, and a light grid along one axis."""
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.45)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set(color=AXIS, linewidth=0.65)
    ax.tick_params(axis="both", length=2.3, width=0.6, pad=2.5, colors=TICK, labelsize=8.6)


def label_rows(ax) -> None:
    """One row per benchmark, in panels (b) and (c)."""
    ax.set_yticks(ROWS, [SHORT_LABEL[b] for b in BENCHMARKS])
    ax.set_ylim(-0.45, 2.65)


def marker_legend(ax, entries: list[tuple[str, str, str]], columnspacing: float) -> None:
    """A gray legend at the top of a panel; every entry is (label, marker, fill color)."""
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], marker=marker, color=GRAY, linestyle="none", markerfacecolor=fill, markersize=4,
                      label=label) for label, marker, fill in entries]
    ax.legend(handles=handles, ncol=2, loc="upper left", bbox_to_anchor=(-0.015, 1.03), borderaxespad=0,
              handletextpad=0.25, columnspacing=columnspacing, fontsize=8.0)


def draw_readouts(ax, panel: Panel) -> None:
    """(a) A line joins the four single readouts; the concatenation is not a further depth and stands apart."""
    style_axes(ax, "y")
    for benchmark, pairs in panel.items():
        means, sds = np.array(pairs).T
        bars = dict(color=COLORS[benchmark], markeredgewidth=0.65, capsize=1.7, elinewidth=0.7, capthick=0.7, zorder=3)
        ax.errorbar(np.arange(4), means[:4], yerr=sds[:4], linewidth=1.2, marker="o", markersize=3.6, **bars)
        ax.errorbar(4, means[4], yerr=sds[4], fmt="D", markersize=3.4, **bars)
    ax.axvline(3.5, color="#DADAD7", linewidth=0.6, linestyle=(0, (2, 3)))
    ax.set_xticks(np.arange(5), READOUT_LABELS)
    ax.set_xlim(-0.3, 4.35)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Success rate (%)", labelpad=3)


def draw_stages(ax, panel: Panel) -> None:
    """(b) A bar joins the two steps of a benchmark; only these two were evaluated."""
    style_axes(ax, "x")
    for y, (benchmark, (early, late)) in zip(ROWS, panel.items()):
        color = COLORS[benchmark]
        ax.plot([late[0], early[0]], [y, y], color=color, linewidth=1.2, alpha=0.6, zorder=2)
        for (value, sd), fill in ((late, "white"), (early, color)):
            ax.errorbar(value, y, xerr=sd, fmt="o", color=color, markerfacecolor=fill, markeredgecolor=color,
                        markersize=4.3, markeredgewidth=0.95, capsize=2, capthick=0.7, elinewidth=0.75, zorder=4)
    early_label, late_label = (BY_NAME[m].figure_label for m in STAGES)
    marker_legend(ax, [(early_label, "o", GRAY), (late_label, "o", "white")], columnspacing=0.75)
    label_rows(ax)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Success rate (%)", labelpad=3)


def draw_gains(ax, panel: Panel) -> None:
    """(c) Gains in percentage points."""
    style_axes(ax, "x")
    ax.axvline(0, ymin=0, ymax=0.86, color="#A1A19B", linewidth=0.9, linestyle=(0, (3, 2)), zorder=2)
    for y, (benchmark, (action, vision)) in zip(ROWS, panel.items()):
        color = COLORS[benchmark]
        for (value, sd), marker, fill, shift in ((action, "o", color, 0.13), (vision, "^", "white", -0.13)):
            ax.errorbar(value, y + shift, xerr=sd, fmt=marker, color=color, markerfacecolor=fill,
                        markeredgecolor=color, markersize=4.2, markeredgewidth=0.9, capsize=1.8, capthick=0.7,
                        elinewidth=0.75, zorder=4)
    marker_legend(ax, [("Action", "o", GRAY), ("Vision", "^", "white")], columnspacing=0.9)
    label_rows(ax)
    ax.set_xlim(-8, 18)
    ax.set_xticks([-5, 0, 5, 10, 15])
    ax.set_xlabel("State-conditioning gain (pp)", labelpad=3)


def make_figure(readouts: Panel, stages: Panel, gains: Panel):
    """The matplotlib figure: three panels, the benchmark legend above them and their titles below."""
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    matplotlib.rcdefaults()                              # do not depend on the user's matplotlibrc
    use_font()
    matplotlib.rcParams.update({"font.size": 9.4, "text.color": INK, "axes.labelcolor": INK, "axes.labelsize": 9.2,
                                "axes.labelweight": "medium", "legend.frameon": False})
    fig = Figure(figsize=(WIDTH, HEIGHT))
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.12, 1.0, 1.0]})
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.285, top=0.815, wspace=0.43)
    draw_readouts(axes[0], readouts)
    draw_stages(axes[1], stages)
    draw_gains(axes[2], gains)

    handles = [Line2D([], [], color=COLORS[b], marker="o", markersize=3.8, linewidth=1.2, label=SHORT_LABEL[b])
               for b in BENCHMARKS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=9.2, handlelength=1.5,
               handletextpad=0.45, columnspacing=1.65)
    for ax, title in zip(axes, ("(a) Reasoner readout", "(b) Denoising stage", "(c) State conditioning")):
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, 0.088, title, ha="center", va="center", fontsize=10.0, fontweight="bold")
    return fig


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    rates = load(RESULTS / "closed_loop.csv")
    figure = make_figure(reasoner_readouts(rates), denoising_stages(rates), state_gains(rates))
    save_figure(figure, OUT / "fig1", PPI, CROP)


if __name__ == "__main__":
    main()
