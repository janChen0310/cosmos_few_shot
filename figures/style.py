"""What the figure scripts share: the paper's font, its colors, and how a figure is saved."""
from __future__ import annotations

from pathlib import Path

FONT_DIR = Path(__file__).resolve().parent / "fonts" / "source-sans-3"
FONT_FAMILY = "Source Sans 3"
COLORS = {"metaworld": "#A35D55", "kitchen": "#7B909E", "adroit": "#98A28F"}


def use_font() -> None:
    """Register the bundled Source Sans 3 (Adobe 3.052, SIL OFL 1.1) with matplotlib and make it the default family.

    Raises if any weight the figures need is missing, so a fallback font cannot slip in silently.
    """
    import matplotlib
    from matplotlib import font_manager

    manager = font_manager.fontManager
    manager.ttflist = [f for f in manager.ttflist if f.name != FONT_FAMILY]    # ignore a copy installed on the system
    for weight_file in ("Regular", "Medium", "Bold", "It"):
        path = FONT_DIR / f"SourceSans3-{weight_file}.otf"
        if not path.is_file():
            raise SystemExit(f"missing font file {path}")
        manager.addfont(str(path))
    for weight in (400, 500, 700):
        found = Path(font_manager.findfont(font_manager.FontProperties(family=FONT_FAMILY, weight=weight),
                                           fallback_to_default=False))
        if found.resolve().parent != FONT_DIR.resolve():
            raise SystemExit(f"matplotlib resolved weight {weight} to {found}, not the bundled font")
    matplotlib.rcParams.update({"font.family": FONT_FAMILY, "pdf.fonttype": 42})


def save_figure(fig, path: Path, ppi: int, crop: tuple[float, ...] | None = None) -> None:
    """Write <path>.pdf and <path>.png, cropped to (left, bottom, right, top) in points if given."""
    from matplotlib.transforms import Bbox

    box = Bbox.from_extents(*(x / 72 for x in crop)) if crop else None     # points -> inches
    pdf, png = path.with_suffix(".pdf"), path.with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf, bbox_inches=box, metadata={"CreationDate": None})     # no date: equal input, equal file
    fig.savefig(png, bbox_inches=box, dpi=ppi)
    print(f"wrote {pdf} and {png}")
