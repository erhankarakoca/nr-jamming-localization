"""Shared figure style: IEEE column width, colour-blind-safe colours with one meaning, markers
per attack and per receiver, and lettering of at least 8 pt at print size.

Figures are built with ``matplotlib.figure.Figure`` directly (no pyplot), so they render the
same way on every OS and on headless machines such as Colab.
"""

from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

COLUMN_WIDTH = 3.5  # IEEE two-column layout, single column [inch]

# Basic hues, as in the MATLAB figures of most wireless-communications journals. Every curve
# also gets its own marker shape and line style, so a figure still reads in grayscale.
RED, BLUE, BLACK, GREEN = "#CC0000", "#0033CC", "#000000", "#008000"
MAGENTA, CYAN, BROWN, GRAY = "#CC00CC", "#0099CC", "#8B4513", "#666666"

# Colours with one meaning in every figure of the paper (from v17), from the Okabe-Ito set, which
# stays apart for colour-blind readers. Clean cells are blue with open markers, jammed cells
# vermilion with filled ones, DMRS cells a pale blue-grey, and a jammed span a light tint.
CLEAN = "#0072B2"
JAMMED = "#D55E00"
DMRS_BG = "#B9C8DA"
JAM_TINT = "#F8E8DF"
CHARCOAL = "#333333"
GRID_COLOR = "#DADADA"
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#333333"]

# The MATLAB look of paper v20 (plan-v20.md): MATLAB's default line colours, a light grey for
# shaded spans and the thick true channel, and the colours of the resource-grid figures
M_BLUE, M_ORANGE, M_GREEN, M_PURPLE, M_GREY = "#0072BD", "#D95319", "#77AC30", "#7E2F8E", "#7F7F7F"
SHADE, TRUE_CHANNEL = "#EDEDED", "#A0A0A0"
CELL_LINE, DMRS_CELL, MARKED = "#C8C8C8", "#E3E3E3", "#C00000"
# Jamming power on the grid: MATLAB's hot map reversed, so that no jamming is white, and cut
# before its black end. Values below HEAT_FLOOR are drawn as background, and the scale stops at
# HEAT_MAX, both in units of the jammer's power per resource element.
HEAT_CMAP = LinearSegmentedColormap.from_list(
    "hot_v20", [mpl.colormaps["hot"](1 - 0.92 * k / 63) for k in range(64)]
)
HEAT_FLOOR, HEAT_MAX = 0.03, 1.5

# One style per receiver wherever it appears: (label, colour, marker, line style, filled marker).
# Marker and dash keep the curves apart in grayscale. The hollow downward triangle is reserved
# for points without a block error (``plot_bler``).
RECEIVER_STYLE = {
    "standard": ("Baseline receiver", "#000000", "x", ":", True),
    "nomap_prb": ("No map, PRB average", M_GREY, "s", "--", False),
    "nomap_shrink": ("No map, shrinkage", M_GREEN, "D", "-", True),
    "evm_shrink": ("EVM map, shrinkage", M_PURPLE, "P", "-.", True),
    "p_r_e_shrink": ("U-Net map, shrinkage", M_BLUE, "o", "-", True),
    "true_shrink": ("True map, shrinkage", CHARCOAL, "^", (0, (2.5, 1.5)), False),
}
# The references that also know the jamming power (+P) and the channel (+H): hollow triangles
# and dashes like the oracle map they extend
KNOWN_STYLE = {
    "true_power": ("Oracle map, true power (+P)", M_ORANGE, "<", (0, (5, 1.5)), False),
    "genie": ("Oracle map, true channel (+H)", "#A2142F", ">", (0, (1, 1)), False),
}

# MATLAB's parula colormap (nine samples), for feature maps
PARULA = LinearSegmentedColormap.from_list(
    "parula",
    [
        (0.2422, 0.1504, 0.6603),
        (0.2803, 0.2782, 0.9221),
        (0.2440, 0.4358, 0.9988),
        (0.1540, 0.5902, 0.9218),
        (0.0297, 0.7082, 0.8163),
        (0.1938, 0.7758, 0.6251),
        (0.5044, 0.7993, 0.3480),
        (0.8634, 0.7406, 0.1596),
        (0.9763, 0.9831, 0.0538),
    ],
)

ATTACK_STYLE = {
    "none": {"color": BLACK, "marker": "x", "linestyle": ":"},
    "pilot": {"color": BLUE, "marker": "o", "linestyle": "-", "markerfacecolor": "none"},
    "data": {"color": RED, "marker": "s", "linestyle": "--", "markerfacecolor": "none"},
    "partial": {"color": GREEN, "marker": "^", "linestyle": "-.", "markerfacecolor": "none"},
}

RC = {
    # Times-like text and math, as in the IEEEtran body text. STIX ships with matplotlib, so the
    # figures look the same on every machine.
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    # titles and axis labels shared by several panels stay at the size of the panel titles
    "figure.titlesize": 9,
    "figure.labelsize": 9,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "lines.markersize": 3.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "axes.grid": True,
    "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
    "grid.color": GRID_COLOR,
    "grid.linewidth": 0.4,
    "grid.linestyle": "-",
    "legend.frameon": True,
    "legend.framealpha": 0.85,
    "legend.fancybox": False,
    "legend.edgecolor": "none",
    "patch.linewidth": 0.5,
    "legend.borderpad": 0.3,
    "legend.handlelength": 1.6,
    "legend.columnspacing": 1.0,
    "pdf.fonttype": 42,  # embed TrueType fonts (editable text in the PDF)
    "savefig.dpi": 300,
}


def paper_style():
    """Context manager: everything drawn inside it uses the paper style."""
    return mpl.rc_context(RC)


def new_figure(width: float = COLUMN_WIDTH, height: float = 2.4, **subplot_kw):
    """Figure and axes; call inside ``paper_style()`` so labels get the paper fonts."""
    fig = Figure(figsize=(width, height), layout="constrained")
    return fig, fig.subplots(**subplot_kw)


def matlab_axes(ax) -> None:
    """Axes as MATLAB draws them: ticks inside on all four sides and a 0.6 pt box. The grid and
    the tick labels stay as they are."""
    ax.tick_params(which="major", direction="in", length=2.5, width=0.5, top=True, right=True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)


def boxed_legend(target, handles, labels=None, **kwargs):
    """Legend of a figure or axes in a square box with a 0.6 pt black edge on opaque white.
    ``kwargs`` go to ``legend`` and may set the placement."""
    style = {"frameon": True, "fancybox": False, "edgecolor": "black", "framealpha": 1}
    if labels is None:
        legend = target.legend(handles=handles, **(style | kwargs))
    else:
        legend = target.legend(handles, labels, **(style | kwargs))
    legend.get_frame().set_linewidth(0.6)
    return legend


def save(fig: Figure, path_without_suffix: Path) -> None:
    """Save as PDF (for the paper) and PNG (for slides and quick viewing)."""
    with paper_style():
        for suffix in (".pdf", ".png"):
            fig.savefig(path_without_suffix.with_suffix(suffix))


def plot_bler(ax, x, errors, blocks, style: dict, label: str | None = None) -> None:
    """BLER curve with its 95% confidence band; points without any block error are shown as a
    hollow downward triangle at their 95% upper bound instead of disappearing from the log axis.
    """
    import numpy as np

    from jamloc.metrics import wilson_interval

    x, errors, blocks = (np.asarray(v, float) for v in (x, errors, blocks))
    lo, hi = wilson_interval(errors, blocks)
    seen = errors > 0
    color = style.get("color", "black")
    ax.plot(x[seen], errors[seen] / blocks[seen], label=label, **style)
    ax.fill_between(x[seen], np.maximum(lo[seen], 1e-6), hi[seen], color=color, alpha=0.15, lw=0)
    ax.plot(x[~seen], hi[~seen], ls="none", marker="v", mfc="none", mec=color, ms=4)


ZERO_ERROR_LABEL = "No block error (95% upper bound)"


def zero_error_handle(label: str = ZERO_ERROR_LABEL):
    """Legend entry explaining the hollow triangles drawn by ``plot_bler``."""
    from matplotlib.lines import Line2D

    return Line2D(
        [],
        [],
        ls="none",
        marker="v",
        mfc="none",
        mec="black",
        ms=4,
        label=label,
    )
