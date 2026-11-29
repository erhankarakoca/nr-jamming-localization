"""Paper v17: one style for every figure, and the layouts of the seven-page version."""

from jamloc.experiments import resolution
from jamloc.experiments.figures import ATTACK_MAP_ROWS
from jamloc.plotting import CLEAN, JAMMED, RC, RECEIVER_STYLE


def test_lettering_is_at_least_8_pt():
    keys = (
        "font.size",
        "axes.labelsize",
        "axes.titlesize",
        "legend.fontsize",
        "xtick.labelsize",
        "ytick.labelsize",
    )
    assert min(RC[k] for k in keys) >= 8


def test_colours_and_markers_keep_their_meaning():
    # blue for clean and vermilion for jammed, in every figure
    assert (CLEAN, JAMMED) == ("#0072B2", "#D55E00")
    # every receiver has its own colour and marker, and none takes the hollow downward triangle
    # that marks points without a block error
    colours = [style[1] for style in RECEIVER_STYLE.values()]
    markers = [style[2] for style in RECEIVER_STYLE.values()]
    assert len(set(colours)) == len(colours)
    assert len(set(markers)) == len(markers)
    assert "v" not in markers


def test_layouts_of_the_seven_page_version():
    # Fig. 2 keeps the pilot-only block and the hopping jammer on pilots and data
    assert [attack for _, _, attack in ATTACK_MAP_ROWS] == ["pilot", "partial"]
    # Fig. 5 is one row of four panels with at most six receivers, all in the shared styles
    panels = [panel for row in resolution.V17_LAYOUT for _, group in row for panel in group]
    assert [title[:3] for *_, title in panels] == ["(a)", "(b)", "(c)", "(d)"]
    assert len(resolution.SWEEP_RECEIVERS_V17) <= 6
    assert all(
        resolution.SWEEP_RECEIVERS_V17[rx] == RECEIVER_STYLE[rx]
        for rx in resolution.SWEEP_RECEIVERS_V17
    )
