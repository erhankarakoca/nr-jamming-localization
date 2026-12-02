"""Paper v20: the MATLAB look, the new and redrawn figures and two measurements (plan-v20.md)."""

import numpy as np
import pytest
from matplotlib.colors import to_rgb, to_rgba
from matplotlib.figure import Figure
from matplotlib.text import Text

from jamloc.paths import REPO_ROOT
from jamloc.plotting import (
    HEAT_CMAP,
    HEAT_FLOOR,
    HEAT_MAX,
    M_BLUE,
    M_GREEN,
    M_GREY,
    M_PURPLE,
    MARKED,
    RECEIVER_STYLE,
    SHADE,
    boxed_legend,
    matlab_axes,
)


def _lettering(fig):
    """Font size of every visible, non-empty text of a figure."""
    return [t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


def test_heat_map_runs_from_white_to_dark_red():
    assert np.allclose(HEAT_CMAP(0.0), (1, 1, 1, 1), atol=1e-3)
    r, g, b, _ = HEAT_CMAP(1.0)
    assert r > 0.2 and g < 0.05 and b < 0.05  # hot at 0.08 of its range, (0.25, 0, 0)
    luminance = HEAT_CMAP(np.linspace(0, 1, 64))[:, :3] @ [0.2126, 0.7152, 0.0722]
    assert np.all(np.diff(luminance) <= 1e-9)
    assert (HEAT_FLOOR, HEAT_MAX) == (0.03, 1.5)


def test_receivers_take_the_matlab_colours_and_keep_their_markers():
    assert {rx: s[1] for rx, s in RECEIVER_STYLE.items()} == {
        "standard": "#000000",
        "nomap_prb": M_GREY,
        "nomap_shrink": M_GREEN,
        "evm_shrink": M_PURPLE,
        "p_r_e_shrink": M_BLUE,
        "true_shrink": "#333333",
    }
    assert {rx: s[2] for rx, s in RECEIVER_STYLE.items()} == {
        "standard": "x",
        "nomap_prb": "s",
        "nomap_shrink": "D",
        "evm_shrink": "P",
        "p_r_e_shrink": "o",
        "true_shrink": "^",
    }


def test_boxed_legend_and_matlab_axes():
    ax = Figure().subplots()
    ax.plot([0, 1], label="a")
    matlab_axes(ax)
    frame = boxed_legend(ax, ax.get_lines()).get_frame()
    assert frame.get_edgecolor() == to_rgba("black") and frame.get_linewidth() == 0.6
    assert frame.get_facecolor()[3] == 1.0
    assert type(frame.get_boxstyle()).__name__ == "Square"
    for axis in (ax.xaxis, ax.yaxis):
        tick = axis.get_major_ticks()[0]
        assert tick.tick1line.get_visible() and tick.tick2line.get_visible()
    assert all(spine.get_linewidth() == 0.6 for spine in ax.spines.values())


def test_heat_cells_hide_values_below_the_floor_and_stop_at_the_top():
    from jamloc.experiments.figures import _heat_cells

    values = np.array([[0.0, 0.02, 0.5], [np.nan, 0.031, 3.4]])
    dmrs = np.array([[False, True, False], [False, True, False]])
    ax = Figure().subplots()
    mesh = _heat_cells(ax, values, dmrs)
    assert np.size(ax.collections[0].get_array()) == values.size  # the background comes first
    assert mesh is ax.collections[1]
    hidden = np.ma.getmaskarray(mesh.get_array()).reshape(values.shape)
    assert np.array_equal(hidden, [[True, True, False], [True, False, False]])
    assert (mesh.norm.vmin, mesh.norm.vmax) == (0, 1.5) and mesh.cmap is HEAT_CMAP


def test_marked_cells_fill_exactly_the_marked_cells():
    from jamloc.experiments.figures import _marked_cells

    marked = np.zeros((12, 14), bool)
    marked[3, 5] = marked[4, 5] = True
    dmrs = np.zeros((12, 14), bool)
    dmrs[:, 2] = True
    ax = Figure().subplots()
    _marked_cells(ax, marked, dmrs)
    filled = [p for p in ax.patches if p.get_facecolor()[:3] == to_rgb(MARKED)]
    assert sorted(tuple(p.get_xy()) for p in filled) == [(4.5, 2.5), (4.5, 3.5)]
