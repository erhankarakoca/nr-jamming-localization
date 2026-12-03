"""Paper v20: the MATLAB look, the new and redrawn figures and two measurements (plan-v20.md)."""

import re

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
    paper_style,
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


def test_numbers_bler_reads_the_v14_table():
    from jamloc.experiments.figures import V14_NUMBERS, _numbers_bler

    assert _numbers_bler(V14_NUMBERS, "q9_hop", "data 9.0", "nomap_prb") == 59.9
    assert _numbers_bler(V14_NUMBERS, "q9_hop", "data 9.0", "nomap_shrink") == 2.12
    for args in (("q9_hop", "data 9.0", "no_such_receiver"), ("no_case", "data 9.0", "nomap_prb")):
        with pytest.raises(KeyError):
            _numbers_bler(V14_NUMBERS, *args)


def test_hopping_zoom_needs_the_v14_numbers(tmp_path, monkeypatch):
    from jamloc.experiments import figures

    monkeypatch.setattr(figures, "V14_NUMBERS", tmp_path / "missing.md")
    with pytest.raises(figures.MissingInput):
        figures.hopping_zoom()


def test_zoom_row_takes_the_strongest_row_hit_two_to_four_times():
    from jamloc.experiments.figures import _zoom_row

    truth, power = np.zeros((8, 14), bool), np.zeros((8, 14))
    data = np.ones(14, bool)
    data[2] = False
    hits = ((1, [4, 6, 8], 1.0), (3, [5, 9], 2.0), (5, range(3, 9), 5.0), (7, [2], 9.0))
    for row, symbols, p in hits:
        truth[row, list(symbols)] = True
        power[row, list(symbols)] = p
    assert _zoom_row(truth, power, data) == 3  # row 5 is hit 6 times, row 7 only on the DMRS


def test_zoom_row_falls_back_to_any_row_hit_on_some_symbols():
    from jamloc.experiments.figures import _zoom_row

    truth, power = np.zeros((4, 14), bool), np.zeros((4, 14))
    data = np.ones(14, bool)
    data[2] = False
    truth[0, 3:9], power[0, 3:9] = True, 1.0
    truth[1, 5], power[1, 5] = True, 3.0
    assert _zoom_row(truth, power, data) == 1
    with pytest.raises(ValueError):
        _zoom_row(np.zeros((4, 14), bool), np.zeros((4, 14)), data)


def test_hopping_zoom_draws_the_grid_and_one_row():
    from jamloc.experiments.figures import hopping_zoom

    with paper_style():
        fig, caption = hopping_zoom()
    grid, row = fig.axes
    assert np.size(grid.collections[0].get_array()) == 12 * 14
    centres = [bar.get_x() + bar.get_width() / 2 for bar in row.containers[0]]
    assert centres == [s for s in range(14) if s != 2]  # every data symbol, not the DMRS
    assert [len(line.get_xdata()) for line in row.get_lines()][:2] == [13, 13]
    texts = [t.get_text() for t in fig.legends[0].get_texts()]
    assert any("BLER 60%" in t for t in texts) and any("BLER 2%" in t for t in texts)
    assert "60%" in caption and "2%" in caption
    assert min(_lettering(fig)) >= 8


def test_pilot_steps_reads_left_to_right():
    from jamloc.experiments.figures import pilot_steps

    with paper_style():
        fig, caption = pilot_steps()
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert len(titles) == 4
    assert titles[0].startswith("(a) Step 1") and titles[1] == "(b) Why the fit misses jamming"
    assert titles[2].startswith("(c) Steps 2 and 3") and titles[3].startswith("(d) Step 4")
    assert len({round(ax.get_position().y0, 3) for ax in fig.axes}) == 1  # one row
    assert len(fig.legends) == 1 and len(fig.legends[0].get_texts()) == 7
    assert any(t.get_text().endswith(" dB") for t in fig.axes[1].texts)  # the lift of the jamming
    assert "(d)" in caption and min(_lettering(fig)) >= 8


def test_shrinkage_example_in_the_matlab_look():
    from jamloc.experiments.figures import shrinkage_example

    fig, _ = shrinkage_example()
    colours = [p.get_facecolor()[:3] for ax in fig.axes for p in ax.patches]
    assert to_rgb(SHADE) in colours and to_rgb("#D55E00") not in colours
    assert fig.legends[0].get_frame().get_edgecolor() == to_rgba("black")
    assert min(_lettering(fig)) >= 8


def test_channel_error_shows_as_excess_power():
    from jamloc.experiments.figures import channel_error_excess

    d = channel_error_excess()
    assert list(d["prb"]) == list(range(6, 18))
    np.testing.assert_allclose(d["shortfall"], d["true"] - d["estimated"] - d["error"])
    assert np.all(np.abs(d["excess"] - d["shortfall"]) < 0.1)  # excess power measures the shortfall
    jammed = (d["prb"] >= 10) & (d["prb"] <= 13)
    assert np.abs(d["shortfall"][jammed]).max() > 0.1
    assert np.all((d["weight"] >= 0) & (d["weight"] <= 1)) and np.all(d["assigned"] >= 0)


def test_lmmse_passes_less_jamming_than_the_baseline_estimator():
    from jamloc.experiments.figures import jamming_passed

    d = jamming_passed()
    # the baseline's estimator averages neighbouring pilots, then interpolates linearly
    assert 0.35 < d["baseline"] < 0.7
    assert d["lmmse"] < 0.75 * d["baseline"]


def test_reproducing_draws_v20_on_the_cpu_with_the_paper_unet():
    text = (REPO_ROOT / "docs" / "reproducing.md").read_text(encoding="utf-8")
    block = text.split("**Paper v20.**", 1)[1]
    assert 'CUDA_VISIBLE_DEVICES=""' in block and "--unet all" in block
    for name in ("hopping_zoom", "attack_maps", "pilot_steps", "shrinkage_example", "sweep-v17"):
        assert name in block


def test_eigen_panel_labels_stay_inside_and_readable():
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from jamloc.experiments.figures import pilot_steps

    with paper_style():
        fig, _ = pilot_steps()
        renderer = FigureCanvasAgg(fig).get_renderer()
        eig = fig.axes[1]
        frame = eig.get_window_extent(renderer)
        texts = [t for t in eig.texts if t.get_text().strip()]
        for t in texts:
            box = t.get_window_extent(renderer)
            inside = frame.x0 <= box.x0 and box.x1 <= frame.x1
            assert inside and frame.y0 <= box.y0 and box.y1 <= frame.y1, t.get_text()
    lift = [t for t in texts if t.get_text().endswith(" dB")]
    assert lift and lift[0].get_bbox_patch() is not None  # readable over the markers
    assert lift[0].get_bbox_patch().get_facecolor()[:3] == (1.0, 1.0, 1.0)


def test_hopping_zoom_takes_its_bler_from_its_own_operating_point():
    from jamloc.experiments.figures import hopping_zoom

    with pytest.raises(KeyError):
        hopping_zoom(jsr_db=6.0)  # Table I's runs give the BLER at +9 dB
    with pytest.raises(ValueError):
        hopping_zoom(snr_db=15.0)  # with QPSK at 8 dB SNR


def test_results_tables_of_v20_keep_their_columns():
    text = (REPO_ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    section = text.split("## 33. Two measurements behind paper v20", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("|")]
    cells = {len(re.split(r"(?<!\\)\|", row.strip().strip("|"))) for row in rows}
    assert rows and cells == {5}  # a pipe inside a cell must be escaped


def test_residual_panel_names_the_weight_of_the_pilot_variance():
    # q_p = sigma^2 max(R_b, 1): a PRB whose residual is below 1 keeps the weight of a clean one
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from jamloc.experiments.figures import pilot_steps

    with paper_style():
        fig, _ = pilot_steps()
        renderer = FigureCanvasAgg(fig).get_renderer()
        res = fig.axes[2]
        (label,) = [t for t in res.texts if "weight" in t.get_text()]
        assert label.get_text() == r"weight $1/\max(R_b, 1)$"
        frame, box = res.get_window_extent(renderer), label.get_window_extent(renderer)
        assert frame.x0 <= box.x0 and box.x1 <= frame.x1 and box.y1 <= frame.y1
        # at least 6 pt above every bar under it
        bars = [bar.get_window_extent(renderer) for bar in res.containers[0]]
        gap = 6 * fig.dpi / 72
        assert all(bar.y1 + gap < box.y0 or bar.x1 < box.x0 or box.x1 < bar.x0 for bar in bars)
