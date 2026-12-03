"""Paper v21: Fig. 6 gains a second row with two DMRS symbols, and its legend moves into the free
slot at the end of that row."""

import csv
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba

from jamloc.experiments import resolution

REPO_ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["receiver", "attack", "jsr_db", "block_errors", "blocks"]


def _case(root, case):
    folder = root / case / "recovery"
    folder.mkdir(parents=True)
    with (folder / "recovery_X_seed0.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for jsr in (-9.0, 0.0, 9.0):
            w.writerow(dict(zip(FIELDS, ["standard", "pilot", jsr, 50, 1000], strict=True)))
            w.writerow(dict(zip(FIELDS, ["true_shrink", "pilot", jsr, 5, 1000], strict=True)))


def test_v21_sweep_adds_a_row_with_two_dmrs_symbols():
    layout = resolution.V21_LAYOUT
    assert layout[0] == resolution.V17_LAYOUT[0]  # panels (a) to (d) stay as they are
    (label, panels), *others = layout[1]
    assert not others and label == "QPSK at 8 dB SNR, two DMRS symbols"
    assert [(p[0], p[2], p[3]) for p in panels] == [
        ("d2_nom", "pilot", "(e) Block, pilot only"),
        ("d2_hop", "partial", "(f) Hopping, pilot + data"),
        ("d2_whole", resolution.WHOLE, "(g) Every pilot"),
    ]
    assert all(p[1] == resolution.V11_STEMS[p[0]] for p in panels)
    # the legend is one column, the receivers without a map above those with one
    assert list(resolution.SWEEP_RECEIVERS_V21) == [
        "standard",
        "nomap_prb",
        "nomap_shrink",
        "evm_shrink",
        "p_r_e_shrink",
        "true_shrink",
    ]
    assert resolution.SWEEP_RECEIVERS_V21 == resolution.SWEEP_RECEIVERS_V17


def test_sweep_grid_puts_the_legend_in_the_free_slot_of_the_last_row(tmp_path, monkeypatch):
    for case in ("a", "b"):
        _case(tmp_path, case)
    saved = {}
    monkeypatch.setattr(resolution, "save", lambda fig, out: saved.setdefault("fig", fig))
    layout = [
        [("one", [("a", "recovery_X", "pilot", "(a)"), ("b", "recovery_X", "pilot", "(b)")])],
        [("two", [("b", "recovery_X", "pilot", "(c)")])],
    ]
    resolution.sweep_grid(
        tmp_path, layout, tmp_path / "fig", resolution.SWEEP_RECEIVERS_V17, legend_slot=True
    )
    fig = saved["fig"]
    assert not fig.legends  # no legend row under the panels
    last_row = fig.subfigs[-1]
    group, slot = last_row.subfigs
    (legend,) = slot.legends
    frame = legend.get_frame()
    assert frame.get_edgecolor() == to_rgba("black") and frame.get_linewidth() == 0.6
    assert [t.get_text() for t in legend.get_texts()] == [
        "Baseline receiver",
        "True map, shrinkage",
    ]
    renderer = FigureCanvasAgg(fig).get_renderer()
    box = legend.get_window_extent(renderer)
    panel = group.axes[0].get_window_extent(renderer)
    figure = fig.bbox
    # the legend sits to the right of the last panel and inside the figure
    assert box.x0 > panel.x1 and box.x1 <= figure.x1
    assert box.y0 >= figure.y0 and box.y1 <= last_row.bbox.y1
    # the axis title of the last row is centred under its panels, not under the legend
    assert last_row._supxlabel is None and group._supxlabel.get_text().startswith("JSR")


def test_sweep_v21_command_draws_the_two_rows(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        resolution,
        "sweep_grid",
        lambda root, layout, out, *a, **kw: seen.update(layout=layout, **kw),
    )
    resolution.main(["sweep-v21", str(tmp_path), "--out", str(tmp_path / "fig")])
    assert seen["layout"] is resolution.V21_LAYOUT and seen["legend_slot"]
    assert seen["receivers"] is resolution.SWEEP_RECEIVERS_V21


def test_reproducing_draws_the_v21_sweep():
    text = (REPO_ROOT / "docs" / "reproducing.md").read_text(encoding="utf-8")
    block = text.split("**Paper v21.**", 1)[1]
    assert "sweep-v21 results/v11" in block and "results/v21/figures/resolution_sweep" in block
