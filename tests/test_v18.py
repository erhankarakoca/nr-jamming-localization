"""Paper v18: Fig. 5 letters its group titles and its shared axis title at the size of the panel
titles and leaves less space between the titles, the panels, the axis title and the legend."""

import csv

from jamloc.experiments import resolution
from jamloc.plotting import RC


def test_shared_titles_are_no_larger_than_panel_titles():
    assert RC["figure.titlesize"] <= RC["axes.titlesize"]
    assert RC["figure.labelsize"] <= RC["axes.labelsize"]


def test_sweep_grid_letters_and_pads_the_v18_figure(tmp_path, monkeypatch):
    fields = ["receiver", "attack", "jsr_db", "block_errors", "blocks"]
    folder = tmp_path / "a" / "recovery"
    folder.mkdir(parents=True)
    with (folder / "recovery_X_seed0.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for jsr in (-9.0, 0.0, 9.0):
            w.writerow(dict(zip(fields, ["standard", "partial", jsr, 50, 1000])))
            w.writerow(dict(zip(fields, ["nomap_shrink", "partial", jsr, 5, 1000])))
    drawn = {}

    def keep(fig, path):
        drawn["fig"] = fig

    monkeypatch.setattr(resolution, "save", keep)
    layout = [[("QPSK at 8 dB SNR", [("a", "recovery_X", "partial", "(a) Hopping")])]]
    resolution.sweep_grid(
        tmp_path, layout, tmp_path / "fig", resolution.SWEEP_RECEIVERS_V17, h_pad=0.03
    )
    fig = drawn["fig"]
    assert fig.get_layout_engine().get()["h_pad"] == 0.03
    row = fig.subfigs[0]
    group = row.subfigs[0]
    # the group title and the axis title shared by a row are no larger than a panel title
    panel_title = group.axes[0].title.get_fontsize()
    assert group._suptitle.get_fontsize() <= panel_title
    assert row._supxlabel.get_fontsize() <= panel_title
