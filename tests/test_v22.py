"""Paper v22: the true map is called the oracle map, so Fig. 6 is redrawn with that label."""

from pathlib import Path

from jamloc.experiments import resolution

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_v22_receivers_call_the_true_map_the_oracle_map():
    v21, v22 = resolution.SWEEP_RECEIVERS_V21, resolution.SWEEP_RECEIVERS_V22
    assert list(v22) == list(v21)  # same receivers in the same legend order
    assert v22["true_shrink"][0] == "Oracle map, shrinkage"
    assert v22["true_shrink"][1:] == v21["true_shrink"][1:]  # same colour, marker and dash
    for rx in v21:
        if rx != "true_shrink":
            assert v22[rx] == v21[rx]
    assert not any("True" in style[0] for style in v22.values())


def test_sweep_v22_command_draws_the_v21_layout_with_the_v22_labels(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        resolution,
        "sweep_grid",
        lambda root, layout, out, *a, **kw: seen.update(layout=layout, **kw),
    )
    resolution.main(["sweep-v22", str(tmp_path), "--out", str(tmp_path / "fig")])
    assert seen["layout"] is resolution.V21_LAYOUT and seen["legend_slot"]
    assert seen["receivers"] is resolution.SWEEP_RECEIVERS_V22


def test_reproducing_draws_the_v22_sweep():
    text = (REPO_ROOT / "docs" / "reproducing.md").read_text(encoding="utf-8")
    block = text.split("**Paper v22.**", 1)[1]
    assert "sweep-v22 results/v11" in block and "results/v22/figures/resolution_sweep" in block


def test_known_sweep_adds_the_true_power_and_channel_to_the_v22_receivers():
    v22, known = resolution.SWEEP_RECEIVERS_V22, resolution.SWEEP_RECEIVERS_V22_KNOWN
    # the v22 receivers unchanged, then the two references of Table I
    assert list(known) == [*v22, "true_power", "genie"]
    assert all(known[rx] == style for rx, style in v22.items())
    assert known["true_power"][0].endswith("(+P)") and known["genie"][0].endswith("(+H)")
    # every curve its own colour and marker, and the hollow downward triangle stays reserved
    assert len({s[1] for s in known.values()}) == len({s[2] for s in known.values()}) == 8
    assert "v" not in {s[2] for s in known.values()}


def test_sweep_v22_can_draw_the_known_references(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        resolution,
        "sweep_grid",
        lambda root, layout, out, *a, **kw: seen.update(layout=layout, **kw),
    )
    known = tmp_path / "known"
    resolution.main(
        ["sweep-v22", str(tmp_path), "--out", str(tmp_path / "fig"), "--known", str(known)]
    )
    assert seen["layout"] is resolution.V21_LAYOUT and seen["legend_slot"]
    assert seen["receivers"] is resolution.SWEEP_RECEIVERS_V22_KNOWN
    assert seen["references"] == [known]  # the runs that hold the two references
    # nine legend entries (with the one for points without a block error) in the free panel
    assert seen["legend_kw"]["labelspacing"] < 0.5  # matplotlib's default
    more = tmp_path / "more"  # later folders hold more slots of some references
    resolution.main(
        ["sweep-v22", str(tmp_path), "--out", str(tmp_path / "f"), "--known", str(known), str(more)]
    )
    assert seen["references"] == [known, more]
    seen.clear()
    resolution.main(["sweep-v22", str(tmp_path), "--out", str(tmp_path / "fig")])
    assert seen.get("legend_kw") is None  # the figure without the references is unchanged
    assert "zero_label" not in seen


def test_sweep_grid_passes_the_legend_options(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(resolution, "boxed_legend", lambda *a, **kw: seen.update(kw))
    monkeypatch.setattr(resolution, "save", lambda fig, out: None)
    resolution.sweep_grid(
        tmp_path,
        resolution.V21_LAYOUT,
        tmp_path / "fig",
        legend_slot=True,
        legend_kw={"labelspacing": 0.2},
    )
    assert seen == {"loc": "center", "labelspacing": 0.2}


def test_sweep_grid_takes_the_references_from_their_own_runs(tmp_path, monkeypatch):
    # The references were simulated on other slots, together with a second oracle-map run. The
    # grid draws only the references from those runs, and every other curve from the sweep.
    def write(root, rows):
        folder = root / "q_nom" / "recovery"
        folder.mkdir(parents=True)
        with (folder / "recovery_C_snr8_seed0.csv").open("w", encoding="utf-8") as f:
            f.write("receiver,attack,jsr_db,block_errors,blocks\n")
            f.writelines(f"{rx},pilot,9.0,{e},1000\n" for rx, e in rows)

    write(tmp_path / "sweep", [("true_shrink", 100)])
    write(tmp_path / "known", [("true_shrink", 300), ("true_power", 80), ("genie", 10)])
    drawn = {}
    monkeypatch.setattr(
        resolution, "plot_bler", lambda ax, x, e, n, style, label: drawn.update({label: e})
    )
    monkeypatch.setattr(resolution, "save", lambda fig, out: None)
    layout = [[("QPSK", [resolution._panel("q_nom", "pilot", "(a)")])]]
    receivers = resolution.SWEEP_RECEIVERS_V22_KNOWN
    resolution.sweep_grid(
        tmp_path / "sweep", layout, tmp_path / "fig", receivers, references=[tmp_path / "known"]
    )
    label = {rx: style[0] for rx, style in receivers.items()}
    assert drawn == {label["true_shrink"]: [100], label["true_power"]: [80], label["genie"]: [10]}


def test_sweep_grid_takes_each_reference_from_the_last_folder_that_holds_it(tmp_path, monkeypatch):
    # +H decoded again on more slots for one case only. That case takes +H from the second
    # folder, and every other reference and case still from the first.
    def write(root, case, rows):
        folder = root / case / "recovery"
        folder.mkdir(parents=True)
        with (folder / f"{resolution.V11_STEMS[case]}_seed0.csv").open("w", encoding="utf-8") as f:
            f.write("receiver,attack,jsr_db,block_errors,blocks\n")
            f.writelines(f"{rx},pilot,9.0,{e},{n}\n" for rx, e, n in rows)

    for case in ("q_nom", "d2_nom"):
        write(tmp_path / "sweep", case, [("true_shrink", 100, 1000)])
        write(tmp_path / "known", case, [("true_power", 80, 1000), ("genie", 0, 1000)])
    write(tmp_path / "more", "q_nom", [("genie", 12, 30720)])
    drawn = []
    monkeypatch.setattr(
        resolution,
        "plot_bler",
        lambda ax, x, e, n, style, label: drawn.append((label, e[0], n[0])),
    )
    monkeypatch.setattr(resolution, "save", lambda fig, out: None)
    layout = [
        [
            (
                "QPSK",
                [
                    resolution._panel("q_nom", "pilot", "(a)"),
                    resolution._panel("d2_nom", "pilot", "(e)"),
                ],
            )
        ]
    ]
    receivers = resolution.SWEEP_RECEIVERS_V22_KNOWN
    references = [tmp_path / "known", tmp_path / "more"]
    resolution.sweep_grid(
        tmp_path / "sweep", layout, tmp_path / "fig", receivers, references=references
    )
    label = {rx: style[0] for rx, style in receivers.items()}
    shrink, power, genie = (label[rx] for rx in ("true_shrink", "true_power", "genie"))
    assert drawn == [
        (shrink, 100, 1000),
        (power, 80, 1000),
        (genie, 12, 30720),  # (a) from the folder with more slots
        (shrink, 100, 1000),
        (power, 80, 1000),
        (genie, 0, 1000),  # (e) is not in it
    ]


def test_known_sweep_keeps_its_nine_legend_entries_inside_the_figure(tmp_path, monkeypatch):
    # With the true channel some points have no block error, so the legend gains its longest
    # entry, the one for those points. The whole box must still fit beside the last row.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.legend import Legend

    from jamloc.plotting import paper_style

    def write(root, receivers, errors):
        for row in resolution.V21_LAYOUT:
            for _, panels in row:
                for case, stem, attack, _ in panels:
                    folder = root / case / "recovery"
                    folder.mkdir(parents=True, exist_ok=True)
                    with (folder / f"{stem}_seed0.csv").open("a", encoding="utf-8") as f:
                        if f.tell() == 0:
                            f.write("receiver,attack,jsr_db,block_errors,blocks\n")
                        f.writelines(
                            f"{rx},{attack},{jsr},{errors(rx)},1000\n"
                            for rx in receivers
                            for jsr in (-9.0, 0.0, 9.0)
                        )

    write(tmp_path / "sweep", resolution.SWEEP_RECEIVERS_V22, lambda rx: 50)
    write(tmp_path / "known", ["true_power", "genie"], lambda rx: 0 if rx == "genie" else 20)
    figures = []
    monkeypatch.setattr(resolution, "save", lambda fig, out: figures.append(fig))
    with paper_style():
        resolution.main(
            [
                "sweep-v22",
                str(tmp_path / "sweep"),
                "--out",
                str(tmp_path / "fig"),
                "--known",
                str(tmp_path / "known"),
            ]
        )
        (fig,) = figures
        FigureCanvasAgg(fig).draw()
        (legend,) = fig.findobj(Legend)
        box = legend.get_window_extent()
        (g,) = [ax for ax in fig.get_axes() if ax.get_title().startswith("(g)")]
        beside = g.get_window_extent()
    assert len(legend.get_texts()) == 9
    assert legend.get_texts()[-1].get_text().startswith("No block error")
    assert box.x0 >= 0 and box.x1 <= fig.bbox.x1 and box.y0 >= 0 and box.y1 <= fig.bbox.y1
    assert box.x0 > beside.x1  # clear of the panel beside it
