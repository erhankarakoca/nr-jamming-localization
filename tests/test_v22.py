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
    resolution.main(["sweep-v22", str(tmp_path), "--out", str(tmp_path / "fig"), "--known"])
    assert seen["layout"] is resolution.V21_LAYOUT and seen["legend_slot"]
    assert seen["receivers"] is resolution.SWEEP_RECEIVERS_V22_KNOWN
    # nine legend entries (with the one for points without a block error) in the free panel
    assert seen["legend_kw"]["labelspacing"] < 0.5  # matplotlib's default
    seen.clear()
    resolution.main(["sweep-v22", str(tmp_path), "--out", str(tmp_path / "fig")])
    assert seen.get("legend_kw") is None  # the figure without the references is unchanged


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
