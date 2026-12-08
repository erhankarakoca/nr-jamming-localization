"""How finely to estimate the jamming power, and with which map: tables and figures.

The resolution study crosses the map a soft receiver gets (none, the EVM threshold, the U-Net,
the true map) with how it estimates the jamming power of the data cells (one value per PRB, the
same scaled by 2 or 4, each cell on its own, or shrinkage of each cell towards its PRB). Its runs
are ordinary ``jamloc.experiments.recovery`` runs with these receivers (``docs/reproducing.md``).

``merge`` joins run folders that decoded the same slots (same seed, cases and JSR grid) into one
folder of per-seed files. A receiver found in more than one folder must have the same counts in
all of them, which checks that the slots are the same. ``--plot-only`` of the recovery script
then pools the seeds and writes the paired differences.

    python -m jamloc.experiments.resolution merge OUT DIR [DIR ...]
    python -m jamloc.experiments.resolution table DIR
    python -m jamloc.experiments.resolution sweep DIR [DIR]   # BLER against JSR, one figure
    python -m jamloc.experiments.resolution sweep-v11 ROOT    # the two rows of paper v11
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from jamloc.plotting import (
    KNOWN_STYLE,
    RECEIVER_STYLE,
    ZERO_ERROR_LABEL,
    boxed_legend,
    matlab_axes,
    new_figure,
    paper_style,
    plot_bler,
    save,
    zero_error_handle,
)

# map: {estimate: receiver}
ARMS = {
    "none": {
        "per PRB": "nomap_prb",
        "per PRB x2": "nomap_prb2",
        "per PRB x4": "nomap_prb4",
        "per cell": "nomap_cell",
        "shrinkage": "nomap_shrink",
    },
    "EVM": {"per PRB": "evm_prb", "per cell": "evm_cell", "shrinkage": "evm_shrink"},
    "U-Net": {
        "per PRB": "p_r_e_soft",
        "per PRB x2": "p_r_e_prb2",
        "per PRB x4": "p_r_e_prb4",
        "per cell": "p_r_e_cell",
        "shrinkage": "p_r_e_shrink",
    },
    "true, per PRB": {"per PRB": "true_prb_soft", "shrinkage": "true_prb_shrink"},
    "true": {"per PRB": "true_soft", "per cell": "true_cell", "shrinkage": "true_shrink"},
}
# (file stem, attack, JSR as written in the CSV, column title)
CASES = [
    ("recovery_C", "none", "nan", "benign"),
    ("recovery_C", "pilot", "9.0", "pilot"),
    ("recovery_C", "data", "9.0", "data"),
    ("recovery_C", "partial", "9.0", "partial"),
    ("recovery_C_pulsed", "data", "9.0", "pulsed data"),
    ("recovery_C_pulsed", "partial", "9.0", "pulsed partial"),
    ("recovery_C_hopping", "data", "9.0", "hopping data"),
    ("recovery_C_hopping", "partial", "9.0", "hopping partial"),
    ("recovery_C", "pilot_whole_allocation", "3.0", "all pilots +3"),
    ("recovery_C", "pilot_whole_allocation", "9.0", "all pilots +9"),
]
QAM_CASES = [
    ("recovery_C_snr15_mcs13", a, j, f"{a} {float(j):+g}")
    for a in ("pilot", "data", "partial")
    for j in ("3.0", "9.0")
]
# Names as in the paper: (label, color, marker, line style)
SWEEP_RECEIVERS = {
    "standard": ("Baseline receiver", "#000000", "x", ":"),
    "nomap_prb": ("No map, PRB average", "#999999", "s", "--"),
    "evm_shrink": ("EVM map, shrinkage", "#E69F00", "D", "-."),
    "p_r_e_shrink": ("U-Net map, shrinkage", "#0072B2", "o", "-"),
    "nomap_shrink": ("No map, shrinkage", "#009E73", "h", "-"),
    "true_shrink": ("True map, shrinkage", "#CC0000", "^", ":"),
}


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def merge(out: Path, folders: list[Path]) -> list[str]:
    """Merge the per-seed CSVs and per-slot outcomes of ``folders`` into ``out``. The first folder
    that has a receiver at a point provides it, and every later folder with the same receiver and
    point must agree on its block errors and blocks. Returns the disagreements."""
    out.mkdir(parents=True, exist_ok=True)
    problems = []
    names = sorted({p.name for d in folders for p in d.glob("recovery_*_seed*.csv")})
    for name in names:
        rows, slots = {}, {}
        for d in folders:
            path = d / name
            if not path.is_file():
                continue
            for r in _read(path):
                key = (r["receiver"], r["attack"], r["jsr_db"])
                if key in rows:
                    old = rows[key]
                    if (old["block_errors"], old["blocks"]) != (r["block_errors"], r["blocks"]):
                        problems.append(
                            f"{name} {key}: {old['block_errors']}/{old['blocks']} in an earlier "
                            f"folder, {r['block_errors']}/{r['blocks']} in {d}"
                        )
                    continue
                rows[key] = r
            npz = path.with_name(path.stem + "_slots.npz")
            if npz.is_file():
                for k, v in np.load(npz).items():
                    slots.setdefault(k, v)
        fields = list(next(iter(rows.values())))
        with (out / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows.values())
        np.savez_compressed(out / (Path(name).stem + "_slots.npz"), **slots)
    return problems


def pooled(folder: Path, stem: str) -> dict:
    """{(receiver, attack, jsr): [block errors, blocks]} summed over the seed files of a stem."""
    out = defaultdict(lambda: [0, 0])
    for path in sorted(folder.glob(f"{stem}_seed*.csv")):
        if "_slots" in path.name:
            continue
        for r in _read(path):
            key = (r["receiver"], r["attack"], r["jsr_db"])
            out[key][0] += int(r["block_errors"])
            out[key][1] += int(r["blocks"])
    return out


def table(folder: Path, cases=CASES) -> list[dict]:
    """BLER (%) of every arm at every case. The scaled per-PRB estimates appear as one row that
    takes, per case, the best of the scales 1, 2 and 4, the most favorable choice for them."""
    data = {stem: pooled(folder, stem) for stem in {c[0] for c in cases}}

    def bler(rx, stem, attack, jsr):
        e, n = data[stem].get((rx, attack, jsr), (0, 0))
        return (100 * e / n, n) if n else (None, 0)

    rows = []
    for mask, arms in ARMS.items():
        estimates = {name: [rx] for name, rx in arms.items() if " x" not in name}
        if "per PRB x2" in arms:
            estimates["per PRB, best scale"] = [
                arms["per PRB"],
                arms["per PRB x2"],
                arms["per PRB x4"],
            ]
        for name, rxs in estimates.items():
            row = {"map": mask, "estimate": name}
            for stem, attack, jsr, title in cases:
                # a tie keeps the unscaled estimate, the first in ``rxs``
                values = [(bler(rx, stem, attack, jsr), i, rx) for i, rx in enumerate(rxs)]
                values = [(b, i, n, rx) for (b, n), i, rx in values if b is not None]
                row[title] = min(values)[0:1] + min(values)[2:] if values else None
            rows.append(row)
    return rows


def markdown(rows, cases=CASES) -> str:
    titles = [c[3] for c in cases]
    lines = ["| map | estimate | " + " | ".join(titles) + " |", "|" + " --- |" * (len(titles) + 2)]
    for r in rows:
        cells = []
        for t in titles:
            v = r[t]
            if v is None:
                cells.append("-")
            else:
                scale = f" (x{v[2][-1]})" if v[2][-1] in "24" else ""
                cells.append(f"{v[0]:.2f}{scale}")
        lines.append(f"| {r['map']} | {r['estimate']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# Panels of the sweep figure: (file stem, attack, title)
SWEEP_PANELS = [
    ("recovery_C", "pilot", "(a) Pilot only"),
    ("recovery_C", "partial", "(b) Pilot + data"),
    ("recovery_C_hopping", "data", "(c) Hopping, data only"),
    ("recovery_C_hopping", "partial", "(d) Hopping, pilot + data"),
]
# With 16-QAM (paper v10): three QPSK panels and two 16-QAM panels, with a label over each group
QAM = "_snr18_mcs13"
SWEEP_PANELS_QAM = [
    ("recovery_C", "pilot", "(a) Block, pilot only"),
    ("recovery_C_hopping", "data", "(b) Hopping, data only"),
    ("recovery_C_hopping", "partial", "(c) Hopping, pilot + data"),
    (f"recovery_C{QAM}", "partial", "(d) Block, pilot + data"),
    (f"recovery_C_hopping{QAM}", "partial", "(e) Hopping, pilot + data"),
]
SWEEP_GROUPS_QAM = [(0, 2, "QPSK at 15 dB SNR"), (3, 4, "16-QAM at 18 dB SNR")]


def bler_floor(values) -> float:
    """Bottom of a log BLER axis, the decade below the lowest point drawn and at most 1e-4."""
    return min(1e-4, 10.0 ** np.floor(np.log10(min(values, default=1e-4))))


def sweep(folders: list[Path], out: Path, panels=SWEEP_PANELS, groups=()) -> None:
    """BLER against JSR, one panel per case of ``panels``, for ``SWEEP_RECEIVERS``. ``groups``
    puts a label over panels ``first`` to ``last``: ``[(first, last, label), ...]``."""
    data = {}
    for folder in folders:
        for stem in {p[0] for p in panels}:
            for key, v in pooled(folder, stem).items():
                data[(stem, *key)] = v
    with paper_style():
        if groups:  # one subfigure per group, with its label on top
            fig = Figure(figsize=(7.16, 1.9), layout="constrained")
            widths = [last - first + 1 for first, last, _ in groups]
            subfigs = fig.subfigures(1, len(groups), width_ratios=widths, wspace=0.01)
            axes = []
            for sub, width, (_, _, label) in zip(subfigs, widths, groups, strict=True):
                sub.suptitle(label, fontsize=7)
                axes += list(np.atleast_1d(sub.subplots(1, width, sharey=True)))
        else:
            fig, axes = new_figure(width=7.16, height=1.95, ncols=len(panels), sharey=True)
        for ax, (stem, attack, title) in zip(axes, panels, strict=True):
            for rx, (label, color, marker, ls) in SWEEP_RECEIVERS.items():
                points = sorted(
                    (float(k[3]), v)
                    for k, v in data.items()
                    if k[0] == stem and k[1] == rx and k[2] == attack and k[3] != "nan"
                )
                if not points:
                    continue
                x = [p[0] for p in points]
                errors = [p[1][0] for p in points]
                blocks = [p[1][1] for p in points]
                style = {"color": color, "marker": marker, "ls": ls, "ms": 3, "lw": 1}
                plot_bler(ax, x, errors, blocks, style, label)
            ax.set_yscale("log")
            ax.set_xlabel("JSR per jammed RE [dB]")
            ax.set_title(title, fontsize=7)
        axes[0].set_ylabel("BLER")
        drawn = [y for ax in axes for line in ax.get_lines() for y in line.get_ydata() if y > 0]
        for ax in axes:  # every panel on the same y axis, also across groups
            ax.set_ylim(bler_floor(drawn), 1.2)
        legend = {}  # one entry per receiver, from whichever panel has its curve
        for ax in axes:
            for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
                legend.setdefault(label, handle)
        labels = [s[0] for s in SWEEP_RECEIVERS.values() if s[0] in legend]
        handles = [legend[label] for label in labels]
        handles.append(zero_error_handle())
        labels.append(handles[-1].get_label())
        fig.legend(handles, labels, loc="outside lower center", ncols=4, fontsize=6)
    save(fig, out)


# Paper v11: the receivers of the v10 figure and the true map without shrinkage (a plain average
# over the marked cells of a PRB row)
SWEEP_RECEIVERS_V11 = {
    **SWEEP_RECEIVERS,
    "true_soft": ("True map, PRB average", "#CC79A7", "P", "--"),
}


def sweep_grid(
    root: Path,
    layout,
    out: Path,
    receivers=SWEEP_RECEIVERS_V11,
    row_height: float = 1.5,
    legend_cols: int = 4,
    xticks=None,
    h_pad: float | None = None,
    legend_slot: bool = False,
    legend_kw: dict | None = None,
    references: list[Path] | None = None,
    zero_label: str = ZERO_ERROR_LABEL,
) -> None:
    """BLER against JSR in rows of labelled panel groups. ``layout`` is a list of rows, a row a
    list of groups ``(label, panels)``, a panel ``(case, stem, attack, title)`` whose per-seed
    files are in ``root/case/recovery``. Every panel shares one y axis. A receiver's style is
    ``(label, colour, marker, line style)``, optionally followed by whether its marker is
    filled. ``h_pad`` (inches) narrows the vertical gaps between the titles, the panels, the
    axis title and the legend. With ``legend_slot`` the legend fills the panels that the last
    row leaves free instead of a row of its own. ``legend_kw`` goes to the legend, for example a
    tighter ``labelspacing`` when many receivers share the free panel. ``references`` are
    folders of runs like ``root`` from which the receivers of ``KNOWN_STYLE`` are drawn, each
    from the last folder that holds it; every other curve still comes from ``root``. ``zero_label`` names the points without a block
    error in the legend."""
    data = {}
    for row in layout:
        for _, panels in row:
            for case, stem, _, _ in panels:
                for key, v in pooled(root / case / "recovery", stem).items():
                    data[(case, stem, *key)] = v
                for folder in references or []:
                    for key, v in pooled(folder / case / "recovery", stem).items():
                        if key[0] in KNOWN_STYLE:
                            data[(case, stem, *key)] = v
    n_panels = max(sum(len(panels) for _, panels in row) for row in layout)  # in the widest row
    free = n_panels - sum(len(panels) for _, panels in layout[-1])
    if legend_slot and free < 1:
        raise ValueError("the last row leaves no panel free for the legend")
    with paper_style():
        height = row_height * len(layout) + (0.0 if legend_slot else 0.35)  # room for the legend
        fig = Figure(figsize=(7.16, height), layout="constrained")
        if h_pad is not None:
            fig.get_layout_engine().set(h_pad=h_pad, hspace=0.0)
        row_figs = np.atleast_1d(fig.subfigures(len(layout), 1, hspace=0.02))
        axes, specs, row_starts, label_figs = [], [], [], []
        for k, (row_fig, row) in enumerate(zip(row_figs, layout, strict=True)):
            row_starts.append(len(axes))
            widths = [len(panels) for _, panels in row]
            slot = legend_slot and k == len(layout) - 1
            group_figs = list(
                np.atleast_1d(
                    row_fig.subfigures(
                        1,
                        len(row) + slot,
                        width_ratios=widths + [free] * slot,
                        wspace=0.01,
                    )
                )
            )
            if slot:  # the legend's panel; the axis title goes under the panels beside it
                legend_fig = group_figs.pop()
                label_figs += group_figs
            else:
                label_figs.append(row_fig)
            for sub, width, (label, panels) in zip(group_figs, widths, row, strict=True):
                sub.suptitle(label)
                axes += list(np.atleast_1d(sub.subplots(1, width, sharey=True)))
                specs += panels
        for ax, (case, stem, attack, title) in zip(axes, specs, strict=True):
            for rx, (label, color, marker, ls, *filled) in receivers.items():
                points = sorted(
                    (float(k[4]), v)
                    for k, v in data.items()
                    if k[:4] == (case, stem, rx, attack) and k[4] != "nan"
                )
                if not points:
                    continue
                style = {"color": color, "marker": marker, "ls": ls}
                if filled and not filled[0]:
                    style["mfc"] = "white"
                x = [p[0] for p in points]
                plot_bler(ax, x, [p[1][0] for p in points], [p[1][1] for p in points], style, label)
            ax.set_yscale("log")
            ax.set_title(title)
            matlab_axes(ax)
            if xticks is not None:
                ax.set_xticks(xticks)
        for label_fig in label_figs:  # one axis title per row
            label_fig.supxlabel("JSR per jammed resource element (dB)")
        drawn = [y for ax in axes for line in ax.get_lines() for y in line.get_ydata() if y > 0]
        # the decade below the lowest point drawn (bler_floor would keep the axis down to 1e-4)
        floor = 10.0 ** np.floor(np.log10(min(drawn, default=1e-4)))
        # a hollow triangle (no block error) is drawn without a line style
        zero_points = any(
            line.get_linestyle() == "None" and len(line.get_ydata())
            for ax in axes
            for line in ax.get_lines()
        )
        decades = 10.0 ** np.arange(np.log10(floor), 0.5)
        for k, ax in enumerate(axes):
            ax.set_ylim(floor, 1.2)
            ax.set_yticks(decades)  # every decade labelled
            if k in row_starts:  # one axis title per row
                ax.set_ylabel("BLER")
        legend = {}
        for ax in axes:
            for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
                legend.setdefault(label, handle)
        labels = [s[0] for s in receivers.values() if s[0] in legend]
        handles = [legend[label] for label in labels]
        if zero_points:
            handles.append(zero_error_handle(zero_label))
            labels.append(handles[-1].get_label())
        if legend_slot:
            boxed_legend(legend_fig, handles, labels, loc="center", **(legend_kw or {}))
        else:
            boxed_legend(fig, handles, labels, loc="outside lower center", ncols=legend_cols)
    save(fig, out)


# Stems of the v11 decoding cases (folder: file stem), see docs/reproducing.md
V11_STEMS = {
    "q_nom": "recovery_C_snr8",
    "q_hop": "recovery_C_hopping_snr8",
    "q_whole": "recovery_C_snr8",
    # recovery leaves its default SNR, 15 dB, out of the file name
    "m16_nom": "recovery_C_mcs13",
    "m16_hop": "recovery_C_hopping_mcs13",
    "m64_nom": "recovery_C_snr18_mcs17",
    "m64_hop": "recovery_C_hopping_snr18_mcs17",
    "d2_nom": "recovery_C_snr8_dmrs2",
    "d2_hop": "recovery_C_hopping_snr8_dmrs2",
    "d2_whole": "recovery_C_snr8_dmrs2",
}


def _panel(case: str, attack: str, title: str) -> tuple:
    return (case, V11_STEMS[case], attack, title)


WHOLE = "pilot_whole_allocation"
V11_LAYOUT = [
    [
        (
            "QPSK at 8 dB SNR",
            [
                _panel("q_nom", "pilot", "(a) Block, pilot only"),
                _panel("q_hop", "data", "(b) Hopping, data only"),
                _panel("q_hop", "partial", "(c) Hopping, pilot + data"),
                _panel("q_whole", WHOLE, "(d) Every pilot"),
            ],
        ),
        (
            "16-QAM at 15 dB SNR",
            [
                _panel("m16_nom", "partial", "(e) Block, pilot + data"),
                _panel("m16_hop", "partial", "(f) Hopping, pilot + data"),
            ],
        ),
    ],
    [
        (
            "64-QAM at 18 dB SNR",
            [
                _panel("m64_nom", "partial", "(g) Block, pilot + data"),
                _panel("m64_hop", "partial", "(h) Hopping, pilot + data"),
            ],
        ),
        (
            "QPSK at 8 dB SNR, two DMRS symbols",
            [
                _panel("d2_nom", "pilot", "(i) Block, pilot only"),
                _panel("d2_hop", "partial", "(j) Hopping, pilot + data"),
                _panel("d2_whole", WHOLE, "(k) Every pilot"),
            ],
        ),
    ],
]


# Paper v17: one row of four panels, the attacks that carry the story, with the receivers in the
# styles shared by every figure of the paper
# (in legend order, filled column by column: the receivers without a map on the first row of
# the legend and those with a map on the second)
SWEEP_RECEIVERS_V17 = {
    rx: RECEIVER_STYLE[rx]
    for rx in ("standard", "evm_shrink", "nomap_prb", "p_r_e_shrink", "nomap_shrink", "true_shrink")
}
V17_LAYOUT = [
    [
        (
            "QPSK at 8 dB SNR",
            [
                _panel("q_nom", "pilot", "(a) Block, pilot only"),
                _panel("q_hop", "partial", "(b) Hopping, pilot + data"),
            ],
        ),
        ("16-QAM at 15 dB SNR", [_panel("m16_hop", "partial", "(c) Hopping, pilot + data")]),
        ("64-QAM at 18 dB SNR", [_panel("m64_hop", "partial", "(d) Hopping, pilot + data")]),
    ],
]

# Paper v21: the row of v17 and a row with two DMRS symbols, whose free fourth panel holds the
# legend in one column (the receivers without a map above those with one)
SWEEP_RECEIVERS_V21 = {
    rx: RECEIVER_STYLE[rx]
    for rx in ("standard", "nomap_prb", "nomap_shrink", "evm_shrink", "p_r_e_shrink", "true_shrink")
}
V21_LAYOUT = [
    V17_LAYOUT[0],
    [
        (
            "QPSK at 8 dB SNR, two DMRS symbols",
            [
                _panel("d2_nom", "pilot", "(e) Block, pilot only"),
                _panel("d2_hop", "partial", "(f) Hopping, pilot + data"),
                _panel("d2_whole", WHOLE, "(g) Every pilot"),
            ],
        ),
    ],
]

# Paper v22: the v21 figure, with the true map named the oracle map, as the literature calls a
# reference that is told the attacked cells
SWEEP_RECEIVERS_V22 = {
    rx: (label.replace("True map", "Oracle map"), *style)
    for rx, (label, *style) in SWEEP_RECEIVERS_V21.items()
}
# The v22 figure with the references of Table I that also know the jamming power and the channel
SWEEP_RECEIVERS_V22_KNOWN = {**SWEEP_RECEIVERS_V22, **KNOWN_STYLE}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("merge", help="merge run folders that decoded the same slots")
    m.add_argument("out", type=Path)
    m.add_argument("folders", type=Path, nargs="+")
    t = sub.add_parser("table", help="BLER of every arm at every case")
    t.add_argument("folder", type=Path)
    t.add_argument("--qam", action="store_true", help="the 16-QAM cases")
    s = sub.add_parser("sweep", help="BLER against JSR")
    s.add_argument("folders", type=Path, nargs="+")
    s.add_argument("--out", type=Path, default=None)
    s.add_argument("--with-qam", action="store_true", help="the panels of paper v10, with 16-QAM")
    g = sub.add_parser("sweep-v11", help="BLER against JSR, the two rows of paper v11")
    g.add_argument("root", type=Path, help="folder with one subfolder per decoding case")
    g.add_argument("--out", type=Path, default=None)
    h = sub.add_parser("sweep-v17", help="BLER against JSR, the one row of paper v17")
    h.add_argument("root", type=Path, help="folder with one subfolder per decoding case")
    h.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("sweep-v21", help="BLER against JSR, paper v21 (one and two DMRS symbols)")
    v.add_argument("root", type=Path, help="folder with one subfolder per decoding case")
    v.add_argument("--out", type=Path, required=True)
    w = sub.add_parser("sweep-v22", help="BLER against JSR, paper v22 (v21 with the oracle map)")
    w.add_argument("root", type=Path, help="folder with one subfolder per decoding case")
    w.add_argument("--out", type=Path, required=True)
    w.add_argument(
        "--known",
        type=Path,
        nargs="+",
        help="also the true power and channel, from the runs in these folders (the last wins)",
    )
    args = p.parse_args(argv)
    if args.command == "merge":
        problems = merge(args.out, args.folders)
        print("\n".join(problems) or "every receiver found twice has the same counts")
    elif args.command == "sweep-v11":
        out = args.out or args.root / "resolution_sweep"
        sweep_grid(args.root, V11_LAYOUT, out)
        print(f"Wrote {out}.pdf/.png")
    elif args.command == "sweep-v17":
        sweep_grid(
            args.root,
            V17_LAYOUT,
            args.out,
            SWEEP_RECEIVERS_V17,
            row_height=1.38,
            legend_cols=3,
            xticks=[-9, 0, 9],
            h_pad=0.03,
        )
        print(f"Wrote {args.out}.pdf/.png")
    elif args.command in ("sweep-v21", "sweep-v22"):
        receivers = SWEEP_RECEIVERS_V21 if args.command == "sweep-v21" else SWEEP_RECEIVERS_V22
        extra = {}
        if getattr(args, "known", None) is not None:  # nine legend entries in the free panel
            receivers = SWEEP_RECEIVERS_V22_KNOWN
            # shorter handles and a shorter last entry keep the box beside the last row
            extra["legend_kw"] = {
                "labelspacing": 0.2,
                "borderpad": 0.3,
                "handlelength": 1.2,
                "handletextpad": 0.4,
            }
            extra["zero_label"] = "No block error (upper bound)"  # the caption gives the 95%
            extra["references"] = args.known
        sweep_grid(
            args.root,
            V21_LAYOUT,
            args.out,
            receivers=receivers,
            row_height=1.38,
            xticks=[-9, 0, 9],
            h_pad=0.03,
            legend_slot=True,
            **extra,
        )
        print(f"Wrote {args.out}.pdf/.png")
    elif args.command == "table":
        cases = QAM_CASES if args.qam else CASES
        print(markdown(table(args.folder, cases), cases))
    else:
        out = args.out or args.folders[0] / "resolution_sweep"
        if args.with_qam:
            sweep(args.folders, out, SWEEP_PANELS_QAM, SWEEP_GROUPS_QAM)
        else:
            sweep(args.folders, out)
        print(f"Wrote {out}.pdf/.png")


if __name__ == "__main__":
    main()
