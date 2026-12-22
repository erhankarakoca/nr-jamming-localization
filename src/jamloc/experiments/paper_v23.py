"""Paper v23: the +9 dB attacks of Table I with a jammer of any width.

Every other run of the paper jams 4 PRBs. A real jammer picks its own bandwidth, so the runs here
repeat the +9 dB attacks with blocks of 2 to 12 PRBs, where 12 PRBs are the whole allocation. The
U-Net is the one of the paper. It was trained on blocks whose width was drawn between 2 and 12 PRBs
in every slot, so no width is new to it.

The runs follow the Monte Carlo rule of ``paper_v11`` (70 block errors or 160 batches of 64 slots,
three seeds). They use a GPU if there is one, so their 4-PRB slots differ from those of Table I and
check it independently.

    python -m jamloc.experiments.paper_v23 run ROOT [--parallel 4]
    python -m jamloc.experiments.paper_v23 numbers ROOT   # BLER of every receiver and width
    python -m jamloc.experiments.paper_v23 figure ROOT --out OUT   # BLER against the width
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from jamloc.experiments import paper_v11
from jamloc.experiments.resolution import SWEEP_RECEIVERS_V22_KNOWN
from jamloc.paths import results_dir
from jamloc.plotting import (
    boxed_legend,
    matlab_axes,
    new_figure,
    paper_style,
    plot_bler,
    save,
    zero_error_handle,
)

WIDTHS = (2, 4, 6, 8, 10, 12)  # jammed PRBs of the 12 scheduled ones
RECEIVERS = ("standard", "nomap_cell", "nomap_prb", "nomap_shrink", "evm_shrink")
# the U-Net map, the oracle map, and the oracle map with the true power and channel (+H)
RECEIVERS += ("p_r_e_shrink", "true_shrink", "genie")
AT_9 = ("--jsr-db", "9")
BOTH = ("--attacks", "partial")
PULSED = ("--jammer", "pulsed")
# case: options after ``paper_v11.COMMON``
CASES = {
    "q9": (*paper_v11.QPSK, "--attacks", "pilot", "data", "partial", *AT_9),
    "q9_hop": (*paper_v11.QPSK, *paper_v11.HOP, "--attacks", "data", "partial", *AT_9),
    "q9_pulse": (*paper_v11.QPSK, *PULSED, *BOTH, *AT_9),
    "m16_9": (*paper_v11.QAM16, *BOTH, *AT_9),
    "m16_9hop": (*paper_v11.QAM16, *paper_v11.HOP, *BOTH, *AT_9),
    "m64_9": (*paper_v11.QAM64, *BOTH, *AT_9),
    "m64_9hop": (*paper_v11.QAM64, *paper_v11.HOP, *BOTH, *AT_9),
}
# Panels of the figure: (case, attack, title), QPSK in the first two and 64-QAM in the third
PANELS = (
    ("q9", "pilot", "(a) Block, pilot"),
    ("q9", "partial", "(b) Block, both"),
    ("m64_9hop", "partial", "(c) Hopping, both"),
)
# Curves of the figure, in the styles of the other figures, with names that fit on one line
CURVES = {
    "standard": "Baseline",
    "nomap_shrink": "No map",
    "p_r_e_shrink": "U-Net map",
    "genie": "+H",
}


def folder(root: Path, width: int, case: str) -> Path:
    """Results folder of one case at one jammer width."""
    return root / f"jam{width}" / case


def commands(root: Path, cases=tuple(CASES), widths=WIDTHS, seeds=paper_v11.SEEDS) -> list[tuple]:
    """(results folder, command, log file) of every case, width and seed."""
    out = []
    for case in cases:
        for width in widths:
            for seed in seeds:
                cmd = [sys.executable, "-m", "jamloc.experiments.recovery", *paper_v11.COMMON]
                cmd += [*CASES[case], "--jam-prb", str(width), "--seeds", str(seed)]
                cmd += ["--receivers", *RECEIVERS]
                log = root / "logs" / f"{case}_jam{width}_{seed}.log"
                out.append((folder(root, width, case), cmd, log))
    return out


def run(root: Path, jobs, parallel: int, models: Path) -> list[int]:
    """Run the jobs, ``parallel`` processes at a time, and return their exit codes."""
    (root / "logs").mkdir(parents=True, exist_ok=True)
    for path in {job[0] for job in jobs}:
        path.mkdir(parents=True, exist_ok=True)
        paper_v11._link_models(path, models)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    def one(job):
        path, cmd, log = job
        with log.open("w", encoding="utf-8") as f:
            code = subprocess.call(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                env={**env, "JAMLOC_RESULTS_DIR": str(path)},
            )
        with (root / "logs" / "runs.log").open("a", encoding="utf-8") as f:
            f.write(f"{log.stem} exit {code}\n")
        return code

    with ThreadPoolExecutor(parallel) as pool:
        return list(pool.map(one, jobs))


def bler(root: Path, cases=tuple(CASES), widths=WIDTHS) -> dict:
    """{(case, attack, receiver): {width: (block errors, blocks)}} over the seeds."""
    out = {}
    for case in cases:
        for width in widths:
            counts = paper_v11.counts(folder(root, width, case) / "recovery")
            for (attack, _, rx), (errors, blocks) in counts.items():
                out.setdefault((case, attack, rx), {})[width] = (errors, blocks)
    return out


def numbers(root: Path) -> str:
    """Markdown: per case and attack, the BLER (%) of every receiver at every width."""
    data, lines = bler(root), []
    for case, attack in dict.fromkeys(key[:2] for key in data):
        lines += [f"### {case} {attack}", "", "| jammed PRBs | " + " | ".join(RECEIVERS) + " |"]
        lines.append("| --- |" + " --- |" * len(RECEIVERS))
        for width in WIDTHS:
            cells = [data.get((case, attack, rx), {}).get(width) for rx in RECEIVERS]
            cells = ["-" if c is None else f"{100 * c[0] / c[1]:.3g}" for c in cells]
            lines.append(f"| {width} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def figure(root: Path, out: Path, panels=PANELS, curves=CURVES, height: float = 1.45) -> None:
    """BLER against the number of jammed PRBs, one panel per case, with 95% confidence bands."""
    data = bler(root)
    with paper_style():
        fig, axes = new_figure(height=height, ncols=len(panels), sharey=True)
        for ax, (case, attack, title) in zip(axes, panels, strict=True):
            for rx, label in curves.items():
                _, color, marker, ls, filled = SWEEP_RECEIVERS_V22_KNOWN[rx]
                style = {"color": color, "marker": marker, "ls": ls}
                if not filled:
                    style["mfc"] = "white"
                points = data[case, attack, rx]
                errors, blocks = zip(*points.values(), strict=True)
                plot_bler(ax, list(points), errors, blocks, style, label)
            ax.set(yscale="log", title=title, xticks=WIDTHS)
            matlab_axes(ax)
        drawn = [y for ax in axes for line in ax.get_lines() for y in line.get_ydata() if y > 0]
        floor = np.floor(np.log10(min(drawn)))
        axes[0].set_ylim(10.0**floor, 1.4)
        axes[0].set_yticks(10.0 ** np.arange(floor, 0.5))
        axes[0].set_ylabel("BLER")
        # on the middle panel, so that the layout keeps it clear of the legend
        axes[len(axes) // 2].set_xlabel("Width of the jammed block (PRBs)")
        handles, labels = axes[0].get_legend_handles_labels()
        if any(e == 0 for c, a, _ in panels for rx in curves for e, _ in data[c, a, rx].values()):
            handles.append(zero_error_handle())
            labels.append(handles[-1].get_label())
        boxed_legend(fig, handles, labels, loc="outside lower center", ncols=4, columnspacing=0.8)
    save(fig, out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("run", "numbers", "figure"):
        s = sub.add_parser(name)
        s.add_argument("root", type=Path)
        if name == "run":
            s.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
            s.add_argument("--parallel", type=int, default=4)
            s.add_argument("--models", type=Path, default=results_dir() / "models")
        if name == "figure":
            s.add_argument("--out", type=Path, required=True, help="path without suffix")
    args = p.parse_args(argv)
    if args.command == "numbers":
        print(numbers(args.root))
        return
    if args.command == "figure":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        figure(args.root, args.out)
        return
    codes = run(args.root, commands(args.root, args.cases), args.parallel, args.models)
    failed = sum(code != 0 for code in codes)
    print(f"{len(codes) - failed} runs done, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
