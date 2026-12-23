"""Paper v14: the receivers that the review of v13 asked for, at +9 dB JSR.

The review raised two questions.

1. How much of the gain over the baseline receiver comes from our LMMSE interpolator, how much
   from the pilot weights and how much from the jamming estimate? ``lmmse`` trusts every pilot alike
   and assigns no jamming power, ``nomap_pw`` adds the pilot weights of ``nomap_shrink`` but still
   no jamming power, and ``nomap_shrink`` adds shrinkage on the data.
2. Does the U-Net map beat a classical map that, unlike the EVM map, also tests the pilots?
   ``block_shrink`` uses the map of the block test (``baselines.block_test_scores``, section 11 of
   ``docs/results.md``), which marks a DMRS cell by the exact p-value of its residual and the data
   cells of a PRB by their averaged EVM, with shrinkage as for the other maps. Its nulls come from
   the QPSK validation split, so it runs only with QPSK.

The +9 dB runs of paper v11 drew their slots on a GPU, whose random numbers differ from those of
the CPU, so the new receivers cannot be paired with them. Every case here therefore repeats a +9 dB
case of v11 with the same options, on the CPU, and decodes every receiver of v11 together with the
new ones, under the Monte Carlo rule of v11 (70 block errors or 160 batches of 64 slots, three
seeds). The text of the paper quotes its +9 dB numbers from these runs.

    python -m jamloc.experiments.paper_v14 run ROOT [--cases ...] [--parallel 8]
    python -m jamloc.experiments.paper_v14 run ROOT --receivers true_power genie  # add to a run
    python -m jamloc.experiments.paper_v14 pool ROOT     # pooled CSVs and paired differences
    python -m jamloc.experiments.paper_v14 numbers ROOT  # BLER and differences at each point
    python -m jamloc.experiments.paper_v14 table ROOT    # the rows of Table III in LaTeX
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from jamloc.experiments import paper_v11
from jamloc.paths import results_dir

SEEDS = paper_v11.SEEDS
# The interpolator, the pilot weights and the jamming estimate, one at a time
ATTRIBUTION = ("standard", "lmmse", "nomap_pw", "nomap_shrink")
# Every receiver of paper v11 plus the new ones, so that every number the text quotes at +9 dB
# comes from one run on the same slots. The block test's nulls come from one-DMRS QPSK data.
ARMS = (*paper_v11.ALL, "lmmse", "nomap_pw")
# The oracle map, then also its true jamming power, then also the true channel: what estimating
# the power and the channel costs (added after v22, decoded on the same slots as the rest)
KNOWN = ("true_power", "genie")
ARMS = (*ARMS, *KNOWN)
# The closest published receiver, and one that measures the jamming on the DMRS only, both added
# after reviews of v22 on the same slots
ARMS = (*ARMS, "power_test", "prb_dmrs")
QPSK_ARMS = (*ARMS, "block_shrink")
# case of paper_v11 (same options): receivers
CASES = {
    case: (paper_v11.CASES[case][0], QPSK_ARMS if case.startswith("q9") else ARMS)
    for case in ("q9", "q9_hop", "q9_pulse", "q9_whole", "m16_9", "m16_9hop", "m64_9", "m64_9hop")
}
# With two DMRS symbols: the pilot attack on both DMRS symbols, and (for the table of v21) on
# the first one only, on the pilots and data, hopping, and on every pilot
D2 = (*paper_v11.QPSK, "--dmrs2")
CASES["d2_9"] = ((*D2, "--attacks", "pilot", "--jsr-db", "9"), ARMS)
CASES["d2_9_first"] = ((*D2, "--jammer", "first_dmrs", "--attacks", "pilot", "--jsr-db", "9"), ARMS)
CASES["d2_9_both"] = ((*D2, "--attacks", "partial", "--jsr-db", "9"), ARMS)
CASES["d2_9_hop"] = ((*D2, "--jammer", "hopping", "--attacks", "partial", "--jsr-db", "9"), ARMS)
CASES["d2_9_whole"] = ((*D2, "--attacks", "pilot_whole_allocation", "--jsr-db", "9"), ARMS)
# Two limits the text states: a jammer that sends the pilot sequence itself, which looks like a
# second channel, and the noise power estimated in every slot from the empty DMRS comb
LIMIT_ARMS = ("standard", "power_test", "lmmse", "nomap_pw", "nomap_shrink", "p_r_e_shrink")
LIMIT_ARMS += ("true_shrink",)
SPOOF = ("--jammer", "spoof", "--jsr-db", "9", "--target-block-errors", "700")
NOISE = ("--noise-estimate", "comb", "--jsr-db", "9", "--attacks", "pilot", "data", "partial")
NOISE += ("pilot_whole_allocation",)
LIMITS = {
    "q9_spoof": ((*paper_v11.QPSK, *SPOOF), LIMIT_ARMS),
    "q9_noise": ((*paper_v11.QPSK, *NOISE), LIMIT_ARMS),
}
CASES.update(LIMITS)
# Differences the text may quote: (receiver, reference), those of v11 first
PAIRS = (
    *paper_v11.PAIRS,
    ("nomap_prb", "nomap_shrink"),
    ("true_prb_soft", "true_soft"),
    ("nomap_shrink", "true_shrink"),
    ("lmmse", "standard"),
    ("nomap_pw", "lmmse"),
    ("nomap_shrink", "nomap_pw"),
    ("nomap_pw", "true_shrink"),
    ("block_shrink", "nomap_shrink"),
    ("p_r_e_shrink", "block_shrink"),
    ("block_shrink", "true_shrink"),
    ("true_power", "true_shrink"),
    ("genie", "true_power"),
    ("genie", "true_shrink"),
    ("p_r_e_shrink", "genie"),
    ("nomap_shrink", "power_test"),
    ("p_r_e_shrink", "power_test"),
    ("prb_dmrs", "standard"),
    ("prb_dmrs", "power_test"),
    ("nomap_shrink", "prb_dmrs"),
    ("p_r_e_shrink", "prb_dmrs"),
)
# The BLER table of the paper: (case, attack, JSR as the CSV writes it, group, row label), and the
# receivers of its columns. First the baseline and the other two receivers, then the steps of ours.
# The text gives what the true jamming power alone adds to the oracle map (true_power).
TABLE_ROWS = (
    ("q9", "pilot", "9.0", "QPSK", "Block, pilot"),
    ("q9", "data", "9.0", "QPSK", "Block, data"),
    ("q9", "partial", "9.0", "QPSK", "Block, both"),
    ("q9_hop", "data", "9.0", "QPSK", "Hopping, data"),
    ("q9_hop", "partial", "9.0", "QPSK", "Hopping, both"),
    ("q9_pulse", "partial", "9.0", "QPSK", "Pulsed, both"),
    ("q9_whole", "pilot_whole_allocation", "9.0", "QPSK", "Every pilot"),
    ("d2_9", "pilot", "9.0", "QPSK, 2 DMRS", "Block, pilot"),
    ("d2_9_first", "pilot", "9.0", "QPSK, 2 DMRS", "1st DMRS"),
    ("d2_9_both", "partial", "9.0", "QPSK, 2 DMRS", "Block, both"),
    ("d2_9_hop", "partial", "9.0", "QPSK, 2 DMRS", "Hopping, both"),
    ("d2_9_whole", "pilot_whole_allocation", "9.0", "QPSK, 2 DMRS", "Every pilot"),
    ("m16_9", "partial", "9.0", "16-QAM", "Block, both"),
    ("m16_9hop", "partial", "9.0", "16-QAM", "Hopping, both"),
    ("m64_9", "partial", "9.0", "64-QAM", "Block, both"),
    ("m64_9hop", "partial", "9.0", "64-QAM", "Hopping, both"),
)
TABLE_COLUMNS = ("standard", "power_test", "prb_dmrs", *ATTRIBUTION[1:], "evm_shrink")
TABLE_COLUMNS += ("p_r_e_shrink", "true_shrink", "genie")
# Groups whose name is too wide for the first column: its lines, one per row
GROUP_LINES = {"QPSK, 2 DMRS": ("QPSK,", "2 DMRS")}


def commands(root: Path, cases, seeds=SEEDS, receivers=None) -> list[tuple[Path, list[str], Path]]:
    """(results folder, command, log file) of every case and seed. ``receivers`` replaces the
    receivers of every case and adds them to the earlier run in the case's folder: a replay of
    it, so they decode the same slots (``experiments.recovery``)."""
    out = []
    for case in cases:
        options, arms = CASES[case]
        arms = arms if receivers is None else receivers
        for seed in seeds:
            cmd = [sys.executable, "-m", "jamloc.experiments.recovery", *paper_v11.COMMON]
            cmd += [*options, "--seeds", str(seed)]
            if receivers is not None:
                cmd += ["--replay", str(root / case / "recovery")]
            cmd += ["--receivers", *arms]
            out.append((root / case, cmd, root / "logs" / f"{case}_{seed}.log"))
    return out


def run(root: Path, cases, parallel: int, models: Path, seeds=SEEDS, receivers=None) -> list[int]:
    """Run every case and seed, ``parallel`` processes at a time with one thread each. Returns
    the exit codes. With ``receivers``, only those are decoded, and their rows replace or join
    those of an earlier run in ``root`` (the slots are the same)."""
    (root / "logs").mkdir(parents=True, exist_ok=True)
    for case in cases:
        (root / case).mkdir(parents=True, exist_ok=True)
        paper_v11._link_models(root / case, models)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    def one(job):
        folder, cmd, log = job
        with log.open("w", encoding="utf-8") as f:
            code = subprocess.call(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                env={**env, "JAMLOC_RESULTS_DIR": str(folder)},
            )
        with (root / "logs" / "runs.log").open("a", encoding="utf-8") as f:
            f.write(f"{log.stem} exit {code}\n")
        return code

    with ThreadPoolExecutor(parallel) as pool:
        return list(pool.map(one, commands(root, cases, seeds, receivers)))


def pool(root: Path, cases) -> None:
    """Pool the seeds of every case found under ``root`` and write its paired differences."""
    for case in cases:
        if not (root / case / "recovery").is_dir():
            continue
        options, _ = CASES[case]
        cmd = [sys.executable, "-m", "jamloc.experiments.recovery", "--channel", "C"]
        cmd += [*paper_v11._naming_options(options), "--plot-only"]
        env = {**os.environ, "JAMLOC_RESULTS_DIR": str(root / case)}
        subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
        print(f"pooled {case}")


def numbers(root: Path, cases) -> str:
    """Markdown: per case and point, the BLER (%) of every receiver, then the paired differences
    of ``PAIRS``."""
    lines = []
    for case in cases:
        folder = root / case / "recovery"
        if not folder.is_dir():
            continue
        c, pairs = paper_v11.counts(folder), paper_v11.paired(folder)
        receivers = [rx for rx in CASES[case][1] if any(k[2] == rx for k in c)]
        lines += [f"### {case}", "", "| point | " + " | ".join(receivers) + " |"]
        lines.append("| --- |" + " --- |" * len(receivers))
        points = sorted({k[:2] for k in c}, key=lambda p: (p[0], float(p[1])))
        for attack, jsr in points:
            cells = []
            for rx in receivers:
                e, n = c.get((attack, jsr, rx), (0, 0))
                cells.append("-" if n == 0 else f"0/{n}" if e == 0 else f"{100 * e / n:.3g}")
            lines.append(f"| {attack} {jsr} | " + " | ".join(cells) + " |")
        lines.append("")
        for attack, jsr in points:
            parts = []
            for rx, ref in PAIRS:
                d = paper_v11.difference(pairs, attack, jsr, rx, ref)
                if d is not None:
                    parts.append(f"{rx} - {ref} {d[0]:+.2f} ({d[1]:+.2f} to {d[2]:+.2f})")
            if parts:
                lines.append(f"- {attack} {jsr}: " + "; ".join(parts))
        lines.append("")
    return "\n".join(lines)


def _percent(errors: int, blocks: int) -> str:
    """BLER in percent with three significant digits at most, as Table III prints it."""
    if not blocks:
        return "--"
    v = 100 * errors / blocks
    return f"{v:.0f}" if v >= 99.95 else f"{v:.1f}" if v >= 10 else f"{v:.2f}"


def table(root: Path) -> str:
    """The body rows of Table III in LaTeX: the BLER (%) of every receiver of ``TABLE_COLUMNS``
    at every point of ``TABLE_ROWS``, with ``--`` where a receiver did not run. The group is
    named on its first rows (``GROUP_LINES``), and a rule separates the groups."""
    lines, last, row = [], None, 0
    for case, attack, jsr, group, label in TABLE_ROWS:
        if last is not None and group != last:
            lines.append(r"    \midrule")
        row = row + 1 if group == last else 0
        c = paper_v11.counts(root / case / "recovery")
        cells = [_percent(*c.get((attack, jsr, rx), (0, 0))) for rx in TABLE_COLUMNS]
        names = GROUP_LINES.get(group, (group,))
        name = names[row] if row < len(names) else ""
        lines.append(f"    {name} & {label} & " + " & ".join(cells) + r" \\")
        last = group
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("run", "pool", "numbers", "table"):
        s = sub.add_parser(name)
        s.add_argument("root", type=Path)
        s.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
        if name == "run":
            s.add_argument("--parallel", type=int, default=8)
            s.add_argument("--models", type=Path, default=results_dir() / "models")
            s.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
            s.add_argument("--receivers", nargs="+", help="only these, added to an earlier run")
    args = p.parse_args(argv)
    if args.command == "run":
        codes = run(
            args.root, args.cases, args.parallel, args.models, tuple(args.seeds), args.receivers
        )
        failed = sum(c != 0 for c in codes)
        print(f"{len(codes) - failed} runs done, {failed} failed")
        sys.exit(1 if failed else 0)
    if args.command == "pool":
        pool(args.root, args.cases)
    elif args.command == "table":
        print(table(args.root))
    else:
        print(numbers(args.root, args.cases))


if __name__ == "__main__":
    main()
