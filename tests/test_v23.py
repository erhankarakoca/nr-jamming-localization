"""Paper v23: the +9 dB attacks with a jammer of any width."""

import csv

from jamloc.experiments import paper_v11, paper_v23
from jamloc.experiments.recovery import ALLOC, RECEIVERS


def _write(root, width, case, seed, attack, rx, errors, blocks):
    path = paper_v23.folder(root, width, case) / "recovery"
    path.mkdir(parents=True, exist_ok=True)
    file = path / f"recovery_C_snr8_jam{width}_seed{seed}.csv"
    new = not file.exists()
    with file.open("a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["receiver", "attack", "jsr_db", "block_errors", "blocks"])
        writer.writerow([rx, attack, "9.0", errors, blocks])


def test_widths_reach_the_whole_allocation_and_include_the_nominal_one():
    assert paper_v23.WIDTHS[0] == 2 and paper_v23.WIDTHS[-1] == ALLOC[1]
    assert 4 in paper_v23.WIDTHS  # the width of Table I, as a check
    assert all(rx in RECEIVERS for rx in paper_v23.RECEIVERS)


def test_every_width_is_one_the_detector_was_trained_on():
    import inspect

    from jamloc.link import draw_scenario

    lo, hi = inspect.signature(draw_scenario).parameters["jam_size"].default
    assert lo <= min(paper_v23.WIDTHS) and max(paper_v23.WIDTHS) <= hi


def test_commands_differ_from_table_i_only_in_the_width(tmp_path):
    jobs = paper_v23.commands(tmp_path)
    assert len(jobs) == len(paper_v23.CASES) * len(paper_v23.WIDTHS) * len(paper_v11.SEEDS)
    assert len({job[2] for job in jobs}) == len(jobs)  # one log per run
    for folder, cmd, _ in jobs:
        width = cmd[cmd.index("--jam-prb") + 1]
        assert folder.parent.name == f"jam{width}"
        assert cmd[cmd.index("--jsr-db") + 1] == "9"
        assert " ".join(paper_v11.COMMON) in " ".join(cmd)


def test_bler_pools_the_seeds_and_keeps_the_widths_apart(tmp_path):
    _write(tmp_path, 2, "q9", 0, "pilot", "standard", 3, 10)
    _write(tmp_path, 2, "q9", 1, "pilot", "standard", 5, 30)
    _write(tmp_path, 6, "q9", 0, "pilot", "standard", 9, 10)
    data = paper_v23.bler(tmp_path)
    assert data["q9", "pilot", "standard"] == {2: (8, 40), 6: (9, 10)}
    assert "| 2 | 20 |" in paper_v23.numbers(tmp_path)


def test_figure_draws_every_curve_at_every_width(tmp_path):
    for case, attack, _ in paper_v23.PANELS:
        for width in paper_v23.WIDTHS:
            for rx in paper_v23.CURVES:
                _write(tmp_path, width, case, 0, attack, rx, width, 100)
    paper_v23.main(["figure", str(tmp_path), "--out", str(tmp_path / "fig" / "width_sweep")])
    assert (tmp_path / "fig" / "width_sweep.pdf").stat().st_size > 0
