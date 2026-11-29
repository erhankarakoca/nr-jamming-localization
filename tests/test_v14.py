"""Paper v14: the receivers the review of v13 asked for."""

from pathlib import Path

from jamloc.experiments import paper_v14
from jamloc.experiments.recovery import OPTIONS, RECEIVERS


def test_new_receivers():
    # the pilot weights of nomap_shrink, but no jamming power on the data
    assert RECEIVERS["nomap_pw"] == RECEIVERS["nomap_shrink"]
    assert OPTIONS["nomap_pw"] == {**OPTIONS["nomap_shrink"], "scale": 0.0}
    # shrinkage on the map of the classical block test, as for the other maps
    assert RECEIVERS["block_shrink"] == ("block_test", "soft")
    assert OPTIONS["block_shrink"] == OPTIONS["evm_shrink"]


def test_cases():
    for options, receivers in paper_v14.CASES.values():
        assert all(rx in RECEIVERS for rx in receivers)
        # every comparison of the attribution is decoded on the same slots
        assert set(paper_v14.ATTRIBUTION) <= set(receivers)
        # every receiver of the v11 case, so the text quotes one run
        assert set(paper_v14.paper_v11.ALL) <= set(receivers)
        # the block test's nulls come from one-DMRS QPSK validation data
        qpsk = options[:2] == paper_v14.paper_v11.QPSK and "--dmrs2" not in options
        assert ("block_shrink" in receivers) == qpsk
    for rx, ref in paper_v14.PAIRS:
        assert rx in RECEIVERS and ref in RECEIVERS


def test_commands():
    ((folder, cmd, log),) = paper_v14.commands(Path("out"), ["q9_hop"], seeds=(1,))
    options, receivers = paper_v14.CASES["q9_hop"]
    assert folder == Path("out") / "q9_hop" and log.name == "q9_hop_1.log"
    assert " ".join(options) in " ".join(cmd) and "--seeds 1" in " ".join(cmd)
    assert cmd[cmd.index("--receivers") + 1 :] == list(receivers)


def test_table(tmp_path):
    # one seed file of one case: the table reads the pooled counts of every receiver
    folder = tmp_path / "q9" / "recovery"
    folder.mkdir(parents=True)
    rows = [("pilot", "standard", 47, 100), ("pilot", "p_r_e_shrink", 3, 1200)]
    rows += [("data", "nomap_shrink", 999, 1000)]
    with (folder / "recovery_C_snr8_seed0.csv").open("w", encoding="utf-8") as f:
        f.write(
            "receiver,jammer,noise_estimate,seed,attack,jsr_db,snr_db,ber,bler,block_errors,blocks\n"
        )
        for attack, rx, e, n in rows:
            f.write(f"{rx},nominal,true,0,{attack},9.0,8.0,0,{e / n},{e},{n}\n")
    out = [line for line in paper_v14.table(tmp_path).splitlines() if "midrule" not in line]
    assert len(out) == len(paper_v14.TABLE_ROWS)
    pilot = [cell.strip() for cell in out[0].split("&")]
    assert pilot[:2] == ["QPSK", "Block, pilot"]
    assert out[1].split("&")[0].strip() == ""  # the group is named once
    columns = list(paper_v14.TABLE_COLUMNS)
    assert pilot[2 + columns.index("standard")] == "47.0"
    assert pilot[2 + columns.index("p_r_e_shrink")] == "0.25"
    assert pilot[2 + columns.index("lmmse")] == "--"
    assert out[1].split("&")[2 + columns.index("nomap_shrink")].strip().startswith("99.9")
    assert out[-1].count("--") == len(columns)  # a case that did not run
    groups = {row[3] for row in paper_v14.TABLE_ROWS}
    assert paper_v14.table(tmp_path).count("midrule") == len(groups) - 1
