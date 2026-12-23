"""Paper v14: the receivers the review of v13 asked for."""

from pathlib import Path

from jamloc.experiments import paper_v14
from jamloc.experiments.recovery import JAMMERS, KNOWN, OPTIONS, RECEIVERS


def test_new_receivers():
    # the pilot weights of nomap_shrink, but no jamming power on the data
    assert RECEIVERS["nomap_pw"] == RECEIVERS["nomap_shrink"]
    assert OPTIONS["nomap_pw"] == {**OPTIONS["nomap_shrink"], "scale": 0.0}
    # shrinkage on the map of the classical block test, as for the other maps
    assert RECEIVERS["block_shrink"] == ("block_test", "soft")
    assert OPTIONS["block_shrink"] == OPTIONS["evm_shrink"]


def test_power_test_receiver():
    # the closest published receiver: no map, its own test of every resource element
    assert RECEIVERS["power_test"] == (None, "power")
    assert "power_test" in paper_v14.TABLE_COLUMNS
    for _, receivers in paper_v14.CASES.values():
        assert "power_test" in receivers
    assert ("p_r_e_shrink", "power_test") in paper_v14.PAIRS


def test_dmrs_receiver():
    # one jamming power per PRB, measured on its DMRS, with the pilot weights of nomap_shrink: it
    # differs from the proposed receiver only in where the power on the data comes from
    assert RECEIVERS["prb_dmrs"] == (None, "dmrs")
    assert OPTIONS["prb_dmrs"] == {"pilot_weights": OPTIONS["nomap_shrink"]["pilot_weights"]}
    for case, (_, receivers) in paper_v14.CASES.items():
        assert case in paper_v14.LIMITS or "prb_dmrs" in receivers
    # the table lists it next to the published receiver, before the steps of our own
    columns = paper_v14.TABLE_COLUMNS
    assert columns[:3] == ("standard", "power_test", "prb_dmrs")
    pairs = {("nomap_shrink", "prb_dmrs"), ("p_r_e_shrink", "prb_dmrs")}
    assert pairs <= set(paper_v14.PAIRS)


def test_receivers_that_know_the_jamming_power_and_the_channel():
    # The oracle map, then also its jamming power, then also the channel: one estimate fewer at
    # each step, on the same receiver
    assert RECEIVERS["true_power"] == RECEIVERS["genie"] == RECEIVERS["true_shrink"]
    assert KNOWN == {"true_power": ("jam_var",), "genie": ("jam_var", "channel")}
    for case, (_, receivers) in paper_v14.CASES.items():
        known = {"true_shrink", "true_power", "genie"}
        assert case in paper_v14.LIMITS or known <= set(receivers)
    steps = {("true_power", "true_shrink"), ("genie", "true_power"), ("p_r_e_shrink", "genie")}
    assert steps <= set(paper_v14.PAIRS)
    # the table ends with the oracle map and the receiver that knows all of it; the text gives the
    # small step in between, from the true jamming power alone
    assert paper_v14.TABLE_COLUMNS[-2:] == ("true_shrink", "genie")
    assert "true_power" not in paper_v14.TABLE_COLUMNS


def test_known_receivers_leave_the_slots_unchanged():
    from jamloc.config import SimConfig
    from jamloc.experiments import recovery
    from jamloc.link import JammedPUSCHLink, seed_everything

    def run(receivers):
        rng = seed_everything(3)
        link = JammedPUSCHLink(SimConfig())

        def scenario():
            return recovery._scenario(rng, 16, "C", "pilot", 12.0, 6.0, jam_size=8)

        return recovery.simulate_point(link, {}, scenario, receivers, 2, 100)

    _, alone = run(["true_shrink"])
    counts, both = run(["true_shrink", "true_power", "genie"])
    assert (alone["true_shrink"] == both["true_shrink"]).all()  # the same slots
    assert both["true_shrink"].any()  # a point where the oracle map still loses blocks
    assert counts["genie"][2] < counts["true_shrink"][2]


def test_limit_cases():
    # a jammer that sends the pilot sequence itself, and a noise power estimated in every slot
    spoof, receivers = paper_v14.CASES["q9_spoof"]
    assert spoof[spoof.index("--jammer") + 1] == "spoof"
    assert JAMMERS["spoof"] == {"jammer_waveform": "dmrs"}
    noise, same = paper_v14.CASES["q9_noise"]
    assert noise[noise.index("--noise-estimate") + 1] == "comb"
    assert receivers == same == paper_v14.LIMIT_ARMS
    assert {"standard", "power_test", "nomap_shrink", "p_r_e_shrink"} <= set(receivers)
    table = {row[0] for row in paper_v14.TABLE_ROWS}
    assert not table & set(paper_v14.LIMITS)


def test_limit_cases_simulate(tmp_path, monkeypatch):
    # the spoofing jammer attacks the pilots only, and neither case needs a detector's data
    from jamloc.experiments import recovery

    monkeypatch.setenv("JAMLOC_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("JAMLOC_DATA_DIR", str(tmp_path / "data"))
    small = ["--channel", "C", "--batch-size", "4", "--max-mc-iter", "1"]
    for case in paper_v14.LIMITS:
        options, _ = paper_v14.CASES[case]
        recovery.main([*small, *options, "--receivers", "standard", "nomap_shrink"])
    rows = recovery._read_rows(tmp_path / "results/recovery/recovery_C_spoof_snr8.csv")
    assert {r["attack"] for r in rows} == {"pilot", "pilot_whole_allocation"}
    rows = recovery._read_rows(tmp_path / "results/recovery/recovery_C_snr8_nest.csv")
    assert {r["noise_estimate"] for r in rows} == {"comb"}
    assert {"data", "partial"} <= {r["attack"] for r in rows}


def test_cases():
    for case, (options, receivers) in paper_v14.CASES.items():
        if case in paper_v14.LIMITS:  # quoted in the text only
            continue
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


def test_commands_can_run_some_receivers():
    ((_, cmd, _),) = paper_v14.commands(
        Path("out"), ["q9"], seeds=(0,), receivers=("true_power", "genie")
    )
    assert cmd[cmd.index("--receivers") + 1 :] == ["true_power", "genie"]
    # on the slots of the earlier run of that case, joined to its rows
    assert cmd[cmd.index("--replay") + 1] == str(Path("out") / "q9" / "recovery")
    ((_, full, _),) = paper_v14.commands(Path("out"), ["q9"], seeds=(0,))
    assert "--replay" not in full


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


def test_two_dmrs_rows():
    # with two DMRS symbols: a jammer on the pilots of both symbols or of the first only, on the
    # pilots and data, hopping, and on every pilot, each case decoding the receivers of the table
    rows = [r for r in paper_v14.TABLE_ROWS if r[3] == "QPSK, 2 DMRS"]
    labels = ["Block, pilot", "1st DMRS", "Block, both", "Hopping, both", "Every pilot"]
    assert [r[4] for r in rows] == labels
    for case, attack, jsr, *_ in rows:
        options, receivers = paper_v14.CASES[case]
        assert "--dmrs2" in options and options[:2] == paper_v14.paper_v11.QPSK
        assert attack in options[options.index("--attacks") + 1 :] and jsr == "9.0"
        assert set(paper_v14.TABLE_COLUMNS) <= set(receivers)
    first = paper_v14.CASES[rows[1][0]][0]
    assert first[first.index("--jammer") + 1] == "first_dmrs"


def test_table_names_a_group_over_two_lines(tmp_path):
    lines = [line for line in paper_v14.table(tmp_path).splitlines() if "midrule" not in line]
    rows = [i for i, r in enumerate(paper_v14.TABLE_ROWS) if r[3] == "QPSK, 2 DMRS"]
    assert [lines[i].split("&")[0].strip() for i in rows[:3]] == ["QPSK,", "2 DMRS", ""]
