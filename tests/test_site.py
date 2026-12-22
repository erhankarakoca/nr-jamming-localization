"""Contracts for the cases exported to the showcase."""

import pytest


def test_case_definitions():
    from jamloc.config import SimConfig
    from jamloc.experiments.recovery import NEST_DETECTORS
    from jamloc.jammer import ATTACKS
    from jamloc.site.cases import CASES, DETECTORS

    assert len(CASES) == 13
    for name, case in CASES.items():
        assert name == case.name and case.title
        assert case.attack in ATTACKS
        assert isinstance(case.config(), SimConfig)
        assert set(case.decode_maps) <= set(case.detectors) <= set(DETECTORS)
    assert CASES["hopping"].config().jammer_hopping
    assert CASES["pulsed"].config().jammer_duty == 0.5
    assert CASES["spoof"].config().jammer_waveform == "dmrs"
    assert CASES["pilot_whole_comb"].config().noise_estimate == "comb"
    assert set(CASES["pilot_whole_comb"].detectors) == set(NEST_DETECTORS)
    aided = CASES["aided_flip"]
    assert aided.attack == "pilot" and aided.jam == aided.alloc == (6, 12)
    assert (aided.channel, aided.snr_db, aided.jsr_db, aided.noise_estimate) == ("C", 15, 9, "true")


@pytest.fixture(scope="module")
def tiny_models(tmp_path_factory):
    from jamloc.dataset import generate
    from jamloc.train import train

    root = tmp_path_factory.mktemp("site")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("JAMLOC_DATA_DIR", str(root / "data"))
        patch.setenv("JAMLOC_RESULTS_DIR", str(root / "results"))
        generate("train", num_slots=32, batch_size=16)
        generate("val", num_slots=32, batch_size=16)
        for variant in ("fused", "no_residual", "power"):
            train(variant, epochs=1, batch_size=16)
        yield root


def test_same_received_grid_and_selection(tiny_models, monkeypatch):
    from dataclasses import replace

    import torch

    from jamloc.receiver import PUSCHReceiverChain
    from jamloc.recovery import MapAwareReceiver
    from jamloc.site.cases import CASES
    from jamloc.site.export import payload, simulate_case

    grids = []

    def record(method):
        def call(self, y, *args, **kwargs):
            grids.append(y.data_ptr())
            return method(self, y, *args, **kwargs)

        return call

    for cls in (PUSCHReceiverChain, MapAwareReceiver):
        monkeypatch.setattr(cls, "call", record(cls.call))
    run = simulate_case(replace(CASES["pilot"], batch_size=4, levels=()))
    assert len(grids) == 5 and set(grids) == {run.batch.y_alloc.data_ptr()}
    assert run.batch.y_alloc.device.type == "cpu"
    labels = run.batch.labels
    scores, flags = run.maps["fused"]
    assert torch.equal(flags, scores > run.thresholds["fused"]["value"])
    rates = (labels & flags).sum((1, 2)) / labels.sum((1, 2))
    median = torch.quantile(rates, 0.5)
    assert run.selection["slot"] == int((rates - median).abs().argmin())
    assert run.selection["batch_median"] == float(median)
    document = payload(run)
    channel = document["channel"]
    assert channel["dmrs_symbol"] == 2 and channel["num_sc"] == 144
    assert channel["pilot_sc"] == list(range(0, 144, 2))
    assert channel["pilot_jammed"] == [48 <= sc < 96 for sc in channel["pilot_sc"]]
    assert channel["ls"] == document["pilots"]["ls"]
    assert channel["fit"] == document["pilots"]["projection"]
    assert channel["residual_prb"] == document["prb"]["r_b"]
    assert channel["threshold_prb"] == document["prb"]["threshold"]
    for source in ("true", "standard", "map"):
        assert len(channel[source]) == 144 and all(len(row) == 2 for row in channel[source])
    counts = document["metadata"]["batch_crc"]
    assert counts.keys() == document["receivers"].keys() == run.receivers.keys()
    for name, rx in run.receivers.items():
        outcomes = rx["tb_crc"].flatten().tolist()
        assert counts[name] == {"slots": run.case.batch_size, "failures": outcomes.count(False)}
        assert document["receivers"][name]["crc"] == bool(outcomes[run.selection["slot"]])


def test_flip_selection():
    import torch

    from jamloc.site.cases import CASES
    from jamloc.site.export import _select

    truth = torch.ones((4, 1, 1), dtype=torch.bool)
    standard = torch.tensor([True, False, False, False])
    protected = torch.tensor([True, False, True, True])
    crc = {"standard": standard, "fused_soft": protected}
    choice = _select(CASES["partial_flip"], truth, truth, crc)
    assert choice["slot"] == 2
    assert choice["flip_count"] == 2 and choice["flip_frequency"] == 0.5
    with pytest.raises(ValueError, match="no CRC flip"):
        _select(CASES["partial_flip"], truth, truth, {**crc, "fused_soft": standard})


def test_aided_flip_selects_first_soft_crc_recovered_by_passes():
    import torch

    from jamloc.site.cases import CASES
    from jamloc.site.export import _select

    truth = torch.ones((4, 1, 1), dtype=torch.bool)
    plain = torch.tensor([False, True, False, False])
    aided = torch.tensor([False, True, True, True])
    choice = _select(
        CASES["aided_flip"], truth, truth, {"fused_soft": plain, "fused_soft_da": aided}
    )
    assert choice["rule"] == "first_aided_crc_flip"
    assert choice["slot"] == 2
    assert choice["flip_count"] == 2 and choice["flip_frequency"] == 0.5
    assert choice["seed"] == CASES["aided_flip"].seed


def test_aided_payload_records_passes(tiny_models, monkeypatch):
    from dataclasses import replace

    from jamloc.site import export as exporter
    from jamloc.site.cases import CASES

    definition = replace(CASES["aided_flip"], batch_size=16)
    tried = []
    select = exporter._select

    def without_first_flip(case, truth, flags, crc):
        tried.append(case.seed)
        if case.seed == definition.seed:
            # Suppress qualifying slots in the initial batch to exercise the next-seed path.
            crc = {**crc, "fused_soft_da": crc["fused_soft"]}
        return select(case, truth, flags, crc)

    monkeypatch.setattr(exporter, "_select", without_first_flip)
    run = exporter.simulate_case(definition)
    case = exporter.payload(run)
    selection = case["metadata"]["selection"]
    assert len(tried) >= 2 and tried == list(range(definition.seed, tried[-1] + 1))
    assert selection["seed"] == case["metadata"]["seed"] == tried[-1]
    assert case["channel"]["pilot_jammed"] == [True] * 72
    assert 2 <= len(case["passes"]) <= 4
    assert case["passes"][0]["h"] == case["channel"]["map"]
    assert case["passes"][0]["x_hat"] == case["receivers"]["fused_soft"]["x_hat"]
    assert case["passes"][0]["crc"] is case["receivers"]["fused_soft"]["crc"] is False
    assert case["receivers"]["fused_soft_da"]["crc"] is True
    assert any(step["crc"] for step in case["passes"][1:])
    for index, step in enumerate(case["passes"]):
        assert len(step["h"]) == 144 and all(len(row) == 2 for row in step["h"])
        assert len(case["x_hat"][step["x_hat"]]) == len(case["abs_llr"][step["abs_llr"]]) == 1872
        assert ("certainty" in step) is (index > 0)
        if index:
            grid = step["certainty"]
            assert len(grid) == 12 and all(len(row) == 14 and row[2] is None for row in grid)
            values = [v for row in grid for v in row if v is not None]
            assert len(values) == 12 * 13 and all(0 <= v <= 1 for v in values) and max(values) > 0.5


def test_pilot_whole_comb_selects_first_true_soft_failure():
    import torch

    from jamloc.site.cases import CASES
    from jamloc.site.export import _select

    case = CASES["pilot_whole_comb"]
    truth = torch.ones((4, 1, 1), dtype=torch.bool)
    passes = torch.ones(4, dtype=torch.bool)
    crc = {"standard": ~passes, "fused_soft": passes, "true_soft": passes.clone()}
    crc["true_soft"][[1, 3]] = False
    selection = _select(case, truth, truth, crc)
    assert selection["rule"] == "first_true_soft_failure"
    assert selection["slot"] == 1
    assert selection["failure_count"] == 2 and selection["failure_frequency"] == 0.5
    with pytest.raises(ValueError, match="no true_soft CRC failure"):
        _select(case, truth, truth, {**crc, "true_soft": passes})


def test_partial_export_keeps_other_cases(tmp_path):
    import json

    from jamloc.site.export import _merged_entries

    (tmp_path / "pilot.json").write_text("{}", encoding="utf-8")
    old = [
        {"name": "pilot", "title": "old", "file": "pilot.json"},
        {"name": "benign", "title": "old", "file": "benign.json"},  # its file is gone
        {"name": "retired", "title": "old", "file": "pilot.json"},  # no longer registered
    ]
    (tmp_path / "manifest.json").write_text(json.dumps({"cases": old}), encoding="utf-8")
    fresh = [{"name": "data", "title": "new", "file": "data.json"}]
    assert [e["name"] for e in _merged_entries(tmp_path, fresh)] == ["pilot", "data"]


@pytest.mark.parametrize("dirty", [False, True])
def test_cli_payload_and_manifest(tiny_models, monkeypatch, dirty):
    import json
    from dataclasses import replace

    import numpy as np

    from jamloc.site import export as exporter
    from jamloc.site.__main__ import main
    from jamloc.site.cases import CASES

    def git_output(args, *, cwd, **kwargs):
        assert cwd == exporter.REPO_ROOT
        if "rev-parse" in args:
            return "example-commit\n"
        assert {"status", "--porcelain", "--untracked-files=no"} <= set(args)
        return " M site/index.html\n" if dirty else ""

    monkeypatch.setattr(exporter.subprocess, "check_output", git_output)
    monkeypatch.setitem(CASES, "benign", replace(CASES["benign"], batch_size=2))
    main(["export", "--cases", "benign"])
    folder = tiny_models / "results" / "site" / "data"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    (entry,) = manifest["cases"]
    path = folder / entry["file"]
    assert entry["name"] == "benign" and entry["title"] == CASES["benign"].title
    assert entry["size_bytes"] == path.stat().st_size < 250_000
    case = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == case["schema_version"] == 2
    meta = case["metadata"]
    assert manifest["git_commit"] == meta["git_commit"] and manifest["created_at"]
    assert manifest["git_commit"] == "example-commit"
    assert manifest["git_dirty"] is meta["git_dirty"] is dirty
    assert meta["selection"]["slot"] == 0 and meta["selection"]["hit_rate"] is None
    assert np.shape(case["grids"]["truth"]) == (24, 14)
    assert case["grids"]["residual_db"][6][0] is None
    assert case["grids"]["evm_db"][6][2] is None
    assert len(case["prb"]["r_b"]) == len(case["prb"]["threshold"]) == 12
    assert np.shape(case["pilots"]["ls"]) == np.shape(case["pilots"]["projection"]) == (72, 2)
    assert set(case["detectors"]) == set(CASES["benign"].detectors)
    for layer in case["detectors"].values():
        for key in ("scores", "decisions", "unscored"):
            assert np.shape(layer[key]) == (24, 14)
    evm = case["detectors"]["evm_threshold"]
    assert evm["scores"][6][2] is None and evm["unscored"][6][2] == 1
    assert evm["unscored"][6][0] == 0
    assert set(case["receivers"]) == {
        "standard",
        "fused_soft",
        "fused_hard",
        "true_soft",
        "true_prb_soft",
    }
    assert meta["batch_crc"].keys() == case["receivers"].keys()
    assert np.shape(meta["qpsk"]) == (4, 2) and len(case["sent"]) == 1872
    for name, rx in case["receivers"].items():
        assert np.shape(case["x_hat"][rx["x_hat"]]) == (1872, 2)
        assert len(case["abs_llr"][rx["abs_llr"]]) == 1872
        raw, decoded = case["bits"][rx["raw"]], case["bits"][rx["decoded"]]
        assert len(raw) == len(decoded) == 1872 and not set(raw + decoded) - set("0123")
        # The raw symbols agree with the quadrant of the equalized point (QPSK sign decisions)
        points = np.asarray(case["x_hat"][rx["x_hat"]], float)
        qpsk = np.sign(np.asarray(meta["qpsk"], float))
        quadrant = [qpsk[int(d)] for d in raw]
        agree = np.mean(np.all(np.sign(points) == quadrant, axis=1))
        assert agree > 0.99
        if rx["crc"]:
            assert decoded == case["sent"]
        assert isinstance(rx["crc"], bool)
        counts = meta["batch_crc"][name]
        assert counts["slots"] == meta["batch_size"] == 2
        assert 0 <= counts["failures"] <= counts["slots"]
        if rx["crc"]:
            assert counts["failures"] < counts["slots"]
        else:
            assert counts["failures"] > 0


def test_sweep_repeats_channel_and_noise(tiny_models):
    from dataclasses import replace

    import numpy as np

    from jamloc.site.cases import CASES
    from jamloc.site.export import payload, simulate_case

    case = payload(simulate_case(replace(CASES["jsr_sweep"], batch_size=2)))
    benign = np.asarray(case["benign"]["pilots"]["ls"])
    clean = np.asarray(case["pilots"]["subcarrier"]) // 12 + 6
    clean = (clean < 10) | (clean > 13)
    frames = case["sweep"]
    assert [f["jsr_db"] for f in frames] == list(range(-15, 10, 3))
    for f in frames:
        ls = np.asarray(f["pilots"]["ls"])
        assert np.array_equal(ls[clean], benign[clean])
        assert len(f["pilots"]["residual_power"]) == 72 and len(f["r_b"]) == 12
    # With the same jammer draw the excess complex amplitude scales as sqrt(power).
    lo, hi = (np.asarray(f["pilots"]["ls"]) for f in (frames[0], frames[-1]))
    np.testing.assert_allclose(hi - benign, (lo - benign) * 10 ** (24 / 20), atol=0.02)


def test_levels_replay_the_slot_at_each_power(tiny_models):
    from dataclasses import replace

    import numpy as np

    from jamloc.site.cases import CASES
    from jamloc.site.export import payload, simulate_case

    case = replace(CASES["partial"], batch_size=2, levels=(None, -9, 3))
    document = payload(simulate_case(case))
    off, weak, own = document["levels"]
    assert own == {"jsr_db": 3} and off["jsr_db"] is None and weak["jsr_db"] == -9
    truth = np.asarray(document["grids"]["truth"], bool)
    assert truth.any() and not np.asarray(off["grids"]["truth"]).any()
    assert weak["grids"]["truth"] == document["grids"]["truth"]
    power = np.asarray(document["grids"]["power_db"], float)
    for level in (off, weak):
        # The same draws: cells the jammer leaves alone receive the same samples at every power
        level_power = np.asarray(level["grids"]["power_db"], float)
        np.testing.assert_array_equal(level_power[~truth], power[~truth])
        assert (level_power[truth] < power[truth]).all()
        assert level["detectors"].keys() == document["detectors"].keys()
        assert level["batch_crc"].keys() == level["receivers"].keys()
        assert level["receivers"].keys() == document["receivers"].keys()
        assert level["sent"] == document["sent"]  # the same data at every power
        for name, rx in level["receivers"].items():
            assert np.shape(level["x_hat"][rx["x_hat"]]) == (1872, 2)
            assert len(level["abs_llr"][rx["abs_llr"]]) == 1872
            if rx["crc"]:
                assert level["bits"][rx["decoded"]] == level["sent"]
            assert level["batch_crc"][name]["slots"] == 2


def test_median_tie_uses_first_slot():
    import torch

    from jamloc.site.cases import CASES
    from jamloc.site.export import _select

    truth = torch.ones((2, 1, 3), dtype=torch.bool)
    flags = torch.tensor([[[True, False, False]], [[True, True, False]]])
    choice = _select(CASES["pilot"], truth, flags, {})
    assert choice["batch_median"] == 0.5 and choice["slot"] == 0


def test_fig3_reports_original_benign_fade(tiny_models):
    from jamloc.site.cases import CASES
    from jamloc.site.export import payload, simulate_case

    case = payload(simulate_case(CASES["fig3"]))
    selection = case["metadata"]["selection"]
    assert selection["slot"] == 0 and selection["rule"] == "paper_realization"
    assert selection["block_min_relative_db"] >= -3
    assert case["benign"]["pilots"]["ls"][:24] == case["pilots"]["ls"][:24]
    assert case["benign"]["r_b"] != case["prb"]["r_b"]


def _write_case_data(data):
    import json
    from dataclasses import asdict

    from jamloc.site.cases import CASES

    data.mkdir(parents=True)
    entries = []
    for case in CASES.values():
        cfg = case.config()
        grid = [[0] * cfg.num_symbols] * cfg.num_prb
        width = case.alloc[1]
        num_points = width * 12 * (cfg.num_symbols - 1)
        receivers = {
            "standard",
            "fused_hard",
            "true_soft",
            "true_prb_soft",
            *(f"{name}_soft" for name in case.decode_maps),
        }
        if case.name == "aided_flip":
            receivers.add("fused_soft_da")
        pilots = {
            "subcarrier": list(range(0, width * 12, 2)),
            "residual_power": [0] * (width * 6),
            "ls": [[0, 0]] * (width * 6),
            "projection": [[0, 0]] * (width * 6),
        }
        document = {
            "schema_version": 2,
            "metadata": {
                **asdict(case),
                "config": asdict(cfg),
                "selection": {
                    "rule": case.selection_rule,
                    "hit_rate": 0,
                    "batch_median": 0,
                    "slot": 0,
                    "flip_count": 1,
                    "flip_frequency": 1 / 64,
                    "seed": case.seed,
                    "failure_count": 1,
                },
                "thresholds": {
                    name: {
                        "split": "val",
                        "training_data": "train",
                        "false_alarm_rate": 0.01,
                        "value": 0.5,
                    }
                    for name in case.detectors
                },
                "batch_crc": {name: {"slots": 64, "failures": 1} for name in receivers},
                "noise_variance": 0.04,
                "true_noise_variance": 0.03,
            },
            "grids": {
                key: grid for key in ("allocation", "truth", "power_db", "residual_db", "evm_db")
            },
            "detectors": {
                name: {key: grid for key in ("scores", "decisions", "unscored")}
                for name in case.detectors
            },
            "prb": {"r_b": [0] * width, "threshold": [1] * width},
            "pilots": pilots,
            "receivers": {
                name: {
                    "crc": True,
                    "x_hat": "shared",
                    "abs_llr": "shared",
                    "raw": "shared",
                    "decoded": "shared",
                }
                for name in receivers
            },
            "x_hat": {"shared": [[0, 0]] * num_points},
            "abs_llr": {"shared": [0] * num_points},
            "sent": "0" * num_points,
            "bits": {"shared": "0" * num_points},
        }
        document["metadata"]["qpsk"] = [[0.7, 0.7], [0.7, -0.7], [-0.7, 0.7], [-0.7, -0.7]]
        if case.levels:
            frame = {key: document[key] for key in ("grids", "detectors", "receivers")}
            frame.update(
                x_hat=document["x_hat"],
                abs_llr=document["abs_llr"],
                sent=document["sent"],
                bits=document["bits"],
                batch_crc=document["metadata"]["batch_crc"],
            )
            document["levels"] = [
                {"jsr_db": db} if db == case.jsr_db else {"jsr_db": db, **frame}
                for db in case.levels
            ]
        if case.name in ("fig3", "jsr_sweep"):
            document["benign"] = {"jsr_db": None, "pilots": pilots, "r_b": [0] * width}
        if case.name == "jsr_sweep":
            document["sweep"] = [
                {"jsr_db": db, "pilots": pilots, "r_b": [0] * width} for db in range(-15, 10, 3)
            ]
        if case.name in ("pilot", "partial_flip", "aided_flip"):
            document["channel"] = {
                "dmrs_symbol": cfg.dmrs_symbol,
                "num_sc": width * 12,
                "pilot_sc": pilots["subcarrier"],
                "pilot_jammed": [False] * (width * 6),
                "ls": pilots["ls"],
                "fit": pilots["projection"],
                **{name: [[0, 0]] * (width * 12) for name in ("true", "standard", "map")},
                "residual_prb": [0] * width,
                "threshold_prb": [1] * width,
            }
        if case.name == "aided_flip":
            document["passes"] = [
                {
                    "h": document["channel"]["map"],
                    "x_hat": "shared",
                    "abs_llr": "shared",
                    "crc": crc,
                    **({"certainty": [[0.5] * cfg.num_symbols] * width} if crc else {}),
                }
                for crc in (False, True)
            ]
        path = data / f"{case.name}.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        entries.append({"name": case.name, "title": case.title, "file": path.name})
    (data / "manifest.json").write_text(
        json.dumps({"schema_version": 2, "cases": entries}), encoding="utf-8"
    )
    _write_demo_data(data)


def _write_demo_data(data):
    import json

    from jamloc.site.demo import RECEIVERS

    folder = data / "demo"
    folder.mkdir(parents=True)
    grid = [[None] * 14 for _ in range(12)]
    receiver = {
        "crc": True,
        "assumed_db": grid,
        "flagged": None,
        "weight": [1] * 12,
        "h": [[0, 0]] * 144,
        "confidence": grid,
        "wrong": grid,
        "misled": grid,
    }
    slot = {
        "jammed": [[0] * 14] * 12,
        "jamming_db": grid,
        "channel": {
            "true": [[0, 0]] * 144,
            "pilot_sc": list(range(0, 144, 2)),
            "ls": [[0, 0]] * 72,
        },
        "receivers": dict.fromkeys(RECEIVERS, receiver),
    }
    meta = {
        "alloc": [6, 12],
        "num_symbols": 14,
        "dmrs_symbols": [2],
        "snr_db": 8,
        "jsr_db": 9,
        "paper_bler": dict.fromkeys(RECEIVERS, 1.0),
    }
    document = {"schema_version": 1, "metadata": meta, "slots": [slot]}
    (folder / "q_block_pilot.json").write_text(json.dumps(document), encoding="utf-8")
    entry = {"name": "q_block_pilot", "jammer": "Block", "modulation": "QPSK"}
    manifest = {
        "schema_version": 1,
        "receivers": list(RECEIVERS),
        "scenarios": [{**entry, "file": "q_block_pilot.json"}],
    }
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    _write_stream_data(data)


def _write_stream_data(data):
    import json

    grid = [[None] * 14 for _ in range(12)]
    slot = {
        "jamming_db": grid,
        "assumed_db": grid,
        "crc": {"standard": False, "nomap_shrink": True},
    }
    meta = {
        "alloc": [6, 12],
        "num_symbols": 14,
        "dmrs_symbols": [2],
        "snr_db": 8,
        "jsr_db": 9,
        "paper_bler": {"standard": 57.3, "nomap_shrink": 2.12},
    }
    document = {"schema_version": 1, "metadata": meta, "slots": [slot, slot]}
    (data / "stream.json").write_text(json.dumps(document), encoding="utf-8")


def _write_assets(root):
    """A page with a stylesheet, a module script, a pinned CDN script and modules that import each other."""
    js = root / "assets" / "js"
    js.mkdir(parents=True)
    (root / "assets" / "style.css").write_text("body { margin: 0; }\n", encoding="utf-8")
    (js / "a.js").write_text(
        'import { b } from "./b.js";\nimport {\n  c,\n} from "./c.js";\nimport "./d.js";\n',
        encoding="utf-8",
    )
    for name in ("b", "c", "d"):
        (js / f"{name}.js").write_text(f"export const {name} = 1;\n", encoding="utf-8")
    (root / "index.html").write_text(
        '<link rel="stylesheet" href="assets/style.css">\n'
        '<script type="module" src="assets/js/a.js"></script>\n'
        '<script defer src="https://cdn.example/x.js"></script>\n'
        '<a href="results.html">results</a>\n',
        encoding="utf-8",
    )


def test_version_assets_stamps_pages_and_imports(tmp_path):
    from jamloc.site.build import version_assets

    _write_assets(tmp_path)
    version = version_assets(tmp_path)
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    module = (tmp_path / "assets" / "js" / "a.js").read_text(encoding="utf-8")
    assert f'href="assets/style.css?v={version}"' in page
    assert f'src="assets/js/a.js?v={version}"' in page
    assert 'src="https://cdn.example/x.js"' in page and 'href="results.html"' in page
    assert f'from "./b.js?v={version}"' in module
    assert f'from "./c.js?v={version}"' in module
    assert f'import "./d.js?v={version}"' in module


def test_version_assets_follows_the_content(tmp_path):
    from jamloc.site.build import version_assets

    roots = [tmp_path / name for name in ("first", "second", "third")]
    for root in roots:
        _write_assets(root)
    (roots[2] / "assets" / "style.css").write_text("body { margin: 1px; }\n", encoding="utf-8")
    first, second, third = (version_assets(root) for root in roots)
    assert first == second
    assert third != first


def test_check_build_requires_page_cases(tmp_path):
    import json

    from jamloc.site.build import check_build

    data = tmp_path / "data"
    _write_case_data(data)
    (data / "results.json").write_text("{}", encoding="utf-8")
    path = data / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["cases"] = [entry for entry in manifest["cases"] if entry["name"] == "pilot"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(
        ValueError, match=r"manifest\.json.*aided_flip.*hopping.*jsr_sweep.*partial_flip"
    ):
        check_build(tmp_path)


@pytest.mark.parametrize(
    "name, keys",
    [
        ("pilot", ("schema_version",)),
        ("pilot", ("grids", "residual_db")),
        ("partial_flip", ("metadata", "selection", "flip_count")),
        ("pilot_whole_comb", ("metadata", "thresholds", "fused", "value")),
        ("hopping", ("detectors", "fused_atk", "decisions")),
        ("hopping", ("metadata", "batch_crc", "fused_atk_soft")),
        ("pilot", ("x_hat", "shared")),
        ("jsr_sweep", ("sweep", 0, "pilots", "residual_power")),
        ("pilot", ("channel", "fit", 0)),
        ("partial_flip", ("channel", "standard", 0, 1)),
        ("aided_flip", ("passes", 0, "x_hat")),
        ("aided_flip", ("passes", 0, "h", 0)),
        ("aided_flip", ("passes", 1, "certainty")),
        ("data", ("levels",)),
        ("partial", ("levels", 1, "batch_crc")),
        ("hopping", ("levels", 2, "detectors", "fused_atk")),
        ("spoof", ("levels", 0, "receivers", "fused_atk2_soft")),
        ("data", ("sent",)),
        ("pilot", ("receivers", "standard", "decoded")),
        ("partial", ("levels", 2, "bits")),
        ("hopping", ("metadata", "qpsk")),
    ],
)
def test_check_build_requires_case_fields(tmp_path, name, keys):
    import json
    import re

    from jamloc.site.build import check_build

    data = tmp_path / "data"
    _write_case_data(data)
    (data / "results.json").write_text("{}", encoding="utf-8")
    path = data / f"{name}.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    parent = document
    for key in keys[:-1]:
        parent = parent[key]
    del parent[keys[-1]]
    path.write_text(json.dumps(document), encoding="utf-8")
    field = next(key for key in reversed(keys) if isinstance(key, str))
    with pytest.raises(ValueError, match=rf"{name}\.json.*{re.escape(field)}"):
        check_build(tmp_path)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda levels: levels.pop(3), "expected the jammer powers"),
        (lambda levels: levels[0]["grids"].update(truth=[[1] * 14] * 24), "switched-off jammer"),
        (lambda levels: levels[7].update(grids={}), "own power refers"),
    ],
)
def test_check_build_checks_levels(tmp_path, change, message):
    import json

    from jamloc.site.build import check_build

    data = tmp_path / "data"
    _write_case_data(data)
    (data / "results.json").write_text("{}", encoding="utf-8")
    path = data / "partial.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["levels"][7] == {"jsr_db": 3}
    change(document["levels"])
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"partial\.json.*{message}"):
        check_build(tmp_path)


def test_check_build_rejects_nested_channel_residual(tmp_path):
    import json

    from jamloc.site.build import check_build

    data = tmp_path / "data"
    _write_case_data(data)
    (data / "results.json").write_text("{}", encoding="utf-8")
    path = data / "pilot.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["channel"]["residual_prb"][0] = [0]
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=r"pilot\.json.*channel.residual_prb"):
        check_build(tmp_path)


def test_build_showcase(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    from jamloc.site.__main__ import main
    from jamloc.site.build import PLOTLY_URL, build_site, check_build

    results = tmp_path / "results"
    papers = tmp_path / "paper-results"
    monkeypatch.setenv("JAMLOC_RESULTS_DIR", str(results))
    data = results / "site" / "data"
    _write_case_data(data)

    inputs = {
        "eval/test_pd_vs_jsr.csv": (
            "detector,attack,channel,jsr_db,cells,num_cells,pd_mean,pd_std,n_seeds\n"
            "fused,pilot,both,-15,scheduled,18,0.5,0.1,3\n"
            "fused,pilot,both,-15,all,20,0.6,0.1,3\n"
            "fused,pilot,C,-15,scheduled,8,0.4,0.1,3\n"
        ),
        "margin/margin_vs_snr_ci.csv": (
            "snr_db,channel,detector,slot_fa_target,margin_db,boot_draws,margin_lo_db,"
            "margin_hi_db,point_any_attack_censored\n"
            "5,C,fused,0.001,-7.9,1000,-inf,-5.7,True\n"
        ),
        "intervals/test_matched_by_attack_f1_ci.csv": (
            "detector,attack,seed,n_seeds,f1,f1_lo,f1_hi,fa_scored,fa_scored_lo,fa_scored_hi,"
            "jsr_db,pd,pd_lo,pd_hi\n"
            "fused,pilot,mean,3,0.77,0.75,0.79,0.01,0.009,0.011,-15,0.65,0.62,0.67\n"
        ),
        "intervals/test_matched_by_attack_paired.csv": (
            "first,second,metric,attack,jsr_db,seed,n_seeds,delta,delta_lo,delta_hi\n"
            "fused,no_residual,f1,all,,mean,3,0.005,0.004,0.007\n"
        ),
        "dmrs_count/detection.csv": (
            "dmrs_count,detector,seed,threshold,f1_pilot,pd_pilot_m15,f1_data,pd_data_m15,"
            "f1_partial,f1_all,fa\n"
            "2,fused,0,0.7,0.8,0.6,0.9,0.7,0.9,0.9,0.01\n"
            "2,fused,1,0.7,0.9,0.8,0.9,0.7,0.9,0.9,0.01\n"
            "2,block_test,,30,0.6,0.3,0.9,0.4,0.8,0.8,0.01\n"
        ),
        "receiver_study/recovery/recovery_C.csv": (
            "receiver,jammer,noise_estimate,seed,attack,jsr_db,snr_db,ber,bler,block_errors,blocks\n"
            + "".join(
                f"{rx},nominal,true,{seed},pilot_whole_allocation,{jsr},15.0,0,0,{e},10\n"
                for rx, e in (("p_r_e_soft", 4), ("p_r_e_soft_da", 2), ("lmmse_da", 3))
                for jsr in (3.0, 9.0)
                for seed in (0, 1)
            )
        ),
        "receiver_study/recovery/recovery_C_paired.csv": (
            "first,second,attack,jsr_db,slots,only_first,only_second,"
            "bler_first,bler_second,delta,delta_lo,delta_hi\n"
            "p_r_e_soft,p_r_e_soft_da,pilot_whole_allocation,9,20,4,0,0.4,0.2,0.2,0.1,0.3\n"
        ),
        "width_sweep/width_bler_C.csv": (
            "jam_prb,cover,attack,jsr_db,receiver,block_errors,blocks,bler,bler_lo,bler_hi\n"
            "4,0.333,partial,3.0,standard,50,100,0.5,0.4,0.6\n"
            "4,0.333,partial,3.0,p_r_e_soft,0,4800,0,0,0.001\n"
            "8,0.667,partial,3.0,p_r_e_soft,90,100,0.9,0.8,0.95\n"
            "8,0.667,partial,3.0,fused_hard,1,10,0.1,0,0.4\n"
        ),
        "width_sweep/width_detection.csv": (
            "attack,jsr_db,group,value,pd,pd_std,seeds,num_cells,num_slots\n"
            "pilot,-9.0,width,2.0,0.76,0.02,3,113,81\n"
            "pilot,-9.0,cover,0.25,0.82,0.01,3,737,274\n"
        ),
        "recovery_pr9/recovery_C.csv": (
            "receiver,jammer,seed,attack,jsr_db,snr_db,ber,bler,block_errors,blocks\n"
            "standard,nominal,0,pilot,-15,15,0,0.2,2,10\n"
            "standard,nominal,1,pilot,-15,15,0,0.05,1,20\n"
            "standard,nominal,2,pilot,-15,15,0,0.1,3,30\n"
            "true_soft,nominal,0,pilot,9,15,0,0.1,1,10\n"
            "lmmse,nominal,0,none,nan,15,0,0,0,10\n"
            "lmmse,nominal,1,none,nan,15,0,0,0,20\n"
            "standard,nominal,3,pilot,-15,15,0,0.1,1,10\n"
            "standard,nominal,0,pilot,12,15,0,0.1,1,10\n"
            "standard,nominal,0,pilot,-15,8,0,0.1,1,10\n"
            "standard,hopping,0,pilot,-15,15,0,0.1,1,10\n"
            "fused_hard,nominal,0,pilot,9,15,0,0.1,1,10\n"
        ),
        "dmrs_count/recovery.csv": (
            "dmrs_count,jammer_dmrs,seed,channel,snr_db,ue_prbs,jammed_prbs,attack,jsr_db,"
            "receiver,block_errors,blocks,bler\n"
            "2,first,0,C,15.0,12,4,pilot,9,standard,3,10,0.3\n"
            "2,first,1,C,15.0,12,4,pilot,9,standard,1,10,0.1\n"
            "2,first,1,C,15.0,12,4,pilot,3,standard,9,10,0.9\n"
        ),
    }
    unselected = {}
    for suffix, jammer in (("", "nominal"), ("_pulsed", "pulsed"), ("_hopping", "hopping")):
        base = f"recovery/recovery_C{suffix}"
        stem = base if jammer == "nominal" else f"{base}_replay"
        inputs[f"{stem}.csv"] = (
            "receiver,jammer,noise_estimate,seed,attack,jsr_db,snr_db,ber,bler,block_errors,blocks\n"
            f"standard,{jammer},true,0,data,9,15,0,0.8,8,10\n"
            f"standard,{jammer},true,1,data,9,15,0,0.1,1,20\n"
            f"standard,{jammer},true,1,data,6,15,0,0,0,10\n"
        )
        inputs[f"{stem}_paired.csv"] = (
            "first,second,attack,jsr_db,slots,only_first,only_second,"
            "bler_first,bler_second,delta,delta_lo,delta_hi\n"
            "standard,p_r_e_soft,data,9,10,8,1,0.8,0.1,0.7,0.5,0.8\n"
        )
        if jammer == "pulsed":  # Both complete runs exist, with different estimates.
            unselected[f"{base}.csv"] = inputs[f"{stem}.csv"].replace("0.8,8,10", "0.2,2,10")
            unselected[f"{base}_paired.csv"] = inputs[f"{stem}_paired.csv"].replace(
                ",9,10,", ",9,99,"
            )
        if jammer == "nominal":  # An incomplete replay cannot override a complete original.
            unselected[f"{base}_replay_paired.csv"] = inputs[f"{stem}_paired.csv"].replace(
                ",9,10,", ",9,99,"
            )
    for name, contents in (inputs | unselected).items():
        path = papers / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            f.write(contents)

    main(["build", "--results-from", str(papers)])
    build = results / "site" / "build"
    assert {p.name for p in build.glob("*.html")} == {
        "index.html",
        "walkthrough.html",
        "explore.html",
        "constellations.html",
        "animations.html",
        "results.html",
    }
    assert (build / ".nojekyll").is_file()
    content = json.loads((build / "data" / "results.json").read_text(encoding="utf-8"))
    pd = content["pd"]["rows"]
    assert len(pd) == 1 and pd[0]["pd_mean"] == 0.5 and pd[0]["num_cells"] == 18
    (margin,) = content["margin"]["rows"]
    assert margin["margin_lo_db"] is None and margin["point_any_attack_censored"] is True
    recovery = content["recovery"]
    assert {r["jammer"] for r in recovery["rows"]} == {"nominal", "pulsed", "hopping"}
    assert all(r["bler"] == 9 / 30 and r["blocks"] == 30 for r in recovery["rows"])
    assert len(recovery["paired"]) == 3 and all(r["slots"] == 10 for r in recovery["paired"])
    curves = {
        (r["attack"], r["jsr_db"], r["receiver"]): (r["block_errors"], r["blocks"], r["bler"])
        for r in content["recovery_curves"]["rows"]
    }
    assert curves == {
        ("pilot", -15, "standard"): (6, 60, 0.1),
        ("pilot", 9, "true_soft"): (1, 10, 0.1),
        ("none", None, "lmmse"): (0, 30, 0),
    }
    assert content["matched"]["rows"][0]["f1"] == 0.77
    assert content["matched"]["paired"][0]["jsr_db"] is None
    dmrs = {(r["dmrs_count"], r["detector"]): r for r in content["dmrs"]["rows"]}
    assert dmrs[2, "fused"]["n_seeds"] == 2
    assert dmrs[2, "fused"]["pd_pilot_m15"] == pytest.approx(0.7)
    assert dmrs[2, "block_test"]["n_seeds"] == 1
    aided = {(r["jsr_db"], r["receiver"]): r for r in content["data_aided"]["rows"]}
    row = aided[9.0, "p_r_e_soft_da"]
    assert row["blocks"] == 20 and row["bler"] == 0.2
    assert "from 40.0% to 20.0% at +9 dB" in content["data_aided"]["summary"]
    width = {(r["jam_prb"], r["receiver"]): r["bler"] for r in content["width_sweep"]["rows"]}
    assert width == {(4, "standard"): 0.5, (4, "p_r_e_soft"): 0, (8, "p_r_e_soft"): 0.9}
    (by_width,) = content["width_sweep"]["detection"]  # the width groups, not the cover bins
    assert by_width["jam_prb"] == 2 and by_width["pd"] == 0.76
    assert content["width_sweep"]["alloc_prb"] == 12
    (pooled,) = content["dmrs"]["recovery"]  # only the +9 dB rows, pooled over the seeds
    assert pooled["jammer_dmrs"] == "first" and pooled["blocks"] == 20 and pooled["bler"] == 0.2
    for section in content.values():
        assert section["population"]
        for download in section["downloads"]:
            assert (build / download).is_file()
    for name in inputs:
        folder = Path(name).parts[0]
        prefix = {
            "receiver_study": "data_aided_",
            "recovery_pr9": "recovery_curves_",
            "width_sweep": "width_",
        }.get(folder, "")
        target = build / "downloads" / f"{prefix}{Path(name).name}"
        assert target.read_bytes() == (papers / name).read_bytes()
    for name in unselected:
        assert not (build / "downloads" / Path(name).name).exists()

    check_build(build)
    (papers / "recovery" / "recovery_C_paired.csv").unlink()
    with pytest.raises(FileNotFoundError, match="complete recovery pair for recovery_C"):
        build_site(results_from=papers)
    assert json.loads((build / "data" / "results.json").read_text(encoding="utf-8")) == content

    page = build / "extra.html"
    for markup, error in (
        ('<a href="absent.csv">Missing</a>', "absent.csv"),
        ('<link rel="stylesheet" href="absent.css">', "absent.css"),
        ('<script src="absent.js"></script>', "absent.js"),
        ('<script src=""></script>', "file path"),
        ('<script src="//example.com/script.js"></script>', "pinned"),
        (f'<script src="{PLOTLY_URL}?v=2"></script>', "pinned"),
        (f'<script src="{PLOTLY_URL}"></script>', "results.html"),
    ):
        page.write_text(markup, encoding="utf-8")
        with pytest.raises(ValueError, match=error):
            check_build(build)
    page.unlink()
    module = build / "extra.js"
    module.write_text('import "./missing.js";', encoding="utf-8")
    with pytest.raises(ValueError, match="missing.js"):
        check_build(build)
    module.unlink()
    (build / "data" / "pilot.json").unlink()
    with pytest.raises(ValueError, match="pilot.json"):
        check_build(build)


@pytest.mark.parametrize("dirty_at", ["before build", "during build", "before push", None])
def test_deploy_checks_source_worktree(tmp_path, monkeypatch, dirty_at):
    from subprocess import CompletedProcess

    from jamloc.site import deploy

    source = tmp_path / "source-worktree"
    main = tmp_path / "primary-checkout"
    output = tmp_path / "build"
    output.mkdir()
    calls = []

    def build(*, results_from):
        calls.append("build")
        return output

    def git(args, *, cwd, **kwargs):
        if "worktree" in args and "list" in args:
            return CompletedProcess(args, 0, f"worktree {main}\0\0", "")
        if "status" in args:
            assert {"--porcelain", "--untracked-files=normal", "--ignore-submodules=none"} <= set(
                args
            )
            dirty = {
                "before build": "?? new.html\n",
                "during build": " M site/index.html\n" if "build" in calls else "",
                "before push": "M  site/index.html\n" if "stage" in calls else "",
                None: "",
            }[dirty_at]
            return CompletedProcess(args, 0, dirty if cwd == source else "", "")
        if "ls-remote" in args:
            calls.append("remote")
            return CompletedProcess(args, 2, "", "")
        if args[1] == "add":
            calls.append("stage")
        if args[1] == "push":
            calls.append("push")
        return CompletedProcess(args, 0, "", "")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(deploy, "REPO_ROOT", source)
    monkeypatch.setattr(deploy, "build_site", build)
    monkeypatch.setattr(deploy, "check_build", lambda path: None)
    monkeypatch.setattr(deploy.subprocess, "run", git)
    if dirty_at is None:
        deploy.deploy_site()
        assert calls == ["build", "remote", "stage", "push"]
    else:
        with pytest.raises(ValueError, match=r"dirty.*source-worktree"):
            deploy.deploy_site()
        expected = {
            "before build": [],
            "during build": ["build"],
            "before push": ["build", "remote", "stage"],
        }
        assert calls == expected[dirty_at]


def test_deploy_names_the_source_commit_in_a_conventional_message(tmp_path, monkeypatch):
    from subprocess import CompletedProcess

    from jamloc.site import deploy

    output = tmp_path / "build"
    output.mkdir()
    commits = []

    def git(args, *, cwd, **kwargs):
        if "rev-parse" in args:
            return CompletedProcess(args, 0, "abc1234\n", "")
        if "ls-remote" in args:
            return CompletedProcess(args, 2, "", "")
        if "diff" in args:
            return CompletedProcess(args, 1, "", "")  # the build changed the site
        if args[1] == "commit":
            commits.append(args[args.index("-m") + 1])
        return CompletedProcess(args, 0, "", "")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(deploy, "REPO_ROOT", tmp_path / "source")
    monkeypatch.setattr(deploy, "build_site", lambda *, results_from: output)
    monkeypatch.setattr(deploy, "check_build", lambda path: None)
    monkeypatch.setattr(deploy.subprocess, "run", git)
    deploy.deploy_site()
    assert commits == ["chore(site): deploy abc1234"]


def test_demo_scenarios_are_rows_of_the_paper_table():
    from jamloc.experiments.paper_v14 import TABLE_ROWS
    from jamloc.site.demo import MODULATIONS, RECEIVERS, SCENARIOS

    rows = {(case, attack) for case, attack, jsr_db, *_ in TABLE_ROWS if jsr_db == "9.0"}
    assert len({s.name for s in SCENARIOS}) == len(SCENARIOS)
    for s in SCENARIOS:
        assert (s.paper_case, s.attack) in rows
        assert s.modulation in MODULATIONS
    assert RECEIVERS[0] == "standard" and RECEIVERS[-1] == "true_shrink"


def test_demo_jammers_carry_the_names_of_the_table():
    import re
    from pathlib import Path

    from jamloc.experiments.paper_v14 import TABLE_ROWS
    from jamloc.site.demo import SCENARIOS

    names = {(case, attack): label for case, attack, _, _, label in TABLE_ROWS}
    for s in SCENARIOS:
        assert s.jammer_title == names[s.paper_case, s.attack]
    # The view that opens first names one of them, or the page would fall back to another jammer
    script = (Path(__file__).parents[1] / "site/assets/js/demo.js").read_text()
    first = re.search(r'state = \{ modulation: "(.+?)", jammer: "(.+?)"', script).groups()
    assert first in {(s.modulation, s.jammer_title) for s in SCENARIOS}


def test_paper_bler_reads_the_numbers_tables(tmp_path):
    from jamloc.site.demo import paper_bler

    path = tmp_path / "numbers.md"
    path.write_text(
        "### q9\n\n| point | standard | nomap_shrink |\n| --- | --- | --- |\n"
        "| data 9.0 | 88.5 | 8.76 |\n| pilot 9.0 | 44.9 | 3.54 |\n\n- data 9.0: differences\n\n"
        "### q9_hop\n\n| point | standard |\n| --- | --- |\n| data 9.0 | 57.3 |\n",
        encoding="utf-8",
    )
    assert paper_bler(path, "q9", "pilot") == {"standard": 44.9, "nomap_shrink": 3.54}
    assert paper_bler(path, "q9_hop", "data") == {"standard": 57.3}
    with pytest.raises(KeyError, match="q9.*partial"):
        paper_bler(path, "q9", "partial")


def test_cell_grid_averages_or_sums_the_resource_elements_of_each_cell():
    import torch

    from jamloc.site.demo import cell_grid

    # Two PRBs over three symbols, the middle one without data
    data_sym = torch.tensor([0] * 24 + [2] * 24)
    data_sc = torch.tensor(list(range(24)) * 2)
    values = torch.arange(48, dtype=torch.float64)[None]
    mean = cell_grid(values, data_sym, data_sc, num_prb=2, num_symbols=3)
    assert mean.shape == (1, 2, 3)
    assert torch.isnan(mean[0, :, 1]).all()
    assert mean[0, 0, 0] == 5.5 and mean[0, 1, 2] == 24 + 12 + 5.5
    total = cell_grid(values, data_sym, data_sc, num_prb=2, num_symbols=3, reduce="sum")
    assert total[0, 1, 0] == sum(range(12, 24))


def test_demo_export_keeps_each_receivers_internals(tiny_models):
    import json

    import numpy as np

    from jamloc.site import demo
    from jamloc.site.__main__ import main

    numbers = tiny_models / "results" / "v14" / "numbers.md"
    numbers.parent.mkdir(parents=True, exist_ok=True)
    columns = " | ".join(demo.RECEIVERS)
    values = " | ".join(["1.5"] * len(demo.RECEIVERS))
    numbers.write_text(
        f"### q9\n\n| point | {columns} |\n|{' --- |' * (len(demo.RECEIVERS) + 1)}\n"
        f"| pilot 9.0 | {values} |\n",
        encoding="utf-8",
    )
    main(["demo", "--scenarios", "q_block_pilot", "--slots", "2", "--unet", "nominal"])
    folder = tiny_models / "results" / "site" / "data" / "demo"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1 and manifest["receivers"] == list(demo.RECEIVERS)
    (entry,) = manifest["scenarios"]
    assert entry["name"] == "q_block_pilot" and entry["modulation"] == "QPSK"
    document = json.loads((folder / entry["file"]).read_text(encoding="utf-8"))
    meta = document["metadata"]
    assert meta["paper_bler"] == dict.fromkeys(demo.RECEIVERS, 1.5)
    assert meta["jsr_db"] == 9 and meta["snr_db"] == 8 and meta["alloc"] == [6, 12]
    assert len(document["slots"]) == 2

    slot = document["slots"][0]
    n, num_symbols, dmrs = 12, meta["num_symbols"], meta["dmrs_symbols"][0]
    data = [s for s in range(num_symbols) if s != dmrs]
    jammed = np.array(slot["jammed"], dtype=bool)
    assert jammed.shape == (n, num_symbols) and jammed[:, dmrs].sum() == 4
    assert not jammed[:, data].any()
    assert slot["jamming_db"][int(np.argmax(jammed[:, dmrs]))][dmrs] > 10
    assert len(slot["channel"]["true"]) == 12 * n
    assert len(slot["channel"]["ls"]) == len(slot["channel"]["pilot_sc"])

    receivers = slot["receivers"]
    assert set(receivers) == set(demo.RECEIVERS)
    for rx in receivers.values():
        assert isinstance(rx["crc"], bool)
        assert np.shape(rx["assumed_db"]) == np.shape(rx["confidence"]) == (n, num_symbols)
        assert len(rx["weight"]) == n and len(rx["h"]) == 12 * n
        assert all(row[dmrs] is None for row in rx["confidence"] + rx["wrong"] + rx["misled"])
    # The standard and LMMSE receivers assume no jamming and trust every pilot alike
    for name in ("standard", "lmmse"):
        assert all(v is None for row in receivers[name]["assumed_db"] for v in row)
        assert receivers[name]["weight"] == [1] * n
    # The pilot weights alone: jammed pilots count less, but the data cells get no jamming power
    weight = np.array(receivers["nomap_pw"]["weight"])
    assert weight[jammed[:, dmrs]].max() < 0.1
    assert np.median(weight[~jammed[:, dmrs]]) > 0.5
    assert all(receivers["nomap_pw"]["assumed_db"][p][s] is None for p in range(n) for s in data)
    shrink = receivers["nomap_shrink"]["assumed_db"]
    assert any(shrink[p][s] is not None for p in range(n) for s in data)
    # The oracle map is the truth, and the receivers without a map have none
    assert np.array_equal(np.array(receivers["true_shrink"]["flagged"], dtype=bool), jammed)
    assert receivers["nomap_shrink"]["flagged"] is None
    # The sign of each LLR is compared with the coded bit: few bits are wrong with the oracle map
    wrong = sum(v for row in receivers["true_shrink"]["wrong"] for v in row if v is not None)
    assert wrong < 0.25 * 2 * 12 * n * len(data)
    # misled sums the |LLR| of the wrong bits, so it is zero where no bit is wrong
    for rx in receivers.values():
        for row_wrong, row_misled in zip(rx["wrong"], rx["misled"], strict=True):
            for count, misled in zip(row_wrong, row_misled, strict=True):
                assert count is None or (misled == 0) == (count == 0)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda m, d: m.pop("receivers"), "demo/manifest.json: missing field receivers"),
        (lambda m, d: m["scenarios"][0].update(file="gone.json"), "missing local file gone.json"),
        (lambda m, d: d["slots"][0]["receivers"].pop("lmmse"), r"slots\[0\]\.receivers: expected"),
        (lambda m, d: d["metadata"]["paper_bler"].pop("true_shrink"), "paper_bler.*true_shrink"),
        (lambda m, d: d["slots"][0]["jammed"].pop(), r"slots\[0\]\.jammed: expected an array"),
        (
            lambda m, d: d["slots"][0]["receivers"]["standard"].update(weight=[1]),
            r"receivers\.standard\.weight",
        ),
        (lambda m, d: d["slots"][0]["receivers"]["lmmse"].pop("misled"), "missing field misled"),
    ],
)
def test_check_build_checks_the_demonstrator(tmp_path, change, message):
    import json

    from jamloc.site.build import check_build

    data = tmp_path / "data"
    _write_case_data(data)
    (data / "results.json").write_text("{}", encoding="utf-8")
    check_build(tmp_path)
    manifest_path, scenario_path = (
        data / "demo" / "manifest.json",
        data / "demo" / "q_block_pilot.json",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    document = json.loads(scenario_path.read_text(encoding="utf-8"))
    document["slots"][0]["receivers"] = {
        name: dict(rx) for name, rx in document["slots"][0]["receivers"].items()
    }
    change(manifest, document)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    scenario_path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        check_build(tmp_path)


def test_stream_export_keeps_the_jamming_the_estimate_and_both_verdicts(tiny_models):
    import json

    import numpy as np

    from jamloc.site.__main__ import main

    numbers = tiny_models / "results" / "v14" / "numbers.md"
    numbers.parent.mkdir(parents=True, exist_ok=True)
    numbers.write_text(
        "### q9_hop\n\n| point | standard | lmmse | nomap_shrink |\n| --- | --- | --- | --- |\n"
        "| data 9.0 | 57.3 | 54.3 | 2.12 |\n",
        encoding="utf-8",
    )
    main(["stream", "--slots", "3", "--unet", "nominal"])
    document = json.loads(
        (tiny_models / "results" / "site" / "data" / "stream.json").read_text(encoding="utf-8")
    )
    assert document["schema_version"] == 1
    meta = document["metadata"]
    assert meta["name"] == "q_hop_data" and meta["jammer"] == "hopping"
    assert meta["alloc"] == [6, 12] and meta["jsr_db"] == 9 and meta["snr_db"] == 8
    # only the two receivers the waterfall compares
    assert meta["paper_bler"] == {"standard": 57.3, "nomap_shrink": 2.12}
    assert len(document["slots"]) == 3

    dmrs = meta["dmrs_symbols"][0]
    for slot in document["slots"]:
        assert set(slot) == {"jamming_db", "assumed_db", "crc"}
        assert set(slot["crc"]) == {"standard", "nomap_shrink"}
        assert all(isinstance(v, bool) for v in slot["crc"].values())
        jamming = np.array(slot["jamming_db"], dtype=float)
        assumed = np.array(slot["assumed_db"], dtype=float)
        assert jamming.shape == assumed.shape == (12, meta["num_symbols"])
        # the jammer hops over the data symbols only, a band of at most four PRBs at a time
        assert np.isnan(jamming[:, dmrs]).all()
        assert (np.isfinite(jamming).sum(axis=0) <= 4).all() and np.isfinite(jamming).any()
        # shrinkage assumes jamming somewhere in a jammed slot
        assert np.isfinite(assumed[:, [s for s in range(14) if s != dmrs]]).any()


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d.update(schema_version=2), "stream.json: expected schema version 1"),
        (lambda d: d.update(slots=[]), r"stream.json.slots: expected slots"),
        (lambda d: d["metadata"]["paper_bler"].pop("standard"), "paper_bler.*standard"),
        (lambda d: d["slots"][1].update(assumed_db=[[None] * 14]), r"slots\[1\]\.assumed_db"),
        (lambda d: d["slots"][0].update(crc={"standard": True}), r"slots\[0\]\.crc.*nomap_shrink"),
        (lambda d: d["slots"][0].update(crc={"standard": 1, "nomap_shrink": True}), "standard"),
    ],
)
def test_check_build_checks_the_stream(tmp_path, change, message):
    import copy
    import json

    from jamloc.site.build import check_build

    data = tmp_path / "data"
    _write_case_data(data)
    (data / "results.json").write_text("{}", encoding="utf-8")
    check_build(tmp_path)
    path = data / "stream.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["slots"] = [copy.deepcopy(s) for s in document["slots"]]
    change(document)
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        check_build(tmp_path)
    path.unlink()
    with pytest.raises(ValueError, match="stream.json: missing"):
        check_build(tmp_path)


def test_data_aided_summary_reads_as_plain_sentences():
    from jamloc.site.results import _data_aided_summary

    def row(snr, attack, jsr, receiver, bler):
        return {"snr_db": snr, "attack": attack, "jsr_db": jsr, "receiver": receiver, "bler": bler}

    rows = [
        row(15.0, "pilot_whole_allocation", jsr, rx, bler)
        for jsr in (9.0, 3.0)
        for rx, bler in (("p_r_e_soft", 0.4), ("p_r_e_soft_da", 0.2), ("lmmse_da", 0.3))
    ] + [
        row(8.0, attack, 3.0, rx, bler)
        for attack in ("data", "partial")
        for rx, bler in (("p_r_e_soft", 0.1), ("p_r_e_soft_da", 0.05))
    ]
    text = _data_aided_summary(rows)
    assert "from 40.0% to 20.0% at +9 dB JSR" in text
    assert "lower it to 5.0–5.0%" in text
    assert ";" not in text and ":" not in text
