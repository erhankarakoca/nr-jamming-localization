"""Slots for the receiver demonstrator of the project site. JSON schema, version 1.

Every jammer of the paper's main table is simulated as in the paper (+9 dB JSR, TDL-C, the UE on
PRBs 6-17, known noise power), and a few slots of it are decoded by every receiver of that table.
Each receiver keeps its internals: the jamming power it assumes, its pilot weights, its channel
estimate and how far the decoder trusts each cell. The page plays them back. Nothing is decoded
in the browser.

    python -m jamloc.site demo [--scenarios ...] [--slots 4]

This writes ``results/site/data/demo/``. All grids are [allocation PRB][OFDM symbol], and
complex values are [real, imaginary] pairs. Undefined values are JSON null.

* manifest.json: schema_version, git_commit, created_at, receivers (in display order) and
  scenarios (every exported scenario in display order), each with name, jammer (its title),
  modulation and file.
* <scenario>.json: schema_version, metadata and slots. metadata has the scenario's fields,
  mcs_index, snr_db, jsr_db, channel, alloc ([first PRB, count]), num_symbols, dmrs_symbols,
  seed, git_commit and paper_bler (percent of blocks each receiver lost in the paper's runs of
  this jammer). Each slot has

  * jammed: 0/1, the cells the jammer hit;
  * jamming_db: the jamming power that reached each cell, in dB above the noise power;
  * channel: true (the UE channel on the first DMRS symbol, per subcarrier), pilot_sc and ls
    (the LS values of the pilots of that symbol);
  * receivers: one entry per receiver with crc, assumed_db (the jamming power it assumes in a
    cell, in dB above the noise power, null where it assumes none), flagged (0/1, the cells of
    its map, null without a map), weight (per PRB, the weight of its pilots on the first DMRS
    symbol relative to a clean pilot), h (its channel estimate on that symbol), confidence (mean
    |LLR| of the coded bits of each cell), wrong (coded bits of each cell whose LLR has the wrong
    sign) and misled (the sum of |LLR| over those wrong bits, the confidence the decoder is given
    in them). confidence, wrong and misled are null on the DMRS symbols.

The overview's waterfall plays many slots of one jammer, kept lean:

    python -m jamloc.site stream [--slots 256]

This writes ``results/site/data/stream.json`` with schema_version, metadata (as above, with
paper_bler for the standard receiver and shrinkage only) and slots. Each slot has jamming_db, the
assumed_db of shrinkage without a map (nomap_shrink) and crc, whether each of the two receivers
decoded it.
"""

import dataclasses
import json
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from jamloc.config import SimConfig
from jamloc.experiments.recovery import (
    ALLOC,
    JAM_SIZE,
    JAMMERS,
    OPTIONS,
    _scenario,
    detector_cells,
    unet_source,
    val_threshold,
)
from jamloc.experiments.recovery import (
    RECEIVERS as ARMS,
)
from jamloc.features import dmrs_ls
from jamloc.link import JammedPUSCHLink, seed_everything
from jamloc.paths import results_dir
from jamloc.recovery import MapAwareReceiver
from jamloc.site.export import _cpu, _git_revision
from jamloc.train import load_model

SCHEMA_VERSION = 1
JSR_DB = 9.0
CHANNEL = "C"
SEED = 7
# The receivers of the paper's main table, in the order the page shows them: the parts added one
# at a time without a map (plus one jamming value per PRB, the coarse alternative to shrinkage),
# then shrinkage with the EVM, U-Net and oracle maps
RECEIVERS = (
    "standard",
    "lmmse",
    "nomap_pw",
    "nomap_prb",
    "nomap_shrink",
    "evm_shrink",
    "p_r_e_shrink",
    "true_shrink",
)
# modulation: (MCS index, SNR in dB), as in the paper
MODULATIONS = {"QPSK": (None, 8.0), "16-QAM": (13, 15.0), "64-QAM": (17, 18.0)}


@dataclass(frozen=True)
class DemoScenario:
    """One row of the paper's main table: its jammer, the jammed resources and the paper's case
    (``experiments.paper_v14``) whose BLER the page quotes."""

    name: str
    jammer_title: str
    modulation: str
    jammer: str  # key of experiments.recovery.JAMMERS
    attack: str  # "pilot", "data", "partial" or "pilot_whole_allocation"
    paper_case: str


SCENARIOS = (
    DemoScenario("q_block_pilot", "Block on the pilots", "QPSK", "nominal", "pilot", "q9"),
    DemoScenario("q_block_data", "Block on the data", "QPSK", "nominal", "data", "q9"),
    DemoScenario("q_block_both", "Block on pilots and data", "QPSK", "nominal", "partial", "q9"),
    DemoScenario("q_hop_data", "Hopping on the data", "QPSK", "hopping", "data", "q9_hop"),
    DemoScenario(
        "q_hop_both", "Hopping on pilots and data", "QPSK", "hopping", "partial", "q9_hop"
    ),
    DemoScenario(
        "q_pulse_both", "Pulsed on pilots and data", "QPSK", "pulsed", "partial", "q9_pulse"
    ),
    DemoScenario(
        "q_every_pilot", "Every pilot", "QPSK", "nominal", "pilot_whole_allocation", "q9_whole"
    ),
    DemoScenario(
        "m16_block_both", "Block on pilots and data", "16-QAM", "nominal", "partial", "m16_9"
    ),
    DemoScenario(
        "m16_hop_both", "Hopping on pilots and data", "16-QAM", "hopping", "partial", "m16_9hop"
    ),
    DemoScenario(
        "m64_block_both", "Block on pilots and data", "64-QAM", "nominal", "partial", "m64_9"
    ),
    DemoScenario(
        "m64_hop_both", "Hopping on pilots and data", "64-QAM", "hopping", "partial", "m64_9hop"
    ),
)


def paper_bler(path: Path, case: str, attack: str) -> dict:
    """BLER in percent of every receiver at +9 dB JSR in the case's table of ``numbers.md``
    (written by ``python -m jamloc.experiments.paper_v14 numbers``)."""
    section = re.search(
        rf"^### {re.escape(case)}\n(.*?)(?=^### |\Z)", path.read_text(), re.MULTILINE | re.DOTALL
    )
    if section:
        rows = [line.strip("|").split("|") for line in section[1].splitlines()]
        rows = [[cell.strip() for cell in row] for row in rows if len(row) > 1]
        header = rows[0][1:]
        for row in rows[2:]:
            if row[0] == f"{attack} {JSR_DB:.1f}":
                return {rx: float(value) for rx, value in zip(header, row[1:], strict=True)}
    raise KeyError(f"no BLER for {case} {attack} at {JSR_DB} dB JSR in {path}")


def cell_grid(values, data_sym, data_sc, num_prb, num_symbols, reduce="mean"):
    """Per-RE values of the data symbols ``[B, num_data]`` gathered into cells, ``[B, num_prb,
    num_symbols]``: the mean (or sum) over each cell's 12 subcarriers, NaN on symbols without
    data."""
    grid = values.new_full((values.shape[0], num_symbols, 12 * num_prb), float("nan"))
    grid[:, data_sym, data_sc] = values
    cells = grid.reshape(values.shape[0], num_symbols, num_prb, 12)
    cells = cells.mean(-1) if reduce == "mean" else cells.sum(-1)
    return cells.transpose(1, 2)


class _Recording(MapAwareReceiver):
    """The map-aware receiver, keeping the pilot variances and the jamming power of its first
    pass (the receivers of the demonstrator make no data-aided passes)."""

    def call(self, *args, **kwargs):
        self.kept = {}
        return super().call(*args, **kwargs)

    def _pilots(self, h_ls, pilot_sc, pilot_power, no, cells, mode):
        out = super()._pilots(h_ls, pilot_sc, pilot_power, no, cells, mode)
        pilot_var = out[1] if out[1].dim() == 2 else out[1][:, None]  # [B, pilots] or [B, 1]
        self.kept.setdefault("pilot_inflation", pilot_var * pilot_power / no[:, None])
        return out

    def _detect(self, *args):
        out = super()._detect(*args)
        self.kept.setdefault("extra", out[3])
        return out


def _db(values, floor=1e-3):
    """dB of linear powers, NaN where the power is below ``floor`` (none)."""
    values = np.asarray(values, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(values > floor, 10 * np.log10(values), np.nan)


def _json(values, digits=3):
    """Nested lists with ``digits`` significant digits, NaN as None, complex as pairs."""
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    values = np.asarray(values)
    if np.iscomplexobj(values):
        values = np.stack([values.real, values.imag], axis=-1)

    def number(x):
        x = float(x)
        if not math.isfinite(x):
            return None
        x = float(f"{x:.{digits}g}")
        return int(x) if x.is_integer() else x

    if values.dtype == bool:
        return values.astype(int).tolist()
    return np.vectorize(number, otypes=[object])(values).tolist() if values.size else []


def load_detectors(unet: str = "all", seed: int = 0) -> dict:
    """The U-Net (trained as ``unet``) and the EVM threshold, each with its 1% threshold."""
    options, val_split = unet_source(unet)
    model = load_model("fused", seed, **options)
    return {
        "fused": (model, val_threshold("fused", model, val_split)),
        "evm_threshold": (None, val_threshold("evm_threshold", None, None)),
    }


def simulate(scenario: DemoScenario, detectors: dict, slots: int = 4, seed: int = SEED) -> dict:
    """The first ``slots`` slots of one batch of the scenario, decoded by every receiver."""
    mcs_index, snr_db = MODULATIONS[scenario.modulation]
    cfg = dataclasses.replace(SimConfig(), noise_estimate="true", **JAMMERS[scenario.jammer])
    if mcs_index is not None:
        cfg = dataclasses.replace(cfg, mcs_index=mcs_index)
    whole = scenario.attack == "pilot_whole_allocation"
    attack = "pilot" if whole else scenario.attack
    rng = seed_everything(seed)
    sc = _scenario(rng, slots, CHANNEL, attack, JSR_DB, snr_db, whole, JAM_SIZE)
    out = JammedPUSCHLink(cfg)(sc, decode=True, keep_channel=True)

    a0, n = ALLOC
    alloc = slice(a0, a0 + n)
    rx = _Recording(out.tx, cfg)
    dmrs = rx.dmrs_symbols[0]
    num_symbols = cfg.num_symbols
    bits = out.tx._num_bits_per_symbol
    maps = {"true": out.labels[:, alloc]}
    for name, (model, thr) in detectors.items():
        maps[name] = detector_cells(out, cfg, name, model, thr)[:, alloc]

    def cells(values, reduce="mean"):
        return cell_grid(values, rx.data_sym, rx.data_sc, n, num_symbols, reduce)

    # The coded bits that were sent, to tell which LLRs point the wrong way
    coded = out.tx._tb_encoder(out.b.reshape(slots, 1, -1)).reshape(slots, -1, bits)
    h_ls, pilot_sc, _ = dmrs_ls(out.y_alloc, out.tx)
    first = pilot_sc.numel() // len(rx.dmrs_symbols)  # the pilots of the first DMRS symbol
    pilot_prb = pilot_sc[:first] // 12
    no = out.no[:, None, None]

    per_rx = {}
    for name in RECEIVERS:
        if name == "standard":
            result, kept, flagged = out.rx, {}, None
        else:
            source, mode = ARMS[name]
            flagged = maps[source] if source else None
            result = rx(out.y_alloc, out.no, flagged, mode=mode, **OPTIONS.get(name, {}))
            kept = rx.kept
        # The jamming power it assumes: on the data, the extra noise variance of its LLRs, on
        # the pilots, (inflation - 1) N0, since jamming of power S per RE inflates the variance
        # of a pilot's LS value by 1 + S / N0
        assumed = torch.zeros(slots, n, num_symbols, dtype=torch.float64)
        weight = torch.ones(slots, n, dtype=torch.float64)
        if "extra" in kept:
            assumed = cells(kept["extra"].to(torch.float64)) / no
        if "pilot_inflation" in kept:
            inflation = kept["pilot_inflation"].expand(slots, pilot_sc.numel()).to(torch.float64)
            for i, sym in enumerate(rx.dmrs_symbols):
                on = inflation[:, i * first : (i + 1) * first]
                per_prb = torch.zeros(slots, n, dtype=torch.float64).index_add_(1, pilot_prb, on)
                per_prb = per_prb / torch.bincount(pilot_prb, minlength=n)
                assumed[:, :, sym] = per_prb - 1
                if i == 0:
                    weight = 1 / per_prb
        llr = result["llr"].reshape(slots, -1, bits)
        wrong = (llr > 0) != coded.bool()
        misled = torch.where(wrong, llr.abs(), 0.0).sum(-1).to(torch.float64)
        wrong = wrong.sum(-1).to(torch.float64)
        per_rx[name] = {
            "crc": result["tb_crc"].reshape(-1).bool(),
            "assumed": assumed,
            "flagged": flagged,
            "weight": weight,
            "h": result["h_hat"][:, 0, 0, 0, 0, dmrs],
            "confidence": cells(llr.abs().mean(-1).to(torch.float64)),
            "wrong": cells(wrong, reduce="sum"),
            "misled": cells(misled, reduce="sum"),
        }

    # The jamming that reached each cell, relative to the noise power
    y_jam = out.y_jam[:, :, a0 * 12 : (a0 + n) * 12].abs() ** 2
    jamming = y_jam.reshape(slots, num_symbols, n, 12).mean(-1).transpose(1, 2)
    jamming = jamming / out.no_true[:, None, None]

    document = []
    for i in range(slots):
        receivers = {}
        for name, r in per_rx.items():
            receivers[name] = {
                "crc": bool(r["crc"][i]),
                "assumed_db": _json(np.round(_db(r["assumed"][i].numpy()), 1)),
                "flagged": None if r["flagged"] is None else _json(r["flagged"][i].bool()),
                "weight": _json(r["weight"][i]),
                "h": _json(r["h"][i]),
                "confidence": _json(r["confidence"][i]),
                "wrong": _json(r["wrong"][i]),
                "misled": _json(r["misled"][i]),
            }
        document.append(
            {
                "jammed": _json(out.labels[i, alloc].bool()),
                "jamming_db": _json(np.round(_db(jamming[i].cpu().numpy()), 1)),
                "channel": {
                    "true": _json(out.h_ue[i, dmrs]),
                    "pilot_sc": pilot_sc[:first].tolist(),
                    "ls": _json(h_ls[i, :first]),
                },
                "receivers": receivers,
            }
        )
    return {
        "metadata": {
            **dataclasses.asdict(scenario),
            "mcs_index": cfg.mcs_index,
            "snr_db": snr_db,
            "jsr_db": JSR_DB,
            "channel": CHANNEL,
            "alloc": list(ALLOC),
            "num_symbols": num_symbols,
            "dmrs_symbols": list(rx.dmrs_symbols),
            "seed": seed,
        },
        "slots": document,
    }


def export_demo(names=None, *, slots: int = 4, unet: str = "all", numbers: Path | None = None):
    """Write the scenarios ``names`` (all by default) and a manifest of every exported one."""
    numbers = numbers or results_dir() / "v14" / "numbers.md"
    folder = results_dir() / "site" / "data" / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    commit, _ = _git_revision()
    chosen = [s for s in SCENARIOS if names is None or s.name in names]
    with _cpu():
        detectors = load_detectors(unet)
        for scenario in chosen:
            point = scenario.attack
            bler = paper_bler(numbers, scenario.paper_case, point)
            document = simulate(scenario, detectors, slots)
            document["metadata"].update(
                git_commit=commit, paper_bler={rx: bler[rx] for rx in RECEIVERS}
            )
            text = json.dumps({"schema_version": SCHEMA_VERSION, **document}, separators=(",", ":"))
            (folder / f"{scenario.name}.json").write_text(text, encoding="utf-8")
            print(f"demo {scenario.name}: {len(text) / 1e3:.0f} kB", flush=True)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "git_commit": commit,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "receivers": list(RECEIVERS),
        "scenarios": [
            {
                "name": s.name,
                "jammer": s.jammer_title,
                "modulation": s.modulation,
                "file": f"{s.name}.json",
            }
            for s in SCENARIOS
            if (folder / f"{s.name}.json").is_file()
        ],
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return folder


# The waterfall: the hopping jammer on QPSK data, the standard receiver against shrinkage
STREAM = "q_hop_data"
STREAM_RECEIVERS = ("standard", "nomap_shrink")


def export_stream(*, slots: int = 256, unet: str = "all", numbers: Path | None = None) -> Path:
    """Write ``data/stream.json``, the slots of the overview's waterfall."""
    numbers = numbers or results_dir() / "v14" / "numbers.md"
    scenario = next(s for s in SCENARIOS if s.name == STREAM)
    bler = paper_bler(numbers, scenario.paper_case, scenario.attack)
    commit, _ = _git_revision()
    with _cpu():
        document = simulate(scenario, load_detectors(unet), slots)
    metadata = document["metadata"] | {
        "git_commit": commit,
        "paper_bler": {rx: bler[rx] for rx in STREAM_RECEIVERS},
    }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "metadata": metadata,
        "slots": [
            {
                "jamming_db": slot["jamming_db"],
                "assumed_db": slot["receivers"]["nomap_shrink"]["assumed_db"],
                "crc": {rx: slot["receivers"][rx]["crc"] for rx in STREAM_RECEIVERS},
            }
            for slot in document["slots"]
        ],
    }
    path = results_dir() / "site" / "data" / "stream.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"))
    path.write_text(text, encoding="utf-8")
    print(f"stream {STREAM}: {len(payload['slots'])} slots, {len(text) / 1e3:.0f} kB", flush=True)
    return path


__all__ = [
    "RECEIVERS",
    "SCENARIOS",
    "STREAM_RECEIVERS",
    "cell_grid",
    "export_demo",
    "export_stream",
    "paper_bler",
    "simulate",
]
