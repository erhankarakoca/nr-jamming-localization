# Jamming-Aware 5G NR Uplink Receivers with Per-Cell Power Estimates and Learned Attack Maps

Erhan Karakoca<sup>1,2</sup>, Ali Emre Pusane<sup>1</sup>, İbrahim Hökelek<sup>2,3</sup> and Ali
Görçin<sup>2,3</sup>

<sup>1</sup>Boğaziçi University, Istanbul · <sup>2</sup>HİSAR Lab., TÜBİTAK BİLGEM, Kocaeli ·
<sup>3</sup>Istanbul Technical University, Istanbul

**[Project page](https://erhankarakoca.github.io/nr-jamming-localization/)** ·
[Results](docs/results.md) ·
[Reproduce](docs/reproducing.md) ·
[Paper draft](docs/paper.pdf) ·
[Proposal](docs/proposal.pdf) ·
[Open in Colab](https://colab.research.google.com/github/erhankarakoca/nr-jamming-localization/blob/main/notebooks/colab_setup.ipynb)

A jammer that knows the 5G NR frame structure can hit only the pilots (DMRS), only the data, or both.
It can stay on a few PRBs, hop between them from symbol to symbol, or transmit in pulses. This
project builds a gNB receiver that keeps decoding without being told which attack it faces. It
estimates the jamming power of every cell (one PRB on one OFDM symbol), weights jammed pilots down
and gives the bits of jammed cells less weight. A small U-Net can add a map of the attacked cells.
Everything is simulated in [Sionna](https://nvlabs.github.io/sionna/) with the PyTorch backend.

![From the received grid to decoding with the jamming map](docs/img/system_views.png)
<sub>One simulated slot with partial-band jamming on 4 of the user's 12 PRBs: (a) received grid,
(b) channel estimate, (c) equalized symbols, (d) features, (e) the U-Net's map, (f) decoding with
the map.</sub>

## How it works

1. **The jamming power of every cell**: the receiver estimates it from the cell's excess power
   (the received power minus the expected power of the user's signal and the noise), shrinks it
   towards the mean of its PRB (empirical Bayes, nothing to tune) and gives the cell's bits less
   weight. This needs no detector and no training, and it adapts to jammers that stay on their
   PRBs and to jammers that move.
2. **Pilot weights without a threshold**: every pilot is weighted down by the residual of its PRB,
   the part of the pilot estimates outside the channel's delay subspace. With no jamming, the
   channel inside that subspace and white noise of known power, the residual has a known
   distribution.
3. **A learned attack map**: three clues per cell, from what the receiver already computes
   (received power, the DMRS residual and the EVM of the equalized symbols), go into a small
   U-Net (66,553 parameters), trained on block, hopping and pilot-comb jammers, three channel
   conditions, QPSK, 16-QAM and 64-QAM, and one or two DMRS symbols. It turns them into a 24 PRB ×
   14 symbol jamming map, and the estimate of step 1 is then restricted to the flagged cells.
   Unlike a map from the EVM alone, it also finds jammed pilots. When a block fails its CRC,
   data-aided passes use the decoder's output to refine the map, the noise power and the channel.
4. **Localization after decoding**: once a block decodes, every data symbol is known, and the same
   residual law tests every scheduled cell, whatever the shape of the attack.

The [project page](https://erhankarakoca.github.io/nr-jamming-localization/) shows these receivers
side by side on simulated slots, and its demonstrator lets you try each of them.

## Results

| | Result | Conditions |
| --- | --- | --- |
| Every attack | With QPSK and four PRBs jammed on the pilots, the data or both, the baseline receiver loses 45 to 92% of the blocks and the receiver with the U-Net map 1.5 to 11%, whether the jammer stays, hops or pulses. When every pilot is jammed it still loses 49%, against 90% | +9 dB JSR, TDL-C, 8 dB SNR, one DMRS symbol (section 32 of the results) |
| Detection | Cell-level F1 0.954 at 0.7% per-cell false alarms, 0.92 to 0.97 on hopping, pilot-comb, long-delay, fast and 16-QAM grids, and 0.82 on a pulsed jammer it never saw | Test grids (TDL-A and TDL-C, JSR −15 to +9 dB), three seeds (section 26 of the results) |
| Decoding | Block error rate 89.8% with the baseline receiver and 0.12% with the U-Net map and shrinkage, the same as with the true map | Pilot + data jamming at +9 dB JSR on 4 of 12 PRBs, TDL-C, 15 dB SNR, 30,720 slots (section 27 of the results) |
| Resolution and maps | Hopping data jamming: one jamming estimate per PRB fails on 51% of the slots, shrinkage without any map on none of 30,720. With 16-QAM the U-Net map lowers the block error rate by up to 12.6 percentage points over shrinkage alone and stays within 0.73 of the true map. With QPSK and every pilot jammed, an EVM map raises it by 29 points over shrinkage alone | +9 dB JSR, TDL-C, 15 dB SNR (QPSK) and 18 dB (16-QAM), one decoding attempt (section 27 of the results) |
| Unseen jammer | Pulsed jammer, in no training mix: at most 0.02% block errors with the U-Net map and shrinkage | +9 dB JSR, TDL-C, 15 dB SNR (section 27 of the results) |
| Jammer width | The receiver with the U-Net map loses 1.7%, 10% and 43% of the blocks when 2, 4 and 6 of the 12 scheduled PRBs are jammed, against 68%, 94% and 99% with the baseline receiver. From 8 PRBs on, even a receiver that knows the true channel and jamming power loses more than 80% | Block jammer on pilots and data, +9 dB JSR, QPSK, TDL-C, 8 dB SNR (section 37 of the results) |
| Speed | 0.68 ms per slot to compute the features and run the U-Net | One core of an Apple M1 Pro, 24-PRB allocation; channel estimation, equalization and decoding not included |

These come from a synchronized, single-antenna simulation with known noise power. The rows from
sections 26 and 27 use an earlier U-Net, trained on QPSK and 16-QAM with one DMRS symbol.
[docs/results.md](docs/results.md) gives the operating point of each result and the cases where
the method does less well: multi-tone jammers, 16-QAM without a map, low link margin, and jammers
that cover most of the allocation.

## Quick start

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # uv; for Windows see docs/development.md
git clone https://github.com/erhankarakoca/nr-jamming-localization.git
cd nr-jamming-localization
uv sync --locked
uv run pytest
```

[`notebooks/01_link_walkthrough.ipynb`](notebooks/01_link_walkthrough.ipynb) steps through one
slot. `paper_run` rebuilds the datasets, models and detection results of the earlier paper drafts
on a GPU:

```bash
uv run python -m jamloc.experiments.paper_run --seeds 0 1 2
```

The current paper reads the runs in sections 30, 32, 34 and 36 of the results.
[docs/reproducing.md](docs/reproducing.md) has their commands and those of every other experiment,
and [docs/development.md](docs/development.md) covers Colab, VS Code, the code map and the Overleaf
paper.

## Repository

| Path | Contents |
| --- | --- |
| `src/jamloc/` | Link simulation, features, U-Net, baselines and the map-aware receiver |
| `src/jamloc/experiments/` | One script per experiment and figure |
| `site/` | The project page |
| `tests/` | pytest suite |
| `notebooks/` | One-slot walkthrough and Colab setup |
| `docs/` | Results log, claims register, plans, proposal |

Datasets and checkpoints are not committed: the scripts rebuild them in `data/` and `results/`
from recorded seeds. CPU and GPU runs can draw different samples and train different checkpoints.

## Citation

```bibtex
@misc{karakoca2026jamming,
  author = {Erhan Karakoca and Ali Emre Pusane and {\.I}brahim H{\"o}kelek and Ali G{\"o}r{\c{c}}in},
  title = {Jamming-Aware {5G NR} Uplink Receivers with Per-Cell Power Estimates and Learned Attack Maps},
  year = {2026},
  note = {Paper in preparation},
  url = {https://github.com/erhankarakoca/nr-jamming-localization}
}
```

---

CMPE 581 project, Boğaziçi University, Fall 2026 · Erhan Karakoca
