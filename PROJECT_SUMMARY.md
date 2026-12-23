# Jamming-Aware 5G NR Uplink Receivers with Per-Cell Power Estimates and Learned Attack Maps

**Project summary.** Erhan Karakoca, Department of Electrical and Electronics Engineering, Boğaziçi
University. State of the repository on 18 December 2026 (`main` at commit `56ce593`), updated on
23 December 2026 to the current text of the paper draft `conference-v23.tex` on Overleaf, whose PDF
is in [`docs/paper.pdf`](docs/paper.pdf).

This summary is written for readers with a graduate background in wireless communications. It
states the problem, the method with its equations, the simulation setup, and what is finished and
what is still open. Every number below comes from [`docs/results.md`](docs/results.md) (the
results log, cited by section) or from Table I of the paper draft, and the operating point is
given with it.

| | Status |
| --- | --- |
| Link simulator, features, U-Net detector, baselines | Complete and tested |
| Jamming-aware receiver (pilot weights, excess power, shrinkage, map) | Complete and tested |
| Detection study (Pd, F1, calibration, unseen jammers) | Complete, three training seeds |
| Link-level study (BLER at +9 dB and JSR sweeps, QPSK to 64-QAM) | Complete, three seeds, paired statistics |
| Reference receivers with true power and true channel | Complete (8 December 2026) |
| Comparison with other receivers (Li et al., DMRS only) | Complete (23 December 2026) |
| Paper draft | Version 23, six pages, IEEE conference format, venue not yet chosen |
| Project page with an interactive demonstrator | Online at <https://erhankarakoca.github.io/nr-jamming-localization/> |
| Test suite | 374 tests (`uv run pytest`) |

---

## 1. Problem and Objective

### 1.1 The technical problem

A jammer does not need to cover the whole carrier to disrupt a 5G NR uplink. If it knows the
numerology, the slot timing and the position of the demodulation reference signal (DMRS), it can
put its power only on the pilots, only on the data symbols, or on both. It can stay on a few
physical resource blocks (PRBs), hop between them from one OFDM symbol to the next, or transmit in
pulses. In the simulations of this project, a jammer that transmits 9 dB above the signal on only 4
of the 24 PRBs raises the block error rate (BLER) of a standard PUSCH receiver from below 1% to
between 45 and 92%, depending on the attack (QPSK, 8 dB SNR, one DMRS symbol, Table I).

A standard receiver fails because it assumes that there is no jamming. It trusts jammed pilots,
so the channel estimate of the whole slot is corrupted, and it trusts jammed data symbols, so
wrong bits reach the LDPC decoder with large log-likelihood ratios (LLRs). Pilot jamming is
particularly efficient for the attacker, because one corrupted channel estimate degrades every
data symbol equalized with it.

### 1.2 Research questions

The project asks two questions that earlier work leaves open for the NR uplink.

1. **Resolution.** Must the jamming power be estimated for every OFDM symbol, or is one value per
   PRB enough? An O-RAN radio unit reports interference plus noise as one value per allocated PRB,
   measured on its DMRS. That value misses a jammer that hits only the data. A value per PRB in
   each OFDM symbol (a *cell*) suits any attack but rests on only 12 subcarriers and is noisy.
   Earlier estimators fix this trade-off in advance.
2. **Detection.** Does the receiver need a jamming detector at all? A detector that misses a cell
   leaves it fully trusted, and a detector based on the error vector magnitude (EVM) flags the data
   symbols that a pilot jammer damaged rather than the pilots it attacked.

### 1.3 Approach and hypotheses

The receiver treats jamming as additional noise of unknown power. It estimates that power for
every received value it uses and adds it to the noise variance it assumes. The user equipment (UE)
does not change. The work tests three hypotheses.

- **H1. Adaptive resolution without a detector.** Estimating the jamming power of every cell from
  its excess received power, and pooling these estimates along each PRB with empirical Bayes
  shrinkage, protects decoding whether the jammer stays on its PRBs or moves, without a detector
  or training.
- **H2. Pilot weighting without a threshold.** The energy of the pilot least-squares (LS) values
  outside the delay subspace of the channel reveals the jamming power of each PRB's pilots, and
  weighting the pilots by it protects the LMMSE channel estimate.
- **H3. Where a learned map helps.** A learned map of the attacked cells adds most where the excess
  power of clean cells is itself noisy (16-QAM and 64-QAM), and it must detect jammed pilots, which
  an EVM-based map cannot.

### 1.4 How the objective evolved

The [proposal](docs/proposal.pdf) set out to output, for every PUSCH slot, a binary jamming map
over PRBs and 14 OFDM symbols, and to compare a small U-Net on fused features against threshold
baselines. That detection study is complete (Section 4.1). The results then showed that the map
is most useful when the receiver uses it, so the focus moved to a jamming-aware receiver in which
the map is optional. The current paper draft presents this receiver, and the detection results
support its map stage.

### 1.5 Contributions

1. A per-cell jamming power estimate from the excess received power, stabilized by empirical Bayes
   shrinkage along each PRB. It adapts to fixed and moving jammers without a detector or training
   (jammed QPSK data at +9 dB JSR, BLER from 87% to 9% under a block jammer and from 55% to 2% under
   a hopping one).
2. Threshold-free pilot weighting in the LMMSE channel estimate, driven by the pilot residual
   outside the channel's delay subspace (jammed block of QPSK pilots, BLER from 21% to 3.4%).
3. A compact U-Net attack map (66,553 parameters) that, unlike an EVM map, detects jammed pilots,
   and lowers the BLER of shrinkage by a further 13 to 33 percentage points with 16-QAM and 64-QAM
   when pilots and data are jammed.
4. An exact null distribution of the pilot residual, which gives a constant false-alarm rate (CFAR)
   test, and its extension to decoded data symbols for localization after decoding.

---

## 2. System Model and Methodology

### 2.1 Signal model

The carrier has $B$ PRBs of $M = 12$ subcarriers, and a slot has $L = 14$ OFDM symbols. One PRB in
one OFDM symbol is a *cell* $(b, l)$. The UE sends one layer on $n$ PRBs, with pilots of energy
$E_\mathrm{p}$ on every second subcarrier of one or two DMRS symbols and unit-energy data elsewhere.
With one antenna at each node and all transmitters aligned to the OFDM grid, the gNB receives on
subcarrier $k$ of symbol $l$

$$
y_{k,l} = h_{k,l}\, x_{k,l} + g_{k,l}\, z_{k,l} + w_{k,l},
$$

where $x_{k,l}$ is the UE symbol, $z_{k,l} \sim \mathcal{CN}(0, S_J)$ the jamming signal on the
attacked cells, $h_{k,l}$ and $g_{k,l}$ the unit-power channels of the UE and the jammer, and
$w_{k,l} \sim \mathcal{CN}(0, N_0)$ thermal noise. The SNR is $1/N_0$, and $S_J$ is the
jammer-to-signal ratio (JSR) per jammed resource element.

**Threat model.** The jammer knows the numerology, the slot timing and the DMRS configuration, but
not the data, the channels, the allocation or the detector. It transmits independent Gaussian
samples on a set $\mathcal{C}$ of cells. The attack map and the jamming power that each cell
receives are

$$
Y_{b,l} = \mathbb{I}\{(b,l) \in \mathcal{C}\}, \qquad
J_{b,l} = \frac{S_J\, Y_{b,l}}{M} \sum_{k \in \mathcal{K}_b} |g_{k,l}|^2 .
$$

The label marks the attacked resource, not where its effect shows up. A pilot-only jammer degrades
the EVM of data symbols, yet only its DMRS cells are labelled jammed.

| Attack | Cells jammed |
| --- | --- |
| Block, pilot only | DMRS cells of a block of PRBs |
| Block, data only | Data cells of a block of PRBs |
| Block, pilot + data (partial band) | All cells of a block of PRBs |
| Hopping | A block that moves to a random position in every OFDM symbol |
| Pulsed (held out of training) | Each symbol of the block on with probability 0.5 |
| Every pilot | All DMRS cells of the allocation |
| First DMRS only | Pilots of the first of two DMRS symbols |
| Generalization tests | Scheduling-aware, pilot comb, multi-tone, QPSK waveform, pilot spoofing, neighbor-cell PUSCH |

### 2.2 Receiver pipeline

```mermaid
flowchart LR
  Y["Received grid y"] --> LS["1. LS pilot values"]
  LS --> RES["2. Residual outside the delay subspace"]
  RES --> PW["3. Pilot weights"]
  PW --> CE["4. LMMSE channel estimate"]
  Y --> EX["5. Excess power per cell"]
  CE --> EX
  EX --> SH["6. Empirical Bayes shrinkage"]
  SH --> LLR["7. Scaled LLRs and LDPC decoding"]
  CE --> LLR
  Y -.-> FT["Features P, R, E"]
  FT -.-> DET["U-Net or EVM detector"]
  DET -.-> MAP["Attack map (optional)"]
  MAP -.-> PW
  MAP -.-> SH
```

Steps 1 to 7 run in every slot. The dashed detector branch is optional. When present, its map
restricts the pilot weights and the shrinkage pool to the cells it flags.

### 2.3 Channel estimation and LLRs

The LMMSE interpolator assumes a channel constant over the slot with a uniform power-delay profile
up to $\tau_{\max}$, which gives a known correlation $\mathbf{C}$ across subcarriers. With the
pilot LS values in $\tilde{\mathbf{h}}$ and their noise variances on the diagonal of $\mathbf{Q}$,

$$
\mathbf{F} = \mathbf{C}_\mathrm{ap}\left(\mathbf{C}_\mathrm{pp} + \mathbf{Q}\right)^{-1}, \qquad
\hat{\mathbf{h}} = \mathbf{F}\,\tilde{\mathbf{h}}, \qquad
e_k = 1 - \left[\mathbf{F}\,\mathbf{C}_\mathrm{pa}\right]_{k,k}.
$$

Each data symbol is equalized as $\hat{x}_{k,l} = y_{k,l}/\hat{h}_k$, and the decoder receives
max-log LLRs scaled by the effective noise variance

$$
\nu_{k,l} = \frac{e_k + N_0 + S_{b,l}}{|\hat{h}_k|^2},
$$

where $S_{b,l}$ is the jamming power the receiver assigns to the cell. Assigning $S_{b,l}$ scales
every LLR of the symbol by $(e_k + N_0)/(e_k + N_0 + S_{b,l})$ without changing its sign. At +9 dB
JSR and 15 dB SNR this factor is about 0.005, so the decoder effectively disregards the symbol. The
receiver's task is to choose $S_{b,l}$ for every data cell and a noise variance for every pilot so
that it decodes nearly as well as a receiver that knows $\mathcal{C}$.

### 2.4 Pilot weighting from the delay-subspace residual

The LS value of a pilot is the channel plus a disturbance,

$$
\tilde{h}_p = \frac{y_p}{x_p} = h_p + \frac{g_p z_p + w_p}{x_p}.
$$

A channel with delays up to $\tau_{\max}$ has few degrees of freedom across the allocation (about
$4.32\ \mathrm{MHz} \times 3\ \mu\mathrm{s} \approx 13$ for 12 PRBs), so clean LS values lie close
to the span $\mathbf{U}$ of the leading eigenvectors of $\mathbf{C}_\mathrm{pp}$ (18 of 72, all but
$10^{-6}$ of the trace). The residual of PRB $b$ is the energy outside that span, normalized by its
mean under noise alone,

$$
\mathbf{r} = \tilde{\mathbf{h}} - \mathbf{U}\mathbf{U}^\mathrm{H}\tilde{\mathbf{h}}, \qquad
R_b = \frac{1}{\sigma^2 d_b} \sum_{p \in \mathcal{P}_b} |r_p|^2, \qquad
\mathbb{E}[R_b] \approx 1 + \frac{S}{N_0},
$$

with $\sigma^2 = N_0/E_\mathrm{p}$ and $d_b = \sum_{p \in \mathcal{P}_b}[\mathbf{I} -
\mathbf{U}\mathbf{U}^\mathrm{H}]_{p,p}$. The mean is exact when the whole allocation is jammed. Around
a jammed block of 4 PRBs the projection mixes neighbors, so the factor of $S/N_0$ is 0.95 to 0.99 on
the jammed PRBs and up to 0.07 on the adjacent ones (§39). The receiver turns the residual into the
noise variance of each pilot of the PRB, without a threshold,

$$
q_p = \sigma^2 \max(R_b, 1) = \frac{N_0 + N_0\,[R_b - 1]_+}{E_\mathrm{p}},
$$

and places $q_p$ on the diagonal of $\mathbf{Q}$. Under white Gaussian noise of known power, with
the channel inside the retained span, $R_b$ is a weighted sum of independent exponential variables
whose weights depend only on the allocation and the position of the PRB, not on the channel or the
SNR (`jamloc.theory`). Its exact tail gives the constant false-alarm rate test used by the residual
baseline and by the block test.

### 2.5 Excess power of a cell

The excess power of a resource element is its received power minus the expected signal and noise
power, and the cell estimate is its mean over the PRB,

$$
D_{k,l} = |y_{k,l}|^2 - |\hat{h}_k|^2 - e_k - N_0, \qquad
\tilde{S}_{b,l} = \frac{1}{M}\sum_{k \in \mathcal{K}_b} D_{k,l}.
$$

If the expected channel power is correct on average, $\tilde{S}_{b,l}$ has the target $J_{b,l}$ as
its mean. Even with a perfect channel estimate, the excess power of a clean element fluctuates with
the symbol energy and the noise,

$$
\operatorname{Var}(D_{k,l}) = \kappa\,|h_{k,l}|^4 + 2\,|h_{k,l}|^2 N_0 + N_0^2, \qquad
\kappa = \mathbb{E}\big[|x_{k,l}|^4\big] - 1,
$$

with $\kappa = 0$ for QPSK, 0.32 for 16-QAM and 0.38 for 64-QAM. Clean QAM cells therefore give much
noisier estimates than clean QPSK cells, which is why the map matters most for QAM (H3).

### 2.6 Empirical Bayes shrinkage along each PRB

The data cells of one PRB in a slot form its *row*. The pool $\mathcal{L}_b$ holds the $c$ data
symbols of the row (with a map, only the flagged ones). Its mean and the sampling variance of each
cell estimate are

$$
\bar{S}_b = \frac{1}{c}\sum_{l \in \mathcal{L}_b} \tilde{S}_{b,l}, \qquad
s_{b,l}^2 = \frac{1}{M(M-1)}\sum_{k \in \mathcal{K}_b} \left(D_{k,l} - \tilde{S}_{b,l}\right)^2 .
$$

A random-effects model $\tilde{S}_{b,l} = J_{b,l} + \epsilon_{b,l}$, with the powers of the row
varying around their mean with variance $\tau_b^2$, gives the method-of-moments estimate

$$
\hat{\tau}_b^2 = \left[\frac{1}{c-1}\sum_{l \in \mathcal{L}_b}\left(\tilde{S}_{b,l} -
\bar{S}_b\right)^2 - \frac{1}{c}\sum_{l \in \mathcal{L}_b} s_{b,l}^2\right]_+
$$

and the empirical Bayes estimate

$$
\hat{S}_{b,l} = \left[\bar{S}_b + \alpha_{b,l}\left(\tilde{S}_{b,l} - \bar{S}_b\right)\right]_+,
\qquad \alpha_{b,l} = \frac{\hat{\tau}_b^2}{\hat{\tau}_b^2 + s_{b,l}^2}.
$$

The weight $\alpha_{b,l}$ is the share of a cell's spread that comes from real power differences.
Under a block jammer every weight is near zero and each cell takes the PRB average. Under a hopping
jammer the jammed cells keep most of their own estimate and the clean cells stay near zero. The
data of each row decide the resolution, so nothing is tuned. Because all cells share one channel
estimate, their errors are correlated and the estimator is an approximation.

### 2.7 Attack maps and the U-Net detector

**Using a map.** The pool holds only flagged data cells, unflagged data cells receive
$\hat{S}_{b,l} = 0$, and only the pilots of flagged DMRS cells receive $q_p$. A false alarm with a
small estimate costs little, while a missed cell is trusted as if it were clean.

**Features.** Per cell and in dB, the received power $P$ (mean of $|y|^2/N_0$), the residual $R$
and the decision-directed EVM

$$
E_{b,l} = \frac{\sum_{k \in \mathcal{K}_b} |\hat{x}_{k,l} - \check{x}_{k,l}|^2}
{\sum_{k \in \mathcal{K}_b} \nu_{k,l}},
$$

where $\check{x}_{k,l}$ is the nearest point of the transmitted constellation. Three binary masks
(allocation, DMRS symbols, data symbols) complete six input channels on the 24 × 14 grid.

**Architecture.** A U-Net with two encoder and two decoder stages of 3 × 3 convolutions and skip
connections, 66,553 parameters and 5.45 million multiply-accumulates (MACs) per slot
(`jamloc.model`).

**Training.** One network serves every configuration. It is trained on 240,000 slots that cycle
through 54 combinations of jammer, channel, modulation and number of DMRS symbols, with JSRs from
−15 to +10 dB, using binary cross-entropy weighted by the ratio of clean to jammed cells. The
pulsed jammer is held out. The threshold flags 1% of the clean cells scored on validation data.

**Maps compared.** The U-Net map, the EVM map (threshold on $E_{b,l}$, after Örnek and Kartal), the
classical *block test* (exact or benign-calibrated p-values of PRB statistics on the residual and
the averaged EVM), the *oracle map* $Y_{b,l}$, and a PRB-resolution oracle map. The detection study
also compares a per-cell MLP, a power threshold, an empty-comb test and the residual CFAR test
(`jamloc.baselines`).

**Other receivers.** The receiver of Li et al. (MILCOM 2012) tests the power of every resource element
against a threshold, erases the loud pilots and computes the LLRs of the loud data for an unknown
interference variance. It runs without its decoder feedback. The DMRS-only receiver gives all data of
a PRB the jamming power measured on its DMRS, as an O-RAN radio unit can report it. Both use the
interpolator of this project, and the second also its pilot weights.

**Unrealizable references.** Receiver +P also knows the jamming power of every resource element,
and receiver +H also knows the channel. They bound what better power and channel estimates could
gain.

### 2.8 Extensions implemented beyond the main receiver

- **Data-aided passes** (`jamloc.recovery`). After a failed CRC, the decoder's a posteriori LLRs
  turn data cells the map calls clean into extra pilots, and the slot is decoded again (up to three
  passes). This targets the case where every pilot is jammed.
- **Localization after decoding.** Once a block decodes, every data symbol is known. A
  leave-one-out linear prediction in time gives residuals whose normalized cell energy is
  Gamma(12, 1/12) without jamming, an exact 1% test on every scheduled cell whatever the attack's
  shape (`experiments.decoded_map`).
- **Noise-power estimation** from the empty DMRS comb (`jamloc.noise`), a multi-slot residual
  average, and refinement options (`refine`, `renoise`, `cellwise`) of the map-aware receiver.

### 2.9 Complexity

The pilot weights change every slot, so the interpolator must be recomputed. For 12 PRBs, 21
eigenvectors keep all but $10^{-9}$ of the trace of $\mathbf{C}$, and the interpolator is computed
from a 21 × 21 system (8 times fewer MACs than the full solve with one DMRS symbol, 29 times fewer
with two). Steps 1 to 6 then need 0.45 million real MACs per slot of 12 PRBs with one DMRS symbol
and 0.60 million with two, counted as in 3GPP TR 38.843. For comparison, LDPC decoding of the same
slot passes 0.61 million edge messages. The BLER results use the full solve.

---

## 3. Experimental and Simulation Setup

### 3.1 Tools and hardware

| Item | Value |
| --- | --- |
| Link-level simulator | Sionna 2.2 PHY (`sionna-no-rt`), PyTorch backend (torch 2.15), Python 3.12 locally |
| Environment | `uv` with a locked environment, the same code on CPU (macOS, Windows, Linux) and CUDA (Colab) |
| Hardware | MacBook Pro M1 Pro (CPU runs, all figures, timing), Google Colab T4 and L4 GPUs, an RTX 4070 laptop GPU |
| Reproducibility | Datasets and checkpoints are not committed. Scripts rebuild them from recorded seeds (`docs/reproducing.md`) |
| Code | `src/jamloc/` (20 modules), `src/jamloc/experiments/` (30 experiment and figure scripts), 374 tests |

| Module | Role |
| --- | --- |
| `config.py`, `ue.py`, `jammer.py`, `link.py` | Simulation parameters, PUSCH transmitter and allocation, resource-selective jammer, end-to-end slot |
| `receiver.py` | Baseline PUSCH receiver written out step by step |
| `features.py`, `dataset.py`, `noise.py` | Per-cell features P, R, E, labelled datasets from fixed seeds, assumed and estimated noise power |
| `model.py`, `train.py`, `evaluate.py`, `metrics.py` | U-Net, training with the best validation epoch, Pd and F1 evaluation |
| `baselines.py`, `theory.py` | Threshold detectors and block test, exact law of the residual |
| `recovery.py` | Map-aware receiver (pilot weights, excess power, shrinkage, data-aided passes, references) |
| `plotting.py`, `paper.py`, `site/` | Figure style, paper synchronization, project page |

### 3.2 Link and channel parameters

| Parameter | Value |
| --- | --- |
| Carrier | 24 PRBs (288 subcarriers), 30 kHz subcarrier spacing, normal cyclic prefix, 14 OFDM symbols per slot |
| Simulation domain | Frequency domain, per resource element, synchronized to the slot grid |
| PUSCH | Single layer, single antenna at UE, gNB and jammer, DMRS type 1 (comb 2), front-loaded in symbol 2, optional second DMRS in symbol 11 |
| Allocation | Paper runs use PRBs 6 to 17 (12 PRBs). Detection datasets draw a contiguous allocation of 6 to 24 PRBs per batch |
| Modulation and coding | NR LDPC. QPSK MCS 5 (rate about 0.37), 16-QAM MCS 13, 64-QAM MCS 17 |
| SNR | 8 dB (QPSK), 15 dB (16-QAM), 18 dB (64-QAM) in the paper, where the baseline BLER is below 1% without jamming. Detection datasets draw SNR from 5 to 25 dB |
| Channels | 3GPP TDL-C (300 ns) and TDL-A (100 ns) at 3.5 GHz, up to 3 m/s. Robustness tests with 1000 ns delay spread and 30 m/s |
| Receiver assumptions | Known noise power (unless stated), $\tau_{\max} = 3\ \mu$s |
| Jammer | Gaussian, a block of 4 PRBs in the paper, and 2 to 12 PRBs in its width sweep and in the detection datasets, JSR from −15 to +10 dB in training and −9 to +9 dB in the BLER sweeps |

The proposal listed an FFT size of 512. The link is simulated per resource element on the
288-subcarrier grid, so no time-domain FFT is modelled.

### 3.3 Datasets and Monte Carlo protocol

- **Detection reference datasets.** 40,000 training, 5,000 validation and 31,000 test slots (test
  grid over JSR −15 to +9 dB), plus a 16,200-slot scheduling-aware test set, all from separate seed
  ranges. Later rounds add generalization grids (hopping, pilot comb, long delay, 30 m/s, 16-QAM,
  pulsed, multi-tone, spoofing, neighbor cell).
- **General training.** 120,000 / 15,000 slots over 18 conditions (results §26), then the single
  paper U-Net on 240,000 slots over 54 conditions (results §30).
- **BLER runs.** For each of three U-Net training seeds, all receivers decode the same slots, each
  until 70 block errors or 10,240 slots per point. Gains between receivers are paired over the
  slots both decoded, with Newcombe 95% confidence intervals for paired proportions. BLER points
  carry Wilson intervals.

### 3.4 Evaluation metrics

| Level | Metric |
| --- | --- |
| Detection | Probability of detection Pd at a 1% per-cell false-alarm target against JSR, per attack. Cell-level and PRB-level F1, achieved false-alarm rate. Bootstrap intervals over batches |
| Calibration | Measured false-alarm rate of the residual tests against the analytic level (0.1%, 1%, 10%) |
| Link | BLER (and BER) of the protected and unprotected link, paired differences in percentage points |
| Cost | Parameters, real MACs per slot (3GPP TR 38.843 counting), CPU latency including feature extraction |

---

## 4. Completed Results and Work in Progress

### 4.1 Completed and verified results

**Detection (results §17.1 and §26, three seeds).**

| Detector | Cell-level F1 (all attacks) | Note |
| --- | --- | --- |
| U-Net, fused P+R+E | 0.952 at 1.15% false alarms | Residual adds +0.18 Pd on weak pilot jamming (−15 dB) |
| U-Net, power only / EVM only | 0.914 / 0.765 | EVM alone reaches pilot-attack F1 0.44 |
| Block test (classical, no training) | 0.868 | Best non-learned detector |
| Per-cell MLP of the same size | 0.707 | Spatial context, not capacity, explains the U-Net's lead |
| EVM threshold / power threshold | 0.314 / 0.132 | EVM sees no jammed pilot |

- General training lifts F1 to 0.92 to 0.97 on hopping, pilot-comb, 1000 ns, 30 m/s and 16-QAM
  grids, with 0.4 to 1.5% false alarms, and to 0.82 on the pulsed jammer it never saw (§26).
- The single paper U-Net reaches F1 0.91 to 0.98 in every trained configuration and flags at most
  about 2% of clean cells. On the unseen pulsed jammer, F1 falls to 0.77 and 0.78 (paper §III-E).
- The analytic 1% residual threshold gives 0.95 to 1.05% measured false alarms on benign TDL-A and
  TDL-C slots, and the decoded-data residual gives 0.96 to 1.01% (§23).
- **Detection before damage.** At 15 dB SNR on TDL-C and a 1% slot false-alarm target, 90% slot
  detection comes at least 8.6 dB of JSR before the unprotected BLER reaches 10% (95% interval 7.3
  to 9.1 dB). The margin shrinks to 3.5 dB at 8 dB SNR and turns negative (−6.1 dB) at 5 dB, where
  the link has little margin of its own (§17.6).

**Link level, BLER (%) at +9 dB JSR (paper Table I, `results/v24` and `results/v25`).** QPSK at 8 dB
SNR, one DMRS symbol unless stated, three seeds pooled. The column with the true power is not in the
paper's table (§36).

| Jammer, target | Baseline | Li et al. (2012) | DMRS only | No map, shrinkage | U-Net map | Oracle map | + true power | + true channel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Block, pilot | 44.9 | 29.8 | 10.1 | 3.54 | 2.72 | 2.72 | 2.15 | 0.06 |
| Block, data | 88.5 | 66.4 | 87.2 | 8.76 | 8.07 | 8.07 | 7.45 | 4.72 |
| Block, pilot + data | 92.2 | 67.2 | 16.0 | 12.4 | 11.0 | 10.6 | 9.80 | 5.92 |
| Hopping, data | 57.3 | 16.9 | 56.5 | 2.12 | 1.51 | 1.45 | 1.39 | 0.78 |
| Hopping, pilot + data | 79.2 | 47.5 | 80.2 | 8.00 | 5.53 | 5.23 | 4.41 | 0.52 |
| Pulsed, pilot + data (unseen) | 65.1 | 29.4 | 31.1 | 3.30 | 3.25 | 2.70 | 2.40 | 0.57 |
| Every pilot | 90.1 | 93.5 | 96.9 | 52.1 | 49.3 | 48.6 | 43.6 | 0.17 |
| Two DMRS, first DMRS only | 15.6 | 0.42 | 2.88 | 0.14 | 0.12 | 0.12 | 0.12 | 0.04 |
| 16-QAM, hopping, pilot + data | 99.0 | 91.4 | 98.2 | 34.1 | 19.2 | 17.3 | 16.1 | 2.68 |
| 64-QAM, hopping, pilot + data | 99.2 | 93.8 | 99.2 | 48.8 | 15.6 | 14.3 | 13.1 | 1.69 |

What the table and the JSR sweeps establish:

- **H1 holds for QPSK.** With jammed data, adding the jamming estimate to the pilot weights lowers
  the BLER from 87% to 8.8% under a block jammer and from 55% to 2.1% under a hopping one. Under
  hopping, one estimate per PRB fails on 60% of the blocks. When hopping also hits the pilots, even
  an oracle map that flags whole PRBs leaves the PRB average at 71% (`results/v14/numbers.md`), so
  pooling cells that receive different powers is the harm. Without any map, shrinkage stays within
  2.8 percentage points of the oracle map under QPSK hopping. With QPSK the unpooled cell estimate is
  within 0.8 points of shrinkage. Pooling pays off under a block jammer on pilots and data, by 13
  points with 16-QAM and 22 points with 64-QAM (§39).
- **H2 holds unless every pilot is jammed.** Against a jammed block of pilots, the LMMSE
  interpolator alone lowers the BLER from 45% to 21% (it passes on about 26% of the jamming energy
  against 49% for the baseline estimator, §33), and the pilot weights bring it to 3.4%. With two
  DMRS symbols and a jammer on the first only, the weights favor the clean symbol and reach 0.13%.
- **H3 holds.** With QPSK and one DMRS symbol, the U-Net map gains only 0.8 to 2.5 points under block
  and hopping attacks that hit the pilots. With QPSK it stays within 0.7 points of the oracle map.
  With pilots and data jammed it lowers the BLER of shrinkage by 13 to 15 points with 16-QAM and 28
  to 33 points with 64-QAM, and stays within 3 points of the oracle map at every tested JSR. An EVM
  map raises the BLER under pilot-only block jamming by 17 points, and the block test fails on 25%
  under block pilot + data jamming. In Table I the U-Net map never does worse than shrinkage without
  a map.
- **Power is estimated almost as well as it could be.** Knowing the true jamming power gains at
  most 0.8 points with QPSK and 2.3 with QAM (except when every pilot is jammed). Knowing the
  channel as well lowers the BLER of the oracle map by up to 15 points under hopping and by 27 to 48
  points when every pilot is jammed.
  The channel estimate under jammed pilots costs more than the power estimate. With only a block of
  data jammed, the lost data dominate (4.7% with the true channel against 8.1%).
- **It beats the closest published receiver** (Li et al., a power test on every resource element) in
  every row, for example 1.5 to 11% against 17 to 67% with QPSK unless every pilot is jammed (§38).
- **Measuring the jamming on the DMRS only is not enough.** A receiver that gives all data of a PRB
  the jamming power of its DMRS comes close under a QPSK block jammer on pilots and data (16% against
  11%), but it loses 87% of the blocks when only the data are jammed and 57 to 80% under hopping (§39).
- **Data-aided passes** cut the BLER when every pilot is jammed, from 39.3% to 24.4% at +9 dB and
  15 dB SNR (U-Net map) and from 50.9% to 31.1% at 8 dB, within 0.3 points of the oracle map (§21).
- **Localization after decoding** keeps its 1% design false-alarm rate on every grid and reaches F1
  0.88 on hopping and pulsed jammers, where the nominal U-Net reaches 0.60 and 0.64 (§23).
- **Cost.** The receiver without a map adds 0.45 million MACs per slot. In this Python
  implementation it runs 8% slower than the baseline receiver (21.3 against 19.7 ms per slot, of
  which LDPC decoding takes 18 ms). The U-Net's features and frozen forward pass take 0.84 ms on
  one M1 Pro core, more than the 0.5 ms slot (§31).

**Deliverables.** Paper draft `conference-v23.tex` (six pages, IEEE conference format) on
Overleaf. A results log with 39 sections, a claims register that traces every claim to its
evidence, a reproduction guide, and the project page with an interactive receiver demonstrator.

### 4.2 Scope of the verified results

All results come from a synchronized, single-antenna, single-layer, frequency-domain simulation
with low mobility (channel constant over a slot), one MCS per modulation, a Gaussian jammer and,
unless stated, a known noise power. There are no over-the-air measurements. The detection
datasets contain only 190 distinct allocations, so test allocations repeat training ones (channel
and jammer draws do not).
CPU and GPU runs draw different random slots, so the true-power and true-channel curves of six
sweep panels are not paired with the other curves of the same figure (§36).

### 4.3 Open problems and next steps

Ordered by how much each limits the current results.

1. **Every pilot jammed.** No clean pilot remains. Every realizable receiver of Table I fails on at
   least 48.6% of the blocks at +9 dB with one DMRS symbol (27.5% with two), and the data-aided
   passes still leave 31% at 8 dB SNR. The true-channel reference fails on only 0.17%, so the
   remaining loss is channel estimation. The next step is to fold the data-aided passes into the
   main receiver and study semi-blind channel estimation.
2. **Channel estimation under partial pilot jamming.** Even with the oracle map and the true power,
   the true channel still gains 11 to 13 points under QAM hopping. The next step is data-aided channel
   refinement for QAM and a better prior than the uniform delay profile.
3. **Unknown noise power.** The paper assumes a known $N_0$. With $N_0$ estimated from the empty
   DMRS comb, whole-allocation pilot jamming contaminates the estimate (oracle-map BLER 54% against
   4.1% with the true $N_0$ at +3 dB, §18.4). The next step is a noise estimate robust to pilot jamming
   and a mismatch study.
4. **Multiple antennas.** Spatial suppression of the jammer is not modelled. The next step is to extend the
   residual and the shrinkage to a multi-antenna receiver.
5. **Delay spread beyond $\tau_{\max}$ and mobility.** A 1000 ns delay spread inflates the residual
   (62.9% false alarms at the 1% level, §23), and recovery assumes a channel constant over the slot.
   The next step is an adaptive $\tau_{\max}$ per UE and time-varying channel estimation.
6. **Harder or unseen jammers.** A jammer that sends the pilot sequence on 4 PRBs leaves a gain of
   only 5 points (56% against 61% BLER, §38). Multi-tone jammers (U-Net F1 0.77, exact post-decoding tests
   0.59), pilot spoofing (U-Net F1 0.03), and jammers that cover most of the allocation (38% BLER
   with 8 of 12 PRBs jammed at +3 dB, §22) remain weak points.
7. **Real-time operation.** The U-Net exceeds the 0.5 ms slot on one CPU core, and the end-to-end
   latency of the low-rank receiver has not been measured. The next step is timing on an accelerator and a
   pipelined implementation.
8. **Ideas not yet tested.** The U-Net score as a prior for shrinkage instead of a hard map, other
   MCSs and link adaptation, asynchronous jammers, and the slot-level sliding-window BLER detector
   of the proposal (scoped out of the course timeline).
9. **Publication.** Choose a venue and submit.

---

### Where to look

- [`README.md`](README.md) for an overview and quick start.
- [`docs/results.md`](docs/results.md) for every experiment with its operating point.
- [`docs/reproducing.md`](docs/reproducing.md) for the command behind every table and figure.
- [`docs/claims-register.md`](docs/claims-register.md) for the evidence behind each claim.
- [`docs/paper.pdf`](docs/paper.pdf) for the paper draft.
- [`docs/proposal.pdf`](docs/proposal.pdf) for the original proposal.
