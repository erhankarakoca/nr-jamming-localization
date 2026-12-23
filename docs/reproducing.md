# Reproducing the results

The experiments write to `data/` and `results/` by default; set `JAMLOC_DATA_DIR` or
`JAMLOC_RESULTS_DIR` to put them elsewhere. Run times depend on the hardware and the run settings. The section numbers
below point to [`results.md`](results.md), which records what each run found and the settings it
used. CPU and GPU runs can draw different samples and train different checkpoints.

## The whole pipeline

`paper_run` builds what the earlier paper drafts read. It generates any missing datasets and checkpoints, then
runs the detection, theory, margin, figure and archive stages, and packs `results/paper_run.zip`.
Data generation and training are meant for a GPU (Colab). The datasets have seven features
(including the empty-comb power) and most grid splits use 16-slot batches.

```bash
uv run python -m jamloc.experiments.paper_run --seeds 0 1 2
```

Recovery, the DMRS comparison and the latency benchmark are not part of it (see below). The current
paper, `conference-v9.tex`, reads the general training runs (section 26) and the paper v9 runs
(section 27) at the end of this file.

`full_run` is the earlier reference run (results.md §§3, 4 and 6). It trains four variants per
seed and builds `results/full_run.zip` with evaluation tables and plots, models and loss
histories, recovery curves for both channels (first detector seed) and the figures. The last
cell of [`notebooks/colab_setup.ipynb`](../notebooks/colab_setup.ipynb) runs it on Colab.

```bash
uv run python -m jamloc.experiments.full_run --seeds 0 1 2
```

## Single stages

Use the pipelines above for the reference settings, including their simulation batch sizes.

```bash
for s in train val test sched; do uv run python -m jamloc.dataset --split $s; done
uv run python -m jamloc.train --variant all --epochs 15 --seeds 0 1 2
uv run python -m jamloc.evaluate --split test                   # mean +- std over seeds
uv run python -m jamloc.evaluate --split sched                  # scheduling-aware jammer
uv run python -m jamloc.evaluate --split test --snr-db 15 25    # one SNR range only
uv run python -m jamloc.experiments.figures                     # explanatory figures + gallery
```

On Windows PowerShell, run the dataset loop as
`foreach ($s in "train","val","test","sched") { uv run python -m jamloc.dataset --split $s }`.

Figures are written as PDF (paper) and PNG (slides). `results/figures/index.html` shows each one
with a caption saying what it shows.

## Decoding with the map (§§6, 17.9, 18.3, 21)

The recovery experiment compares the standard receiver with receivers that use the jamming map.
Its LMMSE solves run on the CPU, so once `paper_run` has produced the models and `val`, run the
seeds as separate processes on a multi-core machine.

The recovery experiment takes its U-Net map from the general U-Net of section 26 by default. The
results before section 27 used the U-Net trained on the nominal mix, so the commands that repeat
them pass `--unet nominal`.

```bash
uv run python -m jamloc.experiments.recovery --unet nominal --channel C --seeds 0 1 2              # nominal jammer
uv run python -m jamloc.experiments.recovery --unet nominal --channel C --jammer pulsed --seeds 0 1 2
uv run python -m jamloc.experiments.recovery --unet nominal --channel C --jammer hopping --seeds 0 1 2
uv run python -m jamloc.experiments.recovery --unet nominal --channel C --snr-db 8 --seeds 0 1 2   # low-SNR case
uv run python -m jamloc.experiments.recovery --unet nominal --channel A
```

**What decoding does to the jammed bits (§19).** Wrong bits before decoding and the weight the
decoder gets on them, per receiver, for the showcase batches:

```bash
uv run python -m jamloc.experiments.decoding_bits               # results/site/decoding_bits.csv
```

**Jammer width (§22).** The runs above jam 4 of the 12 scheduled PRBs. `--jam-prb N` jams N PRBs
and writes `recovery_C_jam<N>` files. `experiments.width_sweep` then plots BLER against the width,
and the detector's Pd against the width of the test split's jammer blocks
(`results/width_sweep/`). The runs read the checkpoints through a `models` link in that folder
(`results/width_sweep/models` pointing to `results/models`).

```bash
JAMLOC_RESULTS_DIR=results/width_sweep uv run python -m jamloc.experiments.recovery --unet nominal --channel C \
    --jsr-db -3 3 9 --seeds 0 --max-mc-iter 25 --jam-prb 8 --attacks pilot data partial \
    --receivers standard lmmse p_r_e_soft p_r_e_soft_da true_soft true_soft_da
uv run python -m jamloc.experiments.width_sweep            # detection part, then the BLER figure
```

## Further studies

These reuse the nominal datasets and checkpoints where they can, and train what is missing.

```bash
# The link without a detector (§1) and the features (§2)
uv run python -m jamloc.experiments.ber_bler --channel C        # BER/BLER vs JSR (also --channel A)
uv run python -m jamloc.experiments.ber_bler --channel C --benign   # BLER vs SNR, no jammer
uv run python -m jamloc.experiments.feature_maps                # example feature maps

# Size and latency (§§5, 17.8); measure latency on the target CPU, not on Colab
uv run python -m jamloc.experiments.size_sweep                  # narrower U-Nets: train + evaluate (GPU)
uv run python -m jamloc.experiments.size_sweep --latency        # their CPU latency
uv run python -m jamloc.experiments.latency                     # CPU latency per slot, one thread

# The residual's theory (§8) and averaging it over several slots (§14)
uv run python -m jamloc.experiments.residual_theory             # analytic threshold and Pd vs simulation
uv run python -m jamloc.experiments.multislot                   # K-slot average: theory vs checks

# Unseen conditions and retraining (§§9, 10, 15)
uv run python -m jamloc.experiments.generalization              # long delays, 30 m/s, QPSK jammer, comb and hopping grids (GPU)
uv run python -m jamloc.experiments.robust_training             # retrain on mixed channels (GPU)
uv run python -m jamloc.experiments.attack_training --seeds 0 1 2   # retrain on a mix of attacks

# Baselines and calibration (§§11, 13)
uv run python -m jamloc.train --variant fused --arch pixel --epochs 15 --seeds 0 1 2   # per-cell MLP
uv run python -m jamloc.train --variant fused --epochs 15 --seeds 0 1 2 --noise-jitter-db 1
uv run python -m jamloc.evaluate --split test                   # adds the block test, MLP and jittered U-Net
uv run python -m jamloc.experiments.calibration                 # false alarms vs SNR and noise-estimate error
uv run python -m jamloc.experiments.calibration --estimator     # with the per-slot noise estimate

# Detection before damage (§§12, 17.6); needs the ber_bler runs
uv run python -m jamloc.experiments.detection_margin            # slot-level Pd vs unprotected BLER
uv run python -m jamloc.experiments.detection_margin --snr-db 15 11 8 5   # margin as the spare margin shrinks

# Intervals (§18) and a neighbor-cell interferer (§17.7)
uv run python -m jamloc.experiments.intervals                   # bootstrap intervals, paired differences, PRB-level F1
uv run python -m jamloc.experiments.neighbor                    # synchronized neighbor-cell UE
```

**One versus two DMRS symbols (§20).** This reuses the nominal test data and checkpoints from
`paper_run`, generates the missing two-DMRS splits, trains the matching P+R+E and P+E models and
writes detection and BLER tables to `results/dmrs_count/`.

```bash
uv run python -m jamloc.experiments.dmrs_count --seeds 0 1 2 --batch-size 64 --batches 25
uv run python -m jamloc.experiments.dmrs_count --small
```

**Known-symbol residuals after decoding and the refining receiver (§23).** Each command runs on
the checkpoints of `paper_run`. The recovery runs write per-seed CSVs, so seeds can run as
parallel processes; `--plot-only` then pools them and writes the paired differences.

```bash
# The null laws of both residuals, including long delays and 30 m/s (calibration panel)
uv run python -m jamloc.experiments.residual_theory --only-decoded --decoded-slots 2048

# Localization after decoding on replayed test grids, then the pooled table
for split in test sched combjam qpskjam neighbor hopjam pulsejam tonejam spoofjam spoofpart; do
  uv run python -m jamloc.experiments.decoded_map --split $split --seed 0 --per-point 8 --refine
done
uv run python -m jamloc.experiments.decoded_map --table results/decoded_map/*_refine.csv
uv run python -m jamloc.experiments.figures --only after_decoding

# Receivers with per-cell estimates and refining passes (TDL-C, 15 dB SNR, one seed per process)
RX="standard p_r_e_soft p_r_e_cell p_r_e_full true_soft true_cell true_full cell_soft cell_full p_r_e_soft_da true_soft_da"
uv run python -m jamloc.experiments.recovery --unet nominal --channel C --seeds 0 --attacks none pilot data partial \
    --jsr-db -15 9 --max-mc-iter 25 --receivers $RX
uv run python -m jamloc.experiments.recovery --unet nominal --channel C --seeds 0 --attacks pilot_whole_allocation \
    --jsr-db 3 9 --max-mc-iter 25 --receivers $RX
uv run python -m jamloc.experiments.recovery --unet nominal --channel C --seeds 0 --jammer hopping --jsr-db 9 \
    --max-mc-iter 25 --receivers $RX
uv run python -m jamloc.experiments.recovery --unet nominal --channel C --seeds 0 --noise-estimate comb \
    --attacks pilot_whole_allocation partial --jsr-db 3 9 --max-mc-iter 25 \
    --receivers standard p_r_e_soft p_r_e_soft_da p_r_e_full true_soft true_full cell_soft cell_full
uv run python -m jamloc.experiments.recovery --unet nominal --channel C --snr-db 18 --mcs 13 --seeds 0 \
    --attacks none pilot data partial --jsr-db 3 9 --max-mc-iter 25 --target-block-errors 200 \
    --receivers standard lmmse true_soft true_cell cell_soft
```

**Shrinkage of the jamming estimate (§24).** The same commands with the shrinkage receivers. A
receiver added to a run with the same seed, cases and JSR grid decodes the same slots, so new rows
can be merged with earlier ones (`--receivers` replaces only their rows in the saved CSV).

```bash
SH="p_r_e_soft p_r_e_shrink p_r_e_shrink_full true_shrink_full cell_shrink_full"
uv run python -m jamloc.experiments.recovery --unet nominal --channel C --seeds 0 --attacks none pilot data partial \
    --jsr-db -15 9 --max-mc-iter 25 --receivers $SH
uv run python -m jamloc.experiments.recovery --unet nominal --channel C --seeds 0 --attacks pilot_whole_allocation \
    --jsr-db 3 9 --max-mc-iter 25 --receivers $SH p_r_e_shrink_da true_shrink cell_shrink
for jammer in hopping pulsed; do
  uv run python -m jamloc.experiments.recovery --unet nominal --channel C --seeds 0 --jammer $jammer --jsr-db 9 \
      --max-mc-iter 25 --receivers $SH p_r_e_shrink_da
done
uv run python -m jamloc.experiments.recovery --unet nominal --channel C --seeds 0 --noise-estimate comb \
    --attacks pilot_whole_allocation partial --jsr-db 3 9 --max-mc-iter 25 \
    --receivers p_r_e_soft_da p_r_e_shrink_full true_shrink_full cell_shrink_full
# 8 dB SNR ablation (per-PRB, per-cell and shrinkage, with channel or refining passes)
uv run python -m jamloc.experiments.recovery --unet nominal --channel C --snr-db 8 --seeds 0 \
    --attacks partial pilot_whole_allocation --jsr-db 3 --max-mc-iter 25 \
    --receivers p_r_e_soft_da p_r_e_refine_prb p_r_e_cell_da p_r_e_full p_r_e_shrink_da \
    p_r_e_shrink_full true_soft true_shrink
# 16-QAM
uv run python -m jamloc.experiments.recovery --unet nominal --channel C --snr-db 18 --mcs 13 --seeds 0 \
    --attacks none pilot data partial --jsr-db 3 9 --max-mc-iter 25 --target-block-errors 200 \
    --receivers true_soft true_cell true_shrink cell_soft cell_shrink
```

**Resolution of the jamming estimate (§25).** Each run adds the study's receivers to the slots
of the §24 runs (same seed, cases and JSR grid), with `lmmse` and `p_r_e_shrink` as canaries. One
results folder per case, three seeds per folder, then merge and pool. Each folder reads the
checkpoints through a `models` link (`results/res_study/<case>/models` pointing to `results/models`).

```bash
NEW="nomap_prb nomap_prb2 nomap_prb4 nomap_cell nomap_shrink evm_prb evm_cell evm_shrink p_r_e_prb2 p_r_e_prb4"
run() { JAMLOC_RESULTS_DIR=results/res_study/$1 uv run python -m jamloc.experiments.recovery --unet nominal \
    --channel C --seeds $2 --max-mc-iter 25 "${@:3}"; }
for s in 0 1 2; do
  run nom $s --attacks none pilot data partial --jsr-db -15 9 \
      --receivers $NEW true_prb_shrink true_shrink lmmse p_r_e_shrink
  run whole $s --attacks pilot_whole_allocation --jsr-db 3 9 --receivers $NEW lmmse p_r_e_shrink
  run hop $s --jammer hopping --jsr-db 9 --receivers $NEW true_prb_shrink lmmse p_r_e_shrink
  run pulse $s --jammer pulsed --jsr-db 9 \
      --receivers $NEW true_prb_shrink true_shrink lmmse p_r_e_shrink
done
# 16-QAM on the slots of the §24 16-QAM run (seeds 0 and 1)
for s in 0 1; do
  run qam16 $s --snr-db 18 --mcs 13 --attacks none pilot data partial --jsr-db 3 9 \
      --target-block-errors 200 --receivers nomap_prb nomap_prb2 nomap_prb4 nomap_cell \
      nomap_shrink true_prb_soft true_prb_shrink p_r_e_soft p_r_e_shrink evm_shrink lmmse true_shrink
done
# Merge with the §24 runs (every shared receiver must have the same counts), then pool and pair
M=results/res_study/merged/recovery
uv run python -m jamloc.experiments.resolution merge $M results/receiver_v7/recovery \
    results/res_study/{nom,whole,hop,pulse,qam16}/recovery
for j in nominal hopping pulsed; do
  JAMLOC_RESULTS_DIR=results/res_study/merged uv run python -m jamloc.experiments.recovery --unet nominal \
      --channel C --jammer $j --plot-only
done
JAMLOC_RESULTS_DIR=results/res_study/merged uv run python -m jamloc.experiments.recovery --unet nominal \
    --channel C --snr-db 18 --mcs 13 --plot-only
uv run python -m jamloc.experiments.resolution table $M
uv run python -m jamloc.experiments.resolution table $M --qam
# JSR sweeps (new slots) and their figure
SW="standard lmmse nomap_prb nomap_shrink p_r_e_soft p_r_e_shrink evm_shrink true_shrink"
for s in 0 1 2; do
  run sweep_hop $s --jammer hopping --jsr-db -9 -6 -3 0 3 6 9 --receivers $SW
  run sweep_nom $s --attacks pilot partial --jsr-db -9 -6 -3 0 3 6 9 --receivers $SW
done
uv run python -m jamloc.experiments.resolution sweep results/res_study/sweep_nom/recovery \
    results/res_study/sweep_hop/recovery --out results/res_study/resolution_sweep
# 16-QAM under hopping and QPSK at 8 dB SNR (three seeds each)
for s in 0 1 2; do
  run qamhop $s --snr-db 18 --mcs 13 --jammer hopping --jsr-db 3 9 --target-block-errors 200 \
      --receivers standard nomap_prb nomap_cell nomap_shrink p_r_e_soft p_r_e_shrink true_soft \
      true_cell true_shrink true_prb_shrink
  run abl8 $s --snr-db 8 --attacks partial pilot_whole_allocation --jsr-db 3 --receivers \
      nomap_prb nomap_cell nomap_shrink p_r_e_soft p_r_e_cell p_r_e_shrink true_cell true_soft true_shrink
  run hop8 $s --snr-db 8 --jammer hopping --jsr-db 3 --receivers standard nomap_prb nomap_cell \
      nomap_shrink p_r_e_soft p_r_e_cell p_r_e_shrink true_soft true_cell true_shrink true_prb_shrink
done
# abl8 decodes the slots of the §24 8 dB ablation (canaries true_soft and true_shrink)
uv run python -m jamloc.experiments.resolution merge results/res_study/merged8/recovery \
    results/receiver_v7/ablation8/recovery results/res_study/abl8/recovery
JAMLOC_RESULTS_DIR=results/res_study/merged8 uv run python -m jamloc.experiments.recovery --unet nominal \
    --channel C --snr-db 8 --plot-only
JAMLOC_RESULTS_DIR=results/res_study/hop8 uv run python -m jamloc.experiments.recovery --unet nominal \
    --channel C --snr-db 8 --jammer hopping --plot-only
JAMLOC_RESULTS_DIR=results/res_study/qamhop uv run python -m jamloc.experiments.recovery --unet nominal \
    --channel C --snr-db 18 --mcs 13 --jammer hopping --plot-only
# The estimates on one hopping slot
uv run python -m jamloc.experiments.figures --only jamming_estimates
```

**General training (section 26).** The experiment generates the missing splits, trains the
nominal, general and no-long-delay U-Nets with three seeds and evaluates them on eight test grids.
The decoding runs then put the general U-Net's map next to no map, the nominal U-Net and the true
map. These runs pass `--unet nominal`, so the `p_r_e_*` receivers use the nominal U-Net and the
`gen_*` receivers use the general one. With `--receivers` the recovery script loads only the
detectors those receivers use.

```bash
uv run python -m jamloc.experiments.general_training --seeds 0 1 2
uv run python -m jamloc.train --variant no_residual --seeds 0 1 2 --epochs 15
RX="standard nomap_shrink p_r_e_soft p_r_e_shrink gen_soft gen_shrink true_shrink"
run() { mkdir -p results/gen_recovery/$1 && ln -sfn "$PWD/results/models" results/gen_recovery/$1/models
  JAMLOC_RESULTS_DIR=results/gen_recovery/$1 uv run python -m jamloc.experiments.recovery --unet nominal \
    --channel C --seeds $2 --max-mc-iter 25 --receivers $RX "${@:3}"; }
for s in 0 1 2; do
  run hop $s --jammer hopping --jsr-db 9
  run whole $s --attacks pilot_whole_allocation --jsr-db 3 9
  run nom $s --attacks none pilot data partial --jsr-db 9
  run qam16 $s --snr-db 18 --mcs 13 --attacks none pilot data partial --jsr-db 3 9 \
    --target-block-errors 200
  run qamhop $s --snr-db 18 --mcs 13 --jammer hopping --jsr-db 3 9 --target-block-errors 200
done
uv run python -m jamloc.experiments.general_training --decoding results/gen_recovery
```

**Paper v9 (section 27).** Every result of `conference-v9.tex` comes from these runs with the general
U-Net, which is the default of the recovery experiment. Each seed runs until 70 block errors or
160 batches of 64 slots, so a point pooled over three seeds has at least 210 block errors or 30 720 slots.

```bash
V9="--channel C --target-block-errors 70 --max-mc-iter 160"
run() { mkdir -p results/v9/$1 && ln -sfn "$PWD/results/models" results/v9/$1/models
  JAMLOC_RESULTS_DIR=results/v9/$1 uv run python -m jamloc.experiments.recovery $V9 --seeds $2 "${@:3}"; }
QPSK="standard lmmse nomap_prb nomap_cell nomap_shrink evm_prb evm_cell evm_shrink p_r_e_soft p_r_e_cell p_r_e_shrink true_prb_soft true_prb_shrink true_soft true_cell true_shrink"
QAM="standard nomap_prb nomap_cell nomap_shrink p_r_e_soft p_r_e_shrink true_soft true_cell true_shrink"
SW="standard nomap_prb evm_shrink p_r_e_shrink nomap_shrink true_shrink"
for s in 0 1 2; do
  run nom $s --attacks none pilot data partial --jsr-db 9 --receivers $QPSK
  run whole $s --attacks pilot_whole_allocation --jsr-db 3 9 --receivers $QPSK
  run pulse $s --jammer pulsed --jsr-db 9 --receivers $QPSK
  run hop $s --jammer hopping --jsr-db 9 --receivers $QPSK
  run qam16 $s --snr-db 18 --mcs 13 --attacks none pilot data partial --jsr-db 3 9 --receivers $QAM
  run qamhop $s --snr-db 18 --mcs 13 --jammer hopping --jsr-db 3 9 --receivers $QAM
  run sweep_hop $s --jammer hopping --jsr-db -9 -6 -3 0 3 6 9 --receivers $SW
  run sweep_nom $s --attacks pilot partial --jsr-db -9 -6 -3 0 3 6 9 --receivers $SW
  run passes $s --jammer hopping --jsr-db 9 --receivers p_r_e_shrink p_r_e_shrink_full
  run passes $s --attacks pilot_whole_allocation --jsr-db 9 --receivers p_r_e_shrink p_r_e_shrink_full
done
# Tables and curves
M=results/v9/merged/recovery
uv run python -m jamloc.experiments.resolution merge $M results/v9/{nom,whole,pulse,hop,qam16,qamhop}/recovery
for j in nominal hopping pulsed; do
  JAMLOC_RESULTS_DIR=results/v9/merged uv run python -m jamloc.experiments.recovery --channel C --jammer $j --plot-only
done
JAMLOC_RESULTS_DIR=results/v9/merged uv run python -m jamloc.experiments.recovery --channel C --snr-db 18 --mcs 13 --plot-only
JAMLOC_RESULTS_DIR=results/v9/merged uv run python -m jamloc.experiments.recovery --channel C --jammer hopping --snr-db 18 --mcs 13 --plot-only
uv run python -m jamloc.experiments.resolution table $M
uv run python -m jamloc.experiments.resolution table $M --qam
uv run python -m jamloc.experiments.resolution sweep results/v9/sweep_hop/recovery results/v9/sweep_nom/recovery --out results/v9/resolution_sweep
```

**Paper v10 (section 28).** `conference-v10.tex` adds 16-QAM curves to the BLER against JSR
figure and redraws the method figures. The 16-QAM runs decode a block and the hopping jammer on
pilots and data from -9 to +9 dB JSR with the general U-Net, under the same Monte Carlo rule as v9.
The six runs are independent, so they can run in parallel. On a 10-core Apple M1 Pro, with two
threads each, they took about 80 minutes.

```bash
V10="--channel C --target-block-errors 70 --max-mc-iter 160 --snr-db 18 --mcs 13 --attacks partial --jsr-db -9 -6 -3 0 3 6 9"
SW="standard nomap_prb nomap_shrink evm_shrink p_r_e_shrink true_shrink"
run10() { mkdir -p results/v10/$1 && ln -sfn "$PWD/results/models" results/v10/$1/models
  JAMLOC_RESULTS_DIR=results/v10/$1 uv run python -m jamloc.experiments.recovery $V10 "${@:2}"; }
for s in 0 1 2; do
  run10 sweep_qam --seeds $s --receivers $SW
  run10 sweep_qamhop --jammer hopping --seeds $s --receivers $SW
done
# Pool the seeds, then draw the figure with the QPSK runs of v9
JAMLOC_RESULTS_DIR=results/v10/sweep_qam uv run python -m jamloc.experiments.recovery --channel C --snr-db 18 --mcs 13 --plot-only
JAMLOC_RESULTS_DIR=results/v10/sweep_qamhop uv run python -m jamloc.experiments.recovery --channel C --jammer hopping --snr-db 18 --mcs 13 --plot-only
uv run python -m jamloc.experiments.resolution sweep results/v9/sweep_nom/recovery results/v9/sweep_hop/recovery \
    results/v10/sweep_qam/recovery results/v10/sweep_qamhop/recovery --with-qam --out results/v10/resolution_sweep
# Fig. 2 and Fig. 3 (attack maps and shrinkage example)
uv run python -m jamloc.experiments.figures --only shrinkage_example attack_maps
```

The system and receiver diagram (Fig. 1) is drawn in TikZ inside the paper source.

**Inputs and architecture (section 29).** Two ablations of the general U-Net, trained on
`train_gen` like it. One drops the EVM input, and the other is a residual CNN of the same size that
keeps the full resolution. The experiment generates the missing splits, trains both with three
seeds and compares them with the general U-Net on the eight test grids. The decoding runs then give
each map to the shrinkage receiver on fresh slots, under the Monte Carlo rule of v9. They ran on a
Colab L4 (12 vCPUs), with all nine decoding processes in parallel on one thread each.

```bash
uv run python -m jamloc.experiments.input_ablation --seeds 0 1 2
RX="nomap_shrink p_r_e_shrink pr_shrink resnet_shrink true_shrink"
AB="--channel C --target-block-errors 70 --max-mc-iter 160 --receivers $RX"
run() { mkdir -p results/input_ablation/$1 && ln -sfn "$PWD/results/models" results/input_ablation/$1/models
  JAMLOC_RESULTS_DIR=results/input_ablation/$1 uv run python -m jamloc.experiments.recovery $AB --seeds $2 "${@:3}"; }
for s in 0 1 2; do
  run nom $s --attacks none pilot data partial --jsr-db 9
  run whole $s --attacks pilot_whole_allocation --jsr-db 3 9
  run hop $s --jammer hopping --jsr-db 9
  run qam16 $s --snr-db 18 --mcs 13 --attacks none pilot data partial --jsr-db 9
  run qamhop $s --snr-db 18 --mcs 13 --jammer hopping --jsr-db 9
done
# Pool the seeds (this writes the paired differences), then print the table
for f in "nom" "whole" "hop --jammer hopping" "qam16 --snr-db 18 --mcs 13" "qamhop --jammer hopping --snr-db 18 --mcs 13"; do
  set -- $f; JAMLOC_RESULTS_DIR=results/input_ablation/$1 uv run python -m jamloc.experiments.recovery \
    --channel C "${@:2}" --plot-only
done
uv run python -m jamloc.experiments.input_ablation --decoding results/input_ablation
```

**Paper v11 (section 30).** One U-Net for one and two DMRS symbols and QPSK, 16-QAM and 64-QAM
(`plan-v11.md`). The experiment generates `train_all` and `val_all` (54 conditions) and the test
grids with one and two DMRS symbols, trains three seeds and compares the new U-Net with the v10 one.
`paper_v11` then runs every decoding case of the paper, three seeds each, in parallel processes
with one thread each, pools the seeds and prints the numbers the text quotes. The training and the
one-DMRS sweeps ran on a Colab L4 (12 vCPUs), the rest on a 10-core Apple M1 Pro.

```bash
uv run python -m jamloc.experiments.one_unet --seeds 0 1 2
uv run python -m jamloc.experiments.paper_v11 run results/v11 --parallel 8
uv run python -m jamloc.experiments.paper_v11 pool results/v11
uv run python -m jamloc.experiments.paper_v11 numbers results/v11
uv run python -m jamloc.experiments.resolution sweep-v11 results/v11   # Fig. 5
# Fig. 2 and Fig. 4 with the v11 U-Net (Fig. 3 does not use a U-Net)
uv run python -m jamloc.experiments.figures --unet all --only attack_maps unet_process
```

**Paper v12 (section 31).** Pictures of the method, the cost of every step and the detection rate
against the JSR (`plan-v12.md`). The cost table must run on an idle machine, on one core. The
figures go into `results/v12`, which links to the trained models.

```bash
mkdir -p results/v12 && ln -sfn ../models results/v12/models
export JAMLOC_RESULTS_DIR="$PWD/results/v12"
uv run python -m jamloc.experiments.complexity --reps 200          # Table II
uv run python -m jamloc.experiments.figures --only pilot_weights shrinkage_example   # Figs. 3 and 4
uv run python -m jamloc.experiments.detection_curves               # Fig. 7
```

**Paper v14 (section 32).** The +9 dB cases of v11 again, on the CPU, with every receiver of v11
plus `lmmse`, `nomap_pw` and `block_shrink` (`plan-v14.md`). About six hours on a 10-core M1 Pro.
The U-Net figure is redrawn with its label off the arrow.

```bash
mkdir -p results/v14 && ln -sfn ../models results/v14/models
uv run python -m jamloc.experiments.paper_v14 run results/v14 --parallel 8
uv run python -m jamloc.experiments.paper_v14 pool results/v14
uv run python -m jamloc.experiments.paper_v14 numbers results/v14 > results/v14/numbers.md
uv run python -m jamloc.experiments.paper_v14 table results/v14 > results/v14/table_iii.tex  # Table III
JAMLOC_RESULTS_DIR="$PWD/results/v14" uv run python -m jamloc.experiments.figures --unet all --only unet_process
```

**Paper v16.** Fig. 3 gains a first panel that shows the delay subspace from the eigenvectors of
the pilots' correlation (`plan-v15.md`). It takes a few seconds on the CPU.

```bash
JAMLOC_RESULTS_DIR="$PWD/results/v16" uv run python -m jamloc.experiments.figures --only pilot_subspace  # Fig. 3
```

**Paper v17.** The seven-page version, with every figure redrawn in one style (`plan-v17.md`).
Fig. 2 needs the trained U-Nets of v11, and Fig. 5 the sweeps of v11. The figures of v16 and
earlier come from the tag `paper-v16`.

```bash
mkdir -p results/v17 && ln -sfn ../models results/v17/models
JAMLOC_RESULTS_DIR="$PWD/results/v17" uv run python -m jamloc.experiments.figures --unet all \
    --only attack_maps pilot_subspace shrinkage_example                       # Figs. 2 to 4
uv run python -m jamloc.experiments.resolution sweep-v17 results/v11 \
    --out results/v17/figures/resolution_sweep                               # Fig. 5
```

**Paper v18.** Fig. 5 letters its group titles and its axis title at the size of the panel titles
and sits closer to its caption (`plan-v18.md`). Figs. 2 to 4 are those of v17. The Fig. 5 of v17
comes from the tag `paper-v17`.

```bash
uv run python -m jamloc.experiments.resolution sweep-v17 results/v11 \
    --out results/v18/figures/resolution_sweep                               # Fig. 5
```

**Paper v19.** The six-page version, with Figs. 3 to 5 a little shorter and Fig. 2 with smaller
margins (`plan-v19.md`). The figures of v18 come from the tag `paper-v18`.

```bash
mkdir -p results/v19 && ln -sfn ../models results/v19/models
JAMLOC_RESULTS_DIR="$PWD/results/v19" uv run python -m jamloc.experiments.figures --unet all \
    --only attack_maps pilot_subspace shrinkage_example                       # Figs. 2 to 4
uv run python -m jamloc.experiments.resolution sweep-v17 results/v11 \
    --out results/v19/figures/resolution_sweep                               # Fig. 5
```

**Paper v20.** Every figure in the MATLAB look of `plan-v20.md`, with a new Fig. 1 that zooms into
one PRB under the hopping jammer and the pilot weights as four steps across the page (Fig. 4). The
figures are drawn on the CPU, since a GPU draws other slots for the same seed, and the attack maps
use the U-Net that the paper evaluates (`--unet all`). The two measurements behind its text are in
section 33 of `results.md`. The figures of v19 come from the tag `paper-v19`.

```bash
mkdir -p results/v20 && ln -sfn ../models results/v20/models
CUDA_VISIBLE_DEVICES="" JAMLOC_RESULTS_DIR="$PWD/results/v20" uv run python -m jamloc.experiments.figures \
    --unet all --only hopping_zoom attack_maps pilot_steps shrinkage_example   # Figs. 1, 3, 4, 5
CUDA_VISIBLE_DEVICES="" uv run python -m jamloc.experiments.resolution sweep-v17 results/v11 \
    --out results/v20/figures/resolution_sweep                                   # Fig. 6
```

**Paper v21.** Table I gains a group with two DMRS symbols (section 34 of `results.md`): four
more +9 dB cases of paper v14, one of them with a jammer on the first DMRS symbol only
(`--jammer first_dmrs`). Fig. 4(c) names the pilot weight $1/\max(R_b, 1)$. Fig. 6 gains a
second row with two DMRS symbols, drawn from the sweeps of paper v11 that v16 had dropped, with
its legend in the free fourth panel. The other figures are those of v20.

```bash
CUDA_VISIBLE_DEVICES="" uv run python -m jamloc.experiments.paper_v14 run results/v14 \
    --cases d2_9_first d2_9_both d2_9_hop d2_9_whole --parallel 12
uv run python -m jamloc.experiments.paper_v14 pool results/v14
uv run python -m jamloc.experiments.paper_v14 numbers results/v14 > results/v14/numbers.md
uv run python -m jamloc.experiments.paper_v14 table results/v14 > results/v14/table_iii.tex  # Table I
mkdir -p results/v21 && ln -sfn ../models results/v21/models
CUDA_VISIBLE_DEVICES="" JAMLOC_RESULTS_DIR="$PWD/results/v21" uv run python -m jamloc.experiments.figures \
    --unet all --only pilot_steps                                                # Fig. 4
CUDA_VISIBLE_DEVICES="" uv run python -m jamloc.experiments.resolution sweep-v21 results/v11 \
    --out results/v21/figures/resolution_sweep                                   # Fig. 6
```

**Paper v22.** A language revision of v21 (section 35 of `results.md`) that calls the true map
the oracle map. Only Fig. 6 shows that label, so it is the only figure redrawn. The others are
those of v21.

```bash
mkdir -p results/v22/figures
CUDA_VISIBLE_DEVICES="" uv run python -m jamloc.experiments.resolution sweep-v22 results/v11 \
    --out results/v22/figures/resolution_sweep                                   # Fig. 6
```

Later the same version gained the references +P (`true_power`) and +H (`genie`), which add the
true jamming power and the true channel to the oracle map (section 36 of `results.md`). With
`--receivers` the runners replay copies of earlier runs and decode only the receivers named, so
Table I needs a copy of `results/v14` and Fig. 6 a copy of its seven sweep cases. `--known` draws
only +P and +H from that copy, and every other curve still from `results/v11`.

```bash
cp -r results/v14 results/v14_known
CUDA_VISIBLE_DEVICES="" uv run python -m jamloc.experiments.paper_v14 run results/v14_known \
    --receivers true_shrink true_power genie --parallel 24
uv run python -m jamloc.experiments.paper_v14 table results/v14_known            # Table I
CASES="q_nom q_hop m16_hop m64_hop d2_nom d2_hop d2_whole"
mkdir -p results/v11_known
for c in $CASES; do cp -r results/v11/$c results/v11_known/; done
CUDA_VISIBLE_DEVICES="" uv run python -m jamloc.experiments.paper_v11 run results/v11_known \
    --cases $CASES --receivers true_shrink true_power genie --parallel 21
CUDA_VISIBLE_DEVICES="" uv run python -m jamloc.experiments.paper_v11 run results/v11_genie \
    --cases q_nom d2_nom d2_whole --receivers genie --no-replay --parallel 9
CUDA_VISIBLE_DEVICES="" uv run python -m jamloc.experiments.resolution sweep-v22 results/v11 \
    --out results/v22/figures/resolution_sweep_known \
    --known results/v11_known results/v11_genie                                  # Fig. 6
```

The oracle map is decoded again as a control, and each run prints whether it reproduced the
counts of the earlier run. It does for every v14 case and for `d2_hop`, but not for the other six
sweep cases, which were simulated on Colab. Their +P and +H curves rest on other slots than the
rest of Fig. 6 (section 36 of `results.md`).

A replay decodes only the slots of the earlier run, which stopped once its receivers had made 70
errors. That is too few for +H in the three cases where only the pilots are jammed, panels (a),
(e) and (g). `--no-replay` decodes it alone in a folder of its own under the usual rule, which gives
it the full 160 batches per seed at every point. `--known` takes each reference from the last
folder that holds it, so +H comes from `results/v11_genie` in those three panels.

**Jammer width with the current U-Net.** Every run above jams 4 of the 12 scheduled PRBs. This
sweep repeats the +9 dB attacks with blocks of 2 to 12 PRBs (section 37 of `results.md`). It uses a
GPU if there is one, so its 4-PRB slots differ from those of Table I and check it independently.

```bash
uv run python -m jamloc.experiments.paper_v23 run results/v23 --parallel 6
uv run python -m jamloc.experiments.paper_v23 numbers results/v23
CUDA_VISIBLE_DEVICES="" uv run python -m jamloc.experiments.paper_v23 figure results/v23 \
    --out results/v23/figures/width_sweep
```

**The closest published receiver, and two limits.** `power_test` is the receiver of Li et al.
(MILCOM 2012), added to the slots of Table I as the references were (section 38 of `results.md`).
The oracle map is decoded again as a control. `q9_spoof` has a jammer that sends the pilot
sequence, and `q9_noise` estimates the noise power in every slot.

```bash
cp -r results/v14_known results/v24
CASES="q9 q9_hop q9_pulse q9_whole m16_9 m16_9hop m64_9 m64_9hop d2_9 d2_9_first d2_9_both d2_9_hop d2_9_whole"
CUDA_VISIBLE_DEVICES="" uv run python -m jamloc.experiments.paper_v14 run results/v24 \
    --cases $CASES --receivers true_shrink power_test --parallel 18
CUDA_VISIBLE_DEVICES="" uv run python -m jamloc.experiments.paper_v14 run results/v24 \
    --cases q9_spoof q9_noise --parallel 6
```

**A receiver that measures the jamming on the DMRS.** `prb_dmrs` gives all data of a PRB the jamming
power of its DMRS (section 39 of `results.md`). It decodes the slots of Table I like the receiver
above, and the oracle map is decoded again as a control.

```bash
cp -r results/v24 results/v25
CASES="q9 q9_hop q9_pulse q9_whole m16_9 m16_9hop m64_9 m64_9hop d2_9 d2_9_first d2_9_both d2_9_hop d2_9_whole"
CUDA_VISIBLE_DEVICES="" uv run python -m jamloc.experiments.paper_v14 run results/v25 \
    --cases $CASES --receivers true_shrink prb_dmrs --parallel 6
uv run python -m jamloc.experiments.paper_v14 pool results/v25                   # paired intervals
uv run python -m jamloc.experiments.paper_v14 table results/v25                  # Table I
```

**Attack types.** Every figure and Table I name an attack by its pattern (block, hopping, pulsed) and
its target (pilot, data, both). `attack_types` draws each of them on one slot, from the masks of the
simulator. The width figure shows the pulsed jammer in its third panel.

```bash
ln -sfn ../models results/v23/models
CUDA_VISIBLE_DEVICES="" JAMLOC_RESULTS_DIR="$PWD/results/v23" uv run python -m jamloc.experiments.figures \
    --unet all --only attack_types attack_maps                                   # Figs. 3 and 4
CUDA_VISIBLE_DEVICES="" uv run python -m jamloc.experiments.resolution sweep-v22 results/v11 \
    --out results/v23/figures/resolution_sweep_known \
    --known results/v11_known results/v11_genie                                  # Fig. 7
```

The plans behind each round of studies are in `plan-v2.md` to `plan-v6.md` and `review-v6.md`, and
`plan-v10.md` to `plan-v20.md` list what each revision of the paper adds.
