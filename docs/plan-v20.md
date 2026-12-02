# Plan for paper v20

Written on 2 December 2026. The author called v19 done and asked for an honest assessment. They
then asked for every fix it suggested, a more striking introduction and new figures. The
figure choices below were made from mockups in the browser on the same day.

## Why

The target is VTC2027-Fall (Osaka) or PIMRC 2027 (Lisbon). WCNC 2027 closed on 15 September 2026.
v20 polishes v19 for submission without hurting it. It does four things.
- It closes the risks a reviewer would most likely raise.
- It opens with a picture of the problem.
- It redraws the figures in a plain MATLAB look, so that they read like the figures of other
  wireless papers and not like generated ones.
- It makes the pilot figure easier to follow.

The paper stays at six pages for now. The author decides its length later, so length does not
constrain any choice here.

## Goals, non-goals and anti-goals

Goals.
1. Every change in the sections Figures and Text below.
2. Every figure drawn by code in this repo, on the CPU, as for v19.

Non-goals.
- No new BLER runs. No result, table entry, equation or claim changes. The only new numbers are two
  measurements on the example slots of the figures (M1 and M2 below).
- No work on the page limit or on a venue template.
- No change to the layout of the receiver diagram.

Anti-goals, which would make v20 a failure even if everything else were done.
- A figure that looks generated. That means pastel tints and fills, cells filled in the soft pink
  of the v19 palette (#CC79A7), hatching, or the colours of the presentation deck. MATLAB's
  standard line colours, its purple included, are fine.
- A number that changes, or a claim that grows wider than its evidence.
- A figure that the repo cannot redraw from code.
- Labels that overlap, or lettering below 8 pt at print size.

## Approaches

1. **Figure functions in the repo, with tests (chosen).** Every earlier version did this, and
   `reproducing.md` gives the command for each figure. It costs tests and a review.
2. **Standalone scripts, like the mockups.** Faster, but the repo could no longer redraw the paper's
   figures, and `reproducing.md` would stop being true. Rejected.
3. **Editing the PDFs or the TikZ by hand.** Rejected for the same reason.

The mockup scripts in the session scratchpad only show the intended look. The builder writes the
figure code fresh in `src/jamloc/experiments/figures.py`, `resolution.py` and `src/jamloc/plotting.py`.

## Decisions of the author

- Fix everything the assessment raised, as listed under Text.
- A new Fig. 1 right after the contributions. It shows the hopping jammer on the grid and zooms
  into one PRB as a line plot. The author chose this over a line plot alone because it explains
  more. Whether it stays is decided once it is in the paper.
- The attack maps in MATLAB hot (mockup style D).
- The pilot figure across the page, its panels titled by the receiver's steps.
- The faint stripe on PRB 12 in the attack maps stays, and the text points to it.
- Six pages for now. VTC2027-Fall or PIMRC 2027.

## Calls I made, for the author to check

- The shrinkage example and the BLER figure get the same MATLAB look. The author raised no
  objection when this was proposed.
- The title keeps "Per-Cell". The abstract defines a cell, and the first sentence of the
  introduction no longer uses "cell" for a base station's cell.
- The detector maps fill the marked cells and outline the jammed cells. A miss or a false alarm is
  read from the outline, as in v19, with no extra colours.
- The palette values under The MATLAB look. The EVM map's curve in Fig. 6 is MATLAB's purple. If
  it still reads as generated, MATLAB's dark red (#A2142F) is the fallback.
- The caption of the attack maps gives the U-Net's misses and false marks as the code counts them
  for the paper's U-Net.

## Figures

| v20 | Content | Code | v19 |
| --- | --- | --- | --- |
| Fig. 1 | Hopping jammer with a zoom into one PRB, one column | new `hopping_zoom` | none |
| Fig. 2 | Receiver diagram (TikZ in the .tex) | unchanged | Fig. 1 |
| Fig. 3 | Attack maps, two rows by four panels, full width | `attack_maps` | Fig. 2 |
| Fig. 4 | Pilot weights, four panels in a row, full width | `pilot_weights` | Fig. 3 |
| Fig. 5 | Shrinkage example, one column | `shrinkage_example` | Fig. 4 |
| Fig. 6 | BLER against JSR, full width | `resolution.py sweep-v17` | Fig. 5 |

Table I is unchanged.

**Fig. 1.** One slot of the hopping jammer on the data only. QPSK at 8 dB SNR and +9 dB JSR on
TDL-C, with the example seed of `_example_seed("C")`, drawn on the CPU. This is the operating point
of the 60% and 2% in the text.
- Panel (a), titled "(a) Hopping jammer", is the grid of the jamming that reached each cell, over
  the allocation. It uses the heat map of the MATLAB look and outlines the jammed cells.
- One PRB row is boxed in blue (#0072BD), and its tick label is blue. The row is picked by a rule,
  not by hand. It is the row that the jammer hits on two to four data symbols, with the highest
  mean hit power. On the CPU draw this is PRB 10, hit on symbols 6, 8 and 13.
- Two thin blue zoom lines run from the box to panel (b). Panel (b) is titled with the PRB number
  in blue and has a blue frame, with its y axis on the right.
- Panel (b) plots that row against the OFDM symbol.
  - Grey bars are the jamming that hit the PRB.
  - The dashed line with open squares is the power assumed with one value per PRB.
  - Filled diamonds are the power assumed with shrinkage.
  - The DMRS symbol is shaded and labelled.
- A boxed legend below names the three, with the BLER of the two estimates. They are 59.9% and
  2.12% in `results/v14/numbers.md` (`q9_hop`, data, +9 dB), shown as 60% and 2%. Read them from
  that file, do not type them.
- About 3.5 by 2.3 in.

**Fig. 3 (attack maps).** The two v19 slots, the pilot-only block and the hopping jammer on pilots
and data, at +6 dB JSR and 15 dB SNR.
- Drawn with `--unet all` as in v19. That is the U-Net the paper evaluates, trained on 54 conditions
  with its threshold from `val_all`. The default of `figures.py` is the general U-Net, which the
  mockups used by mistake. It marks one clean cell (PRB 16, symbol 9) that the paper's U-Net does
  not mark.
- The four columns of v19, with panels about 1.0 in tall instead of 0.56 in, so that the cells are
  nearly square.
- Columns (a) and (b) use the heat map of the MATLAB look. Columns (c) and (d) fill the marked
  cells.
- The DMRS symbol is shaded grey in all four columns.
- One horizontal colour bar sits under (a) and (b), and a boxed legend (Marked, DMRS, Jammed cells)
  sits at the right under (c) and (d), inside the figure.

**Fig. 4 (pilot weights).** The v19 slot (pilot-only jamming of PRBs 10 to 13, +6 dB JSR, 15 dB
SNR), as four panels in one row across the page, in the order the text explains them.
- (a) "Step 1, LS values and fit". The LS value of every pilot, clean and jammed, the smooth fit
  and the true channel, against the PRB.
- (b) "Why the fit misses jamming". The v19 eigenvector panel. It shades the 18 kept directions,
  labels "kept 18" and "other 54", and marks the 19 dB lift with a double arrow.
- (c) "Steps 2 and 3, residual". The bars of R_b in dB, with "weight 1/R_b" written in the panel.
- (d) "Step 4, channel estimate". The true channel, the estimate with the pilots alike and the
  estimate with the pilot weights.
- The jammed PRBs are shaded light grey in (a), (c) and (d).
- One boxed legend row runs under all four. The expected channel energy is dash-dotted, so it does
  not look like the black fit.
- About 7.16 by 2.0 in. The step numbers are those of the receiver diagram.

**Fig. 5 (shrinkage example).** The same content as v19 Fig. 4, restyled. The jammed span is
shaded light grey instead of the orange tint. Shrinkage uses its receiver colour, and the cell
estimate is grey with open circles.

**Fig. 6 (BLER).** The same panels and receivers as v19 Fig. 5, with the receiver colours of the
MATLAB look.

## The MATLAB look

Every data figure uses these values. Put them in `src/jamloc/plotting.py`, so that one place
defines them.
- **Heat map.** Matplotlib's `hot`, reversed and cut at 0.92 of its range. Zero is white and
  1.5 S_J dark red. Values below 0.03 S_J are drawn as background.
- **Grid figures.**
  - Cell lines are #C8C8C8 at 0.25 pt.
  - The DMRS symbol is #E3E3E3.
  - Marked cells are #C00000.
  - Jammed cells are outlined in black at 0.9 pt over a white underlay of 1.7 pt.
- **Line colours, after MATLAB's default order.**
  - Blue #0072BD for clean pilots, the pilot weights and the U-Net map.
  - Orange #D95319 for jammed pilots and the pilots alike.
  - Green #77AC30 for shrinkage without a map.
  - Purple #7E2F8E for the EVM map.
  - Grey #7F7F7F for the PRB average and the cell estimate.
  - Black for the baseline, the true map, the true power and the fit.
  - Light grey #EDEDED shades a jammed span, and a thick grey #A0A0A0 line is the true channel.
- **Markers and dashes per receiver.** Keep those of `RECEIVER_STYLE`, so that a figure still reads
  in grey.
- **Axes.** Ticks point inside on all four sides, and axis lines are 0.6 pt.
- **Legends.** Boxed, with a 0.6 pt black edge, square corners and an opaque white fill.
- **Lettering.** The paper's STIX fonts at 8 pt or more at print size, including legends and panel
  labels. The mockups used 7 to 7.5 pt in places, which is not allowed.
- **Colour bar.** Horizontal, ticks inside, "Power / S_J" written on its left.

## Text

The numbers come from the files named. The wording follows `writing-guide.md` and the author's
style, which is plain connected prose with no colons or semicolons in sentences and no section
sign.

1. **Abstract.**
   - Define a cell as one resource block in one OFDM symbol.
   - Give the operating point and the key numbers.
     - Under a hopping jammer on the data, QPSK, +9 dB JSR, shrinkage loses 2% of the blocks,
       against 60% with one estimate per resource block (`q9_hop`).
     - The learned map lowers the BLER by 15 to 34 points with 16-QAM and 64-QAM. This is the
       range the v19 text gives.
     - The EVM map raises it by 17 points under pilot-only jamming.
   - Give the cost both ways. The receiver adds about half a million MACs per slot, and the
     optional U-Net 5.45 million.
2. **First sentence of the introduction.** No "cell" for a base station's cell. "Carrier" or
   "base station" instead.
3. **Opening.** A sharper first paragraph that states the threat with a concrete number and leads
   to the two questions. The baseline receiver loses 57% of the blocks under data-only hopping at
   +9 dB (Table I).
4. **Prior work.** Cite `li2012robust` (MILCOM 2012) among the robust receivers, as the receiver
   that decides tone by tone with a power test which pilots to drop and which LLRs to change. This
   is the detector-based route that v20's shrinkage avoids. Copy the entry from
   `docs/references.bib` into `references-v20.bib` in the IEEE abbreviated form of
   `references-v19.bib`.
5. **The contributions.** They keep their three claims. After them, one sentence introduces
   Fig. 1.
6. **Section III-B, excess power.** After "a clean cell can show excess power", give the measured
   case M1 and point to the stripe on PRB 12 in Fig. 3(b).
7. **Section III-C, shrinkage.** Name the PRB average and the cell estimate as the two fixed
   resolutions of earlier work. One value per PRB is what an O-RAN radio unit reports
   (`oran2026cus`), and one value per symbol is the estimator of `lincoln2012maximum`.
8. **Section IV-B, what each part contributes.**
   - Replace "presumably because its prior keeps only the part..." with the measured reason M2.
   - Add one sentence on every pilot jammed. No clean pilot is left to interpolate from, so every
     receiver still loses about half of the blocks (Table I), and this attack stays open.
9. **Section IV-C, where the resolution comes from.** Add shrinkage against the cell estimate
   without a map, from `results/v14/numbers.md`, with the paired intervals.
   - Under a block jammer on pilots and data at +9 dB, shrinkage fails on 12.5 points fewer blocks
     with 16-QAM (`m16_9`, 9.4 to 15.6) and 24.0 fewer with 64-QAM (`m64_9`, 19.6 to 28.2).
   - Under hopping it is within 0.6 points with 16-QAM (`m16_9hop`, interval includes zero) and
     4.0 points behind with 64-QAM (`m64_9hop`, 2.2 to 5.8).
   - With QPSK it is within 0.7 points either way (`q9`, `q9_hop`).
10. **Section IV-D, when a map helps.** Replace "presumably appears as excess power on clean data
    cells" with a pointer to the mechanism of item 6.
11. **Figure references and captions.** Renumber every reference as in the figure table. The pilot
    figure's panels move (v19 (a) becomes (b), and v19 (b) becomes (a)), and every reference to them
    in Section III-A must follow. New captions for Figs. 1 and 4. The caption of Fig. 3 gives the
    U-Net's misses and false marks as the code counts them with `--unet all`.

## Measurements

**M1, the stripe on PRB 12.** It was measured on the CPU on 2 December 2026, on the Fig. 3 slot (block
on the pilots, +6 dB, 15 dB SNR, example seed 0).
- On PRB 12 the true channel power is 2.07, the estimate's is 0.86 and the error variance e is
  0.33.
- So the expected channel power falls 0.88 short. The data cells of PRB 12 show a mean excess
  power of 0.87, shrinkage gives every one of them weight 0, and each is assigned 0.22 S_J.

Add a function in `figures.py` that recomputes these per PRB, with a test. Record the numbers in
`docs/results.md`.

**M2, the jamming energy that each interpolator passes on.** This is on the Fig. 4 slot. Apply each
interpolator to the jamming part of the LS values alone, which works because both are linear.
- The jamming part is the LS values minus the LS values of the same slot without the jammer's
  signal, as `_pilot_weight_example` already forms them.
- The two interpolators are the baseline's linear interpolation and the LMMSE interpolator with
  every pilot weighted alike.
- Report the energy of the result over the energy of the jamming part, on the jammed PRBs.

Record it in `docs/results.md`, and use it in item 8.

## Files

Repo, on a new branch `paper-v20` from main.
- `src/jamloc/plotting.py` holds the MATLAB look.
- `src/jamloc/experiments/figures.py` gets `hopping_zoom`, the restyled `attack_maps` and
  `shrinkage_example`, the row layout of `pilot_weights` under a new figure key, and M1 and M2.
- `src/jamloc/experiments/resolution.py` restyles the sweep.
- Tests go in `tests/test_figures.py` and `tests/test_resolution.py`.
- Docs go in `docs/plan-v20.md`, `docs/results.md` and the v20 section of `docs/reproducing.md`.

Before the figure code changes, tag main as `paper-v19`, so that the v19 figures stay
reproducible. Pushing the tag needs the author's go-ahead.

Overleaf.
- `conference-v20.tex`, copied from v19, then edited.
- `references-v20.bib`.
- `figures/v20/` with the six figures as PDF. The receiver diagram stays TikZ.

Pushing to Overleaf and merging the PR need the author's go-ahead.

## Checks

- `uv run pytest` passes.
- Figures are drawn with `CUDA_VISIBLE_DEVICES=""` and `results/v20` linked to the models, as for
  v19, so that the slots match. Every figure with a U-Net uses `--unet all`.
- v20 builds with pdflatex and bibtex. Report the page count, the warnings and any float that
  lands far from its text.
- Look at every figure as an image before it goes into the paper, and check it against the
  anti-goals.

## Left to the builder

- The exact wording of the new sentences.
- Panel sizes within the given widths.
- Test names and the new figure keys.
- Where in the text Fig. 1 is placed, as long as it is cited right after the contributions.
