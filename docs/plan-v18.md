# Plan for paper v18

Written on 30 November 2026. The author read v17 and asked for a round of trimming and smoothing
on top of it. The paper stays at seven pages including references, and no number changes.

## What the author asked for

- Fig. 5. The group titles and the axis title were larger than everything else in the figure, and
  there was too much space between the figure and its caption.
- Table I. The caption was too long.
- The cost subsection and the simulation results were still too long.
- The conclusion should give only the main points.
- The abstract should say clearly what the work achieves rather than list numbers.
- Sentences that are hard to read or do not sound natural, such as the setup paragraph of the
  results, should be rewritten.

## What v18 does

- `plotting.RC` letters figure titles and axis titles shared by several panels at 9 pt, the size
  of the panel titles (`figure.titlesize`, `figure.labelsize`). Matplotlib's default was 1.2 times
  the body size.
- `resolution.sweep_grid` takes `h_pad`, which narrows the vertical gaps between the titles, the
  panels, the axis title and the legend. `sweep-v17` draws Fig. 5 with `h_pad=0.03` and panels
  1.55 in tall. The paper also trims 4 pt of white margin below the legend, so the caption sits as
  close to the figure as under Fig. 1. A negative `\vspace` before the caption made the gap larger,
  because IEEEtran adds its own skip above figure captions.
- The Table I caption is one line plus the note that the block test ran only with QPSK, and the
  paragraph that introduces the table names the columns.
- The cost subsection is one paragraph. It keeps the 21 x 21 solve, the MAC counts, the U-Net
  timing with one DMRS symbol and the note that the UE does not change.
- The results drop from 1462 to 1195 words, the cost subsection from 279 to 193 and the
  conclusion from 170 to 115. The results keep every main claim and its scope (QPSK where a number
  or a claim holds only for QPSK) but drop secondary items, the second-DMRS result, the 64-slot check
  of the block test, the DMRS detection rate at -15 dB and the gain of shrinkage over the cell
  estimate under data-only block jamming with 16-QAM and 64-QAM.
- The abstract states the problem, why the receiver needs the jamming power, the method and the
  three findings in words, the first one scoped to QPSK. Its only number is the cost.
- The conclusion has four sentences, the main point, what shrinkage achieves, what a map adds and
  where the results stop.
- A Codex read flagged 40 hard sentences across v17. The long chains were split or reordered without
  turning them into runs of short sentences, and the captions of Figs. 1, 2 and 4 name each panel
  plainly.
- Two sentences on page 3 were tightened so that the Excess Power heading fits there, which removed
  a gap that the reflow had opened below Fig. 3.

## Reproducing

The tag `paper-v17` marks the code that draws the Fig. 5 of v17. `reproducing.md` gives the v18
command. Figs. 2 to 4 are unchanged.
