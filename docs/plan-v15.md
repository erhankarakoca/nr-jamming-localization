# Plan for paper v15

Written on 29 November 2026. The author read Section III ("Estimating the Jamming Power") of v14
and found it hard to follow. Its mathematical claims and terms were stated in sentences, and a
reader who sees no expression or picture has to rebuild each step in their head. The author asked
for equations, expressions or visuals where they help, decided with Codex, and added that the
equations must not complicate the text. Open questions (noise power, U-Net prior, Table II rows)
wait for a later round.

## Review

Codex read Sections II and III as a first-time reader, checked every claim against the code and
proposed fixes. Its main points were that the decoder variance appears before the reader sees what
the decoder does with it, that the pilot weights act on an LMMSE estimate that is never written,
that the excess power and the shrinkage rule arrive before the reader knows what is random, and
that the map is an input to two decisions of the receiver. Many of its displays carried more
notation than a reader needs, so v15 keeps the simplest form of each.

## Changes in `conference-v15.tex`

| Where | Change |
| --- | --- |
| System Model | LMMSE estimate and error variance (2), max-log LLR (3), what an assigned power does to the LLRs, target power $J_{b,l}$ (6) |
| Section III opening | One idea at two points, add the estimated jamming power to the noise variance |
| Pilot Weights | LS value model (7), rough part (8), residual (9), mean residual (10), pilot variance as noise plus estimated jamming (11) |
| Excess Power | Mean received power (12), excess power per element and cell (13), variance for QPSK against QAM (14), poor channel estimate shows as excess power |
| Shrinkage | Pool mean and sampling variance (15), random-effects model (16), meaning of $\alpha_{b,l}$ |
| Attack Maps | EVM (19), map restricts the pool and the pilot variance |
| Fixes | Algorithm 1 points to the full solve, steps added to an LMMSE receiver rather than a standard one, population of the F1 of 0.758 |

Checks behind the new numbers. The spread (14) was confirmed by Monte Carlo (0.064, 0.384 and 0.445
for QPSK, 16-QAM and 64-QAM at 15 dB SNR, against 0.064, 0.384 and 0.445 from the formula). A jammed
block raises the residual of its PRBs by 0.96 to 0.99 times the JNR and that of the next PRB by
0.038 times it (projector of `features.delay_subspace` on 12 PRBs). The F1 of 0.758 is over whole
slots under a pilot-only attack (`experiments.one_unet`, `f1_pilot`).

No new figures. Figs. 3 and 4 already show the steps, and their captions now point to the
equations. The paper is ten pages in Times, the tenth holding references.

## v16, a picture of the subspace

The author asked whether the equations needed pictures, since much of the method rests on the
delay subspace. Most displays already had one (Fig. 3 for the fit, the residual and the channel
estimate, Fig. 4 for shrinkage, Fig. 2 for the EVM map). What had none was the subspace itself,
why the smooth fit keeps only 18 of the 72 directions on the pilots and why noise and jamming
fill the rest. `conference-v16.tex` adds that as the first panel of Fig. 3
(`figures.pilot_subspace`, `figures/v16/pilot_subspace.pdf`).

The panel plots the energy of the LS values along each eigenvector of the pilots' correlation,
largest eigenvalue first, with and without the jammer's received signal (the link keeps it as
`y_jam`, so the clean trace has the same channel and noise), against the channel's expected energy
along each eigenvector (its eigenvalue), all relative to the noise of one LS value. In the slot of
Fig. 3, about 13 eigenvalues are large, as the pilots span 4.32 MHz and 4.32 MHz x 3 us is about
13, and beyond the 18th the channel's expected energy lies more than 20 dB below the noise. Outside
the span the LS values carry the noise energy on average without jamming and about 19 dB more with
the jammer on PRBs 10 to 13. The low-rank solve of the cost section uses the same cliff on all 144
subcarriers but keeps all but 1e-9 of the trace, hence 21 eigenvectors. `tests/test_v16.py` pins
13, 18 and 21.

The other panels and the numbers in the caption are unchanged (residuals 20.3 to 25.6 dB on the
jammed PRBs, NMSE gains of 7.6 and 9.2 dB). The default `pilot_weights` figure still gives the
three-panel figure of v12 to v15. A visual for the QAM spread (14) was left out, because page 10
has only about a quarter of a column left and the variance (14) with its five-to-six ratio
carries the point.

v16 also fixes a gap in the layout of v15, where the Section III heading had moved below
Algorithm 1 with empty space around it. The algorithm now floats from the opening of Pilot Weights,
which now begins with its point.
