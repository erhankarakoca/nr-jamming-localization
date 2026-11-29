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
