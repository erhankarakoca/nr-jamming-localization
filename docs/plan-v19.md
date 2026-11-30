# Plan for paper v19

Written on 30 November 2026. The author asked for six pages including references and allowed
negative vertical space where it fits. v18 was seven pages, with the conclusion and nearly all
references on page 7, about 1.3 columns too long. No number changed and no simulation was rerun.

## Where the space came from

- **References.** `references-v19.bib` holds the cited entries with IEEE abbreviations of the
  journal and proceedings names and short 3GPP and O-RAN entries, and it shows "et al." for more
  than six authors. `references.bib` keeps the full entries for the earlier versions. Two
  references that only backed side remarks left the paper (TS 38.211 for the term gNB, and
  DerSimonian and Laird next to Morris for the random-effects model), so there are 20.
- **Spacing.** The preamble sets the float separations to 10 pt and 8 pt, the caption skip to 3 pt
  and the display skips to 4 pt. Every float ends with `\vspace{-3pt}`, and the headings of
  Sections III, IV and V carry the same.
- **Figures.** Fig. 3 is 3.3 in tall instead of 3.95, Fig. 4 1.8 in instead of 2.15, and the rows of
  Fig. 5 1.38 in instead of 1.55. Fig. 2 keeps its panel height, since the two row labels collide
  below 0.56 in, and only its margins shrink. Lettering stays at 8 pt or more. Fig. 4 names its unit
  on the axis ("Power / S_J"), since the shorter caption no longer does, and Fig. 3(a) gets a
  little more of the figure's height so its region labels sit clear of the frame.
- **After the author's check.** The author confirmed six pages on Overleaf and asked to move height
  from Fig. 2 to Fig. 3, whose legends overlapped the data. Fig. 2 now names its colour bar on the
  left ("Power / S_J") and has a lower bottom strip, about 0.24 in shorter. Fig. 3 is 3.55 in
  tall, and its panels (a), (b) and (d) have more headroom above the data, so every legend sits
  clear of it. The paper stays at six pages.
- **Equations.** The attack map and the target power share one display, (5).
- **Text.** The contributions are three short bullets, the cost subsection drops the cliff
  reference and the deployment detail, the setup gives the two sets of runs in one sentence, and
  several sentences that repeated a figure, a table or an earlier sentence are gone. The captions
  of Figs. 1, 3 and 4 are shorter.

## Kept on purpose

Every figure, every equation of the method, every main claim and its scope (QPSK where a claim
holds only for QPSK), the paired statistics and the limits in the conclusion.

## Reproducing

The tag `paper-v18` marks the code that draws the figures of v18. `reproducing.md` gives the v19
commands.
