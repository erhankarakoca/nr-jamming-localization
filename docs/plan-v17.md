# Plan for paper v17

Written on 29 November 2026. The author wants a version of seven pages including references that
reads fluently and naturally and looks polished in its text and its figures. There is no venue
yet, so seven pages is the author's own limit. The current version, `conference-v16.tex`, is ten
pages in the Times build. Codex reviewed every figure and table, measured the space of every part
and marked the least natural paragraphs (`codex_v17/review.md` in the session scratchpad, its
findings summarized below).

## Goals

- Seven pages including references in the Times build (TeX Gyre Termes, see
  [development.md](development.md)), with no overfull lines.
- An abstract of about 150 words (it has 253 now, and the author finds it too long).
- Short captions, two or three lines each, saying what is shown and at which operating point. The
  details move to the text, which the author asked for.
- About 20 references instead of 35, which the author asked for.
- Figures redrawn as one set that reads well at print size, with no lettering below 8 pt.
- Prose that keeps the rules of [writing-guide.md](writing-guide.md), point-first paragraphs,
  connected sentences, results that interpret, equations that simplify.

## Non-goals

- No new simulations and no new numbers. Every number comes from existing results, and every
  figure is redrawn from data already in `results/`.
- No change to the method or to the claims, only to how they are shown and said.
- The open questions (noise-power mismatch, the U-Net score as a prior, an end-to-end timing of the
  delay-subspace receiver) stay open.

## Anti-goals

The work fails, even at seven pages, if any of these happens.

- The paper reaches seven pages through smaller figures or cramped prose. Today the figures letter
  at 5 to 7 pt against 10 pt body text, so they must get larger, not smaller.
- The evidence chain breaks. It must keep the cell as the unit, the pilot weights from the
  residual, the excess power with shrinkage and its equations, how the estimated power enters the
  LLRs, both things a map does (it gates the pilot weights and limits the pool), and the results
  that coarse averaging fails under hopping, that shrinkage without a map handles QPSK hopping,
  that a learned map pays most with 16-QAM and 64-QAM, and that a map which misses the pilots can
  hurt. It must also keep the true-map comparison, the block-test result and the scope of one
  antenna, one layer and known noise power.
- Styling that looks out of place in an IEEE paper, such as gradients, heavy boxes, decorative
  icons or coloured table cells.

## Constraints

- IEEEtran conference template, two columns. Overleaf builds with pdflatex and Times, and page
  counts are checked with the Times build of `development.md`.
- A new file `conference-v17.tex`. Earlier versions stay untouched, and new figures go to
  `figures/v17/` in the paper repository.
- The writing rules of the author: no colons or semicolons in prose, every equation displayed and
  explained, light notation, no "unexplained" for the excess power.
- Code runs on CPU and CUDA and reads and writes through `data_dir()` and `results_dir()`.
- Earlier figures must stay reproducible. The commit before the restyle gets the tag `paper-v16`,
  and `reproducing.md` says that figures of v16 and earlier come from that tag.

## Approaches

Codex measured the body at 18.34 columns and the references at 1.54. Seven pages hold 14 columns,
so about 5.9 columns have to go.

- **A, fewer and larger figures in one style (chosen by the author).** Remove whole pieces that
  the story leans on least, redraw the rest as one set and tighten the prose throughout.
- **B, a short paper and an extended version.** The same seven-page paper, with the current long
  version kept as an extended version that holds what A removes. Nothing is lost, but two
  documents must be kept in step, and with no venue the long one has no use yet. Not chosen.
- **C, keep every figure and shrink them all.** Dropped, because the figures are already too small
  to read in print.

## Decisions

### The author's

- Algorithm 1 is removed.
- The abstract drops to about 150 words.
- All captions get short.
- The references drop to about 20.

### Mine, within approach A

**Cuts and their estimated savings in columns** (Codex's measurements, adjusted to these choices).

| Cut | Columns |
| --- | ---: |
| Algorithm 1 removed, Fig. 1 carries the equation numbers of each step | 0.24 |
| Fig. 5 (U-Net process) removed, the architecture in one sentence | 0.30 |
| Cost section and Table II become one paragraph | 0.97 |
| Abstract, introduction and conclusion tightened, contributions stated once | 0.67 |
| System model tightened | 0.40 |
| Pilot weights text tightened, Fig. 3 shorter with all four panels | 0.38 |
| U-Net text tightened, Table I down to two rows | 0.45 |
| Fig. 2 down to two attack rows | 0.25 |
| Fig. 7 removed (its numbers are already in the text) | 0.36 |
| Setup tightened | 0.21 |
| Results prose tightened | 0.43 |
| Fig. 6 down to one row of four panels | 0.35 |
| Excess power, shrinkage and maps text tightened | 0.43 |
| Table III caption shortened | 0.08 |
| References from 35 to about 20 | 0.66 |
| All other captions shortened | 0.27 |
| **Total** | **6.45** |

The margin of about half a column over the 5.9 needed is partly spent on the larger lettering,
so these go next, in this order, if the build is still too long. The link inset of Fig. 1(a),
then the weight strips of Fig. 4 (replaced by two annotations), then panel (b) of Fig. 3, then the
pulsed and every-pilot rows of Table III (moved to the text). After that, text the plan does not
protect goes, such as the comparison with the narrower U-Net. The displays added in v15 stay
unless the author agrees to merge or drop one.

**Figures.**

- Fig. 1 keeps both parts and gets the equation number of each step next to its block, which takes
  over the job of Algorithm 1. Lettering at 8 pt (`\footnotesize`), the optional detector lane in a
  light grey dashed box, the jammer in the jammed colour below.
- Fig. 2 keeps the rows of the pilot-only block and of the hopping jammer on pilots and data. The
  pulsed row goes. The two power columns use the `cividis` colour map on one shared scale from 0 to
  1.5, labelled as power over $S_J$. The maps show DMRS cells in pale blue-grey and marked cells
  in the jammed colour, and the outline of the jammed cells is dark with a thin white underlay.
- Fig. 3 keeps its four panels (the subspace panel is the author's request of v16), shorter, with
  frameless legends or direct labels.
- Fig. 4 keeps both panels and the weight strips, restyled.
- Fig. 6 keeps four panels in one full-width row, the current (a) QPSK block on the pilots, (c)
  QPSK hopping on pilots and data, (f) 16-QAM hopping and (h) 64-QAM hopping on pilots and data.
  At most six receivers per panel, one frameless legend for the figure. The every-pilot result
  stays in Table III. The second DMRS symbol keeps one sentence with its block-on-pilots numbers
  at +9 dB from the v14 runs (`results/v14/d2_9`), and its every-pilot numbers, which came from
  the sweep behind the old panel (k), leave with that panel.
- Fig. 5 and Fig. 7 are removed.

**One style for all figures** (set in `plotting.py`).

- Colour with a meaning, from the colour-blind-safe Okabe–Ito set. Clean is blue `#0072B2` with
  open markers, jammed is vermilion `#D55E00` with filled markers, DMRS is pale blue-grey
  `#B9C8DA`, and a jammed span is tinted `#F8E8DF`.
- Receivers keep one style wherever they appear. The baseline is black and dotted, the PRB average
  grey and dashed with open squares, shrinkage without a map bluish green `#009E73` with diamonds,
  the EVM map reddish purple `#CC79A7` and dash-dotted, the U-Net map blue with filled circles and
  the true map charcoal `#333333` with open triangles. Markers and dashes keep them apart in
  grayscale.
- Axis labels and panel titles at 9 pt, ticks and legends at 8 pt, nothing smaller. The explicit
  small font sizes in the figure functions go. This minimum is for the figures. A table may stay
  at `\scriptsize` where its width needs it, as Table III does.
- Light grid `#DADADA` at 0.4 pt, axes at 0.6 pt, panel letters left-aligned in the titles.

**Tables.** Table I has one row per number of DMRS symbols, with the F1 range and the largest
share of clean cells marked over the conditions in training, next to the pulsed jammer that was
not in training. Table III keeps all its rows, aligns decimals with `siunitx`, renames the columns
"Block test" and "True map", and gets a three-line caption, with the definitions of +W and +S in a
note below the table.

**Text.**

- The abstract leads with the estimator and gives one sentence each to the hopping result, the QAM
  result with a map and the cost, each with its operating point.
- The introduction gets one compact related-work paragraph grouped by what a receiver does with
  its evidence, then the two questions, then three short contributions.
- The setup says once that the gains in the text are paired over the slots that both receivers
  decoded, so they can differ slightly from the difference of two entries of Table III.
- The results give each finding with one or two numbers and its mechanism, without repeating
  what a table already shows. The block-test diagnosis gets shorter.
- The conclusion is one paragraph.
- The cost paragraph keeps the practicality account the author asked for in v12. It says in one
  sentence that the receiver is an implementation-based model in 3GPP's AI/ML terms and needs no
  change at the UE, and that the U-Net, at 0.84 ms against a slot of 0.5 ms, would be pipelined
  over cores or run on an accelerator, as done for an uplink interference detector next to a 5G
  base station.
- Codex's three rewrites (abstract, cost paragraph, QAM paragraph) are starting points, to be
  checked against the numbers and rewritten in the author's voice.
- `microtype` for better line breaking.

**References.** Keep a reference when it supports a claim the paper makes or positions the work
against its closest prior work, with one citation per point, and drop those whose sentence is cut.
A starting list of the 20 to keep is `pirayesh2022jamming`, `clancy2011efficient`, `3gpp38913`,
`ornek2024advanced`, `mehrabian2026robust`, `han2008ofdm`, `sanguinetti2011bicm`,
`valenti2001iterative`, `honkala2021deeprx`, `oran2026cus`, `lincoln2012maximum`,
`morris1983parametric`, `dersimonian1986meta`, `ronneberger2015unet`, `edfors1998ofdm`,
`gpp20265g`, `li1998robust`, `hoydis2022sionna`, `3gpp38901` and `newcombe1998improved`, plus
`3gpp38843` and `santhi2025interforan` for the practicality sentence, 22 in all.

## Order of work

1. Tag `paper-v16`, branch `paper-v17` from main.
2. Restyle `plotting.py` and redraw Fig. 2 and Fig. 6 first. Show them to the author before
   redrawing the rest, because the look is the author's to judge.
3. Redraw Figs. 3 and 4 and update the TikZ of Fig. 1, all into `results/v17/figures`, and copy
   them to `figures/v17/`.
4. Write `conference-v17.tex` with the cuts, captions, references and prose.
5. Build in Times, check seven pages, no overfull lines and no lettering below 8 pt, and use the
   fallback cuts only if needed.
6. Codex reads v17 as a newcomer, for prose and figures. Fix what holds up.
7. Push v17 to Overleaf. Commit the code, tests and notes on `paper-v17` and open a PR.

## Left to the builder

- The wording of every rewritten paragraph, within the rules above.
- Exact figure heights, tick positions and where a direct label fits better than a legend.
- Small changes to the reference list, within the rule.
- Whether Table III uses `siunitx` or manual alignment, if `siunitx` conflicts with the template.

## Questions from the builder check

A fresh reader of this plan asked four questions. Each was settled without the author, as noted.

1. Whether the cost paragraph keeps the 3GPP framing and the remedy for the U-Net's time. It does,
   because the author asked for it in v12 (see Text above).
2. Whether the 8 pt minimum covers tables. It covers the figures only (see the style rules).
3. What gives if the build is still too long after the fallback cuts. Unprotected text first, and
   the v15 displays only with the author's agreement (see the cuts).
4. Where the second-DMRS results go. One sentence from the v14 runs (see Figures).

It also found that the cut table adds up to 6.45 columns, not 6.02 as first written.

## Outcome

`conference-v17.tex` is seven pages in the Times build, references included, with about six lines
to spare and no overfull lines. The abstract has 158 words instead of 253, the references number
22 instead of 35, and the captions run to two or three lines. Every figure was redrawn from
existing results and no number changed. The tables and figures were renumbered, so the BLER table
is now Table I and the BLER figure Fig. 5.

Where the build departed from the plan, all to reach seven pages without shrinking a figure.

- Fig. 1 lost its link inset (the first fallback) and shows the receiver alone, with the equation
  of each step in its block, which takes over the job of Algorithm 1.
- The detection table became one sentence in the U-Net subsection, since its two rows of numbers
  read as well in the text.
- The delay-subspace solve of the cost section is described in words without its display, which
  dated from v12 and was not one of the displays added in v15.
- Text the plan did not protect went, namely the comparison with the narrower U-Net, the cost of
  shrinkage without a jammer for QAM, the spillover of the residual onto the next PRBs, the LDPC
  comparison and the detailed rule of the block test.
- Figs. 2 to 5 kept every planned panel, slightly shorter than first drawn, and the legends of
  Fig. 3 sit in a row above the data of each panel.
