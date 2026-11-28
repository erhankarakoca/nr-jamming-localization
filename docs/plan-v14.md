# Plan for paper v14

Written on 28 November 2026. The author asked what v13 still needs and whether to fix, improve or
change anything, with Codex consulted. There is no venue yet. The paper may grow to ten pages, but
only for things that earn their place.

## Two reviews

Codex reviewed v13 as a TPC member would (score 2 of 5, weak reject, confidence 4 of 5) with the
code and the run data at hand. A separate read of the rendered pages came to the same main points.

1. **Attribution.** The baseline receiver also changes the channel interpolator, so the gain over
   it mixes the interpolator, the pilot weights and the jamming estimate.
2. **A weak comparator.** The EVM map scores only data cells, so it cannot mark a pilot by
   construction. A reviewer would ask whether the U-Net beats a classical map that also tests the
   pilots.
3. **Novelty against the closest estimators.** Each of them fixes how much it pools in advance.
4. **Scope and precision errors.** Several quoted bounds and captions were wrong or loose (below).

## Decisions

| Item | Decision |
| --- | --- |
| Scope and caption errors | Fixed in `conference-v14.tex` (list below) |
| Attribution | New receivers `lmmse` (existing) and `nomap_pw` (pilot weights, no jamming power), Table III |
| Classical pilot-aware map | `block_shrink`, the block test of section 11 with shrinkage, Table III and one paragraph |
| Contrast with the closest estimators | One sentence in the introduction, checked against the related-work notes |
| U-Net figure | Label moved off the arrow, padding to 16 symbols stated |
| Cutting Algorithm 1 or Fig. 5 | Wait for a venue |
| ResNet comparator | Stays out (author's decision of 26 November) |
| Estimator calibration, noise-power mismatch, several antennas | Extension |

Fixes in the text. The 2.3-point bound holds only for the hopping sweeps (the every-pilot sweep
reaches 6 points). The 3-point QAM bound is against the true map with shrinkage. The Fig. 4 caption
named bars that are short lines and did not explain the shading. Table I pools all carrier cells,
attacks and JSRs, and its false alarms are over scored clean cells. Table II times the whole
receiver with the full solve. A second DMRS symbol also shrinks the transport block at the same
MCS. The PRB average is taken on the data cells, unlike the O-RAN measurement on the DMRS.

## The runs

`experiments.paper_v14` repeats every +9 dB case of v11 with the same options on the CPU and
decodes every receiver of v11 together with the new ones, so that all +9 dB numbers in the text
and in Table III come from paired runs. The two-DMRS case decodes only the pilot attack, the only
one the text quotes.

Two things learned on the way.

- The +9 dB runs of v11 drew their slots on Colab's GPU, so their slots cannot be reproduced on the
  CPU and new receivers cannot be paired with them.
- Within one run every receiver sees the same slots, but the slots of later batches depend on which
  receivers are still decoding. Two runs with different receiver sets therefore drift apart after
  the first batches (seen on the pulsed and the QAM hopping cases). Pair only within one run.

## Outcome

See section 32 of [results.md](results.md). In short, each part of the receiver handles one kind
of attack, the jamming estimate hurts slightly when only the pilots are jammed, and the block test
matches the U-Net on a block that jams only the data but fails when a block jams pilots and data,
because it leaves about one jammed data row in eight unmarked.
