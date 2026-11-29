"""Paper v16: the delay subspace seen from its eigenvectors, the first panel of Fig. 3."""

import numpy as np
import torch

from jamloc.experiments.figures import CFG, _pilot_weight_example
from jamloc.features import delay_subspace
from jamloc.recovery import _prior_basis


def test_subspace_sizes_quoted_in_the_text():
    # The pilots of one DMRS symbol of 12 PRBs (comb-2) span 72 x 60 kHz = 4.32 MHz, so a channel
    # with delays up to 3 us has about 4.32 MHz x 3 us = 13 degrees of freedom on them
    pilot_sc = torch.arange(0, 144, 2)
    assert round(pilot_sc.numel() * 2 * CFG.scs * CFG.tau_max) == 13
    # The residual keeps all but 1e-6 of the trace of C_pp, the low-rank solve all but 1e-9 of
    # the trace of C on every subcarrier, which falls off the same cliff
    assert delay_subspace(pilot_sc, CFG.scs, CFG.tau_max).shape[1] == 18
    basis, lam = _prior_basis(144, float(CFG.scs), float(CFG.tau_max), 1 - 1e-9)
    assert basis.shape[1] == 21
    assert int((lam > lam.max() / 2).sum()) == 13


def test_subspace_panel_of_the_example_slot():
    ex = _pilot_weight_example(6.0, 15.0)
    kept, eig, along = ex["kept"], ex["eig"], ex["along"]
    assert kept == 18 and eig.size == 72
    assert int((eig > eig.max() / 2).sum()) == 13  # about 13 large eigenvalues
    # Beyond the span, the channel's expected energy is more than 20 dB below the noise
    assert eig[kept] < 10 ** (-20 / 10)
    # Without jamming the other directions hold noise alone, on average the noise of one LS
    # value, and the jammer on PRBs 10-13 lifts them far above it
    assert 0.6 < along["clean"][kept:].mean() < 1.5
    assert along["jammed"][kept:].mean() > 30
    # Along the smooth fit the channel dominates both, so removing the jammer changes the energy
    # there much less than in the rough part
    inside = np.log10(along["jammed"][:kept].sum() / along["clean"][:kept].sum())
    outside = np.log10(along["jammed"][kept:].sum() / along["clean"][kept:].sum())
    assert inside < outside
