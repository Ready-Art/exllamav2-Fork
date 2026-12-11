"""Ctx-adaptive draft window policy tests (pure function, CPU).

The policy fits per-position acceptance p to the acc/round EMA and picks W
maximizing (1 + p + ... + p^W) / (nondraft + W*draft_step), with 3% hysteresis.
"""

from exllamav2.mtp_mp import _adaptive_window


def test_high_acceptance_keeps_base_window():
    # p~0.8 at W=3: acc = .8+.64+.512 = 1.952; draft 2ms/step, nondraft 20ms
    assert _adaptive_window(3, 3, 1.952, 2.0, 20.0) == 3


def test_long_context_low_acceptance_shrinks():
    # acc 0.7 at W=3 -> p~0.456: W=2 wins (1.662/24 > 1.7/26)
    assert _adaptive_window(3, 3, 0.7, 2.0, 20.0) == 2


def test_very_low_acceptance_shrinks_to_one():
    # acc 0.2 at W=3 -> p~0.167: W=1 wins
    assert _adaptive_window(3, 3, 0.2, 2.0, 20.0) == 1


def test_cheap_draft_high_acceptance_grows():
    # current W=1, acc measured at W=1 = 0.8 -> p=0.8; draft 0.5ms, nondraft 20
    # tp(3) = 2.952/21.5 = 0.1373 > tp(1) = 1.8/20.5 = 0.0878 -> grow to 3
    assert _adaptive_window(3, 1, 0.8, 0.5, 20.0) == 3


def test_hysteresis_blocks_marginal_gain():
    # p~0.5 region where W=2 vs W=3 differ < 3%: stay at current
    # acc at W=2 = .5+.25 = .75; nondraft 10, draft 2:
    # tp(2) = 1.75/14 = .125; tp(3) = 1.875/16 = .1172 -> stays 2 (no grow)
    assert _adaptive_window(3, 2, 0.75, 2.0, 10.0) == 2


def test_base_window_one_is_noop():
    assert _adaptive_window(1, 1, 0.5, 2.0, 20.0) == 1


def test_zero_costs_noop():
    assert _adaptive_window(3, 3, 1.0, 0.0, 20.0) == 3
    assert _adaptive_window(3, 3, 1.0, 2.0, 0.0) == 3