import numpy as np
import pytest

from uplift.metrics import (
    auuc,
    decile_table,
    qini_coefficient,
    qini_curve,
    recovery,
    true_gain_curve,
)


def test_qini_curve_by_hand():
    # Two treated buyers ranked first, then control customers.
    y = np.array([1, 1, 0, 1])
    t = np.array([1, 1, 0, 0])
    score = np.array([4, 3, 2, 1])
    fr, q = qini_curve(y, t, score, n_points=5)
    # At 100%: Y_t - Y_c * N_t / N_c = 2 - 1 * 2 / 2 = 1, divided by N = 4.
    assert q[-1] == pytest.approx(0.25)
    assert q[0] == 0.0


def test_good_score_beats_random(campaign):
    y, t = campaign["converted"].to_numpy(), campaign["treatment"].to_numpy()
    rng = np.random.default_rng(0)
    good = qini_coefficient(y, t, campaign["true_uplift"].to_numpy())
    rand = qini_coefficient(y, t, rng.random(len(y)))
    assert good > 0.008
    assert abs(rand) < 0.003
    assert auuc(y, t, campaign["true_uplift"].to_numpy()) > auuc(y, t, rng.random(len(y)))


def test_true_gain_curve_ends_at_ate(campaign):
    fr, g = true_gain_curve(campaign["true_uplift"], campaign["expected_uplift"])
    assert g[-1] == pytest.approx(campaign["true_uplift"].mean())


def test_recovery_and_deciles(campaign):
    rec = recovery(campaign["expected_uplift"], campaign["true_uplift"])
    assert rec["spearman"] > 0.5
    d = decile_table(
        campaign["expected_uplift"],
        campaign["true_uplift"],
        campaign["converted"],
        campaign["treatment"],
    )
    assert len(d) == 10
    assert d["true"].iloc[0] > d["true"].iloc[-1]
