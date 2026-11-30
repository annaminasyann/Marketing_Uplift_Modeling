import numpy as np
import pytest

from uplift.policy import BUDGETS, Economics, budget_table, campaign_summary, top_fraction


def test_top_fraction():
    m = top_fraction(np.array([0.1, 0.9, 0.5, 0.3]), 0.5)
    assert m.tolist() == [False, True, True, False]


def test_incremental_profit_formula(campaign):
    econ = Economics(margin=0.4, discount=0.1, contact_cost=0.5)
    row = campaign.iloc[[0]]
    v, p0, p1 = row["avg_order_value"].iloc[0], row["p0"].iloc[0], row["p1"].iloc[0]
    expected = v * (p1 * 0.3 - p0 * 0.4) - 0.5
    assert econ.true_incremental_profit(row).iloc[0] == pytest.approx(expected)


def test_estimated_profit_tracks_true_profit(campaign):
    econ = Economics()
    everyone = np.ones(len(campaign), dtype=bool)
    est = econ.estimated_incremental_profit(campaign, everyone)
    true = econ.true_incremental_profit(campaign).sum()
    assert est == pytest.approx(true, rel=0.35)


def test_budget_table_and_summary(campaign):
    econ = Economics()
    scores = {"oracle": econ.true_incremental_profit(campaign).to_numpy()}
    table = budget_table(campaign, scores, econ)
    assert len(table) == 2 * len(BUDGETS)
    oracle = table[table.policy == "oracle"].set_index("budget")["true_incr_profit"]
    rand = table[table.policy == "random"].set_index("budget")["true_incr_profit"]
    assert (oracle >= rand - 1e-9).all()
    # Targeting everyone is the same whatever the ranking.
    assert oracle.loc[1.0] == pytest.approx(rand.loc[1.0])
    s = campaign_summary(campaign, top_fraction(scores["oracle"], 0.3), econ)
    assert s["targeted"] == 6000 and s["roi"] > 0
