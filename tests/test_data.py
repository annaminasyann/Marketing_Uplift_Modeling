import numpy as np

from uplift.data import SEGMENTS, CampaignConfig, simulate_campaign, split


def test_deterministic():
    cfg = CampaignConfig(n=500)
    assert simulate_campaign(cfg).equals(simulate_campaign(cfg))


def test_all_four_groups_with_the_right_sign(campaign):
    by_seg = campaign.groupby("segment")["true_uplift"].mean()
    assert set(by_seg.index) == set(SEGMENTS)
    assert by_seg["persuadable"] > 0.1
    assert 0 < by_seg["sure_thing"] < 0.02
    assert 0 < by_seg["lost_cause"] < 0.02
    assert by_seg["sleeping_dog"] < -0.05
    # Sure things buy a lot without the promotion, lost causes almost never.
    p0 = campaign.groupby("segment")["p0"].mean()
    assert p0["sure_thing"] > 0.3 > 0.02 > p0["lost_cause"]


def test_assignment_is_random(campaign):
    t = campaign["treatment"]
    assert abs(t.mean() - 0.5) < 0.02
    # Features are balanced between arms.
    diff = campaign.groupby("treatment")["recency_days"].mean().diff().iloc[-1]
    assert abs(diff) < 2


def test_observed_effect_matches_truth(campaign):
    obs = (
        campaign.loc[campaign.treatment == 1, "converted"].mean()
        - campaign.loc[campaign.treatment == 0, "converted"].mean()
    )
    assert abs(obs - campaign["true_uplift"].mean()) < 0.015


def test_expected_uplift_is_a_smoothed_truth(campaign):
    assert np.corrcoef(campaign["expected_uplift"], campaign["true_uplift"])[0, 1] > 0.6
    assert abs(campaign["expected_uplift"].mean() - campaign["true_uplift"].mean()) < 0.005


def test_split_sizes(campaign):
    tr, va, te = split(campaign)
    assert (len(tr), len(va), len(te)) == (10_000, 4_000, 6_000)
    assert len(set(tr.customer_id) & set(te.customer_id)) == 0
