import numpy as np
import pytest

from uplift.data import split
from uplift.learners import LEARNERS, PropensityModel, TLearner, prepare
from uplift.metrics import recovery


@pytest.fixture(scope="module")
def fitted(campaign):
    train, _, test = split(campaign, frac=(0.6, 0.0, 0.4))
    X, t, y = prepare(train), train["treatment"].to_numpy(), train["converted"].to_numpy()
    Xt = prepare(test)
    preds = {n: cls(seed=1).fit(X, t, y).predict_uplift(Xt) for n, cls in LEARNERS.items()}
    return test, preds


@pytest.mark.parametrize("name", ["s_learner", "t_learner", "x_learner", "dr_learner"])
def test_uplift_learners_recover_the_ranking(fitted, name):
    test, preds = fitted
    rho = recovery(preds[name], test["expected_uplift"])["spearman"]
    assert rho > 0.6, f"{name}: spearman {rho:.2f}"
    assert abs(preds[name].mean() - test["true_uplift"].mean()) < 0.03


def test_uplift_learners_rank_groups_in_the_right_order(fitted):
    test, preds = fitted
    for name in ("t_learner", "x_learner"):
        means = {s: preds[name][test["segment"] == s].mean() for s in test["segment"].unique()}
        assert means["persuadable"] > means["sure_thing"] > means["sleeping_dog"]


def test_response_model_is_not_an_uplift_model(fitted):
    test, preds = fitted
    resp = recovery(preds["response_model"], test["expected_uplift"])["spearman"]
    best = recovery(preds["t_learner"], test["expected_uplift"])["spearman"]
    assert resp < best - 0.2


def test_t_learner_probabilities(campaign):
    X = prepare(campaign.head(4000))
    df = campaign.head(4000)
    m = TLearner().fit(X, df["treatment"].to_numpy(), df["converted"].to_numpy())
    p0, p1 = m.predict_outcomes(X)
    assert ((p0 >= 0) & (p0 <= 1) & (p1 >= 0) & (p1 <= 1)).all()


def test_propensity_is_about_half_in_a_randomized_test(campaign):
    X = prepare(campaign)
    e = PropensityModel().fit(X, campaign["treatment"].to_numpy()).predict(X)
    assert np.abs(e - 0.5).max() < 0.05
    # Works on a subset with a missing category level too.
    sub = X[X["channel"] != "store"]
    assert len(PropensityModel().fit(X, campaign["treatment"].to_numpy()).predict(sub)) == len(sub)
