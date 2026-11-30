"""Deterministic synthetic data for a randomized promotion campaign.

Every customer belongs to one of four latent groups that marketing people
talk about:

- persuadables buy only if they get the promotion
- sure things buy anyway, so the discount is wasted on them
- lost causes do not buy either way
- sleeping dogs are less likely to buy when contacted

The group is not observed. It is drawn from the customer's features, so a
model can learn it only through the features. The true conversion
probabilities with and without the promotion (``p0``, ``p1``) are stored, so
the estimated effects can be checked against the truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEGMENTS = ("persuadable", "sure_thing", "lost_cause", "sleeping_dog")
FEATURES = [
    "recency_days",
    "frequency_12m",
    "avg_order_value",
    "tenure_months",
    "email_open_rate",
    "discount_share",
    "app_user",
    "channel",
    "age_group",
]
CATEGORICAL = ["channel", "age_group"]
# Scales the group logits. Higher means the features pin down the hidden group better.
SHARPNESS = 2.0


@dataclass(frozen=True)
class CampaignConfig:
    """Size, seed and treatment share of the simulated campaign."""

    n: int = 60_000
    treat_share: float = 0.5
    seed: int = 2026


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def simulate_campaign(config: CampaignConfig | None = None) -> pd.DataFrame:
    """Simulate customers, the random assignment and the outcomes.

    Columns: the features in ``FEATURES``, ``treatment`` (0/1), ``converted``
    (0/1), ``revenue``, and the hidden truth ``segment``, ``p0``, ``p1``,
    ``true_uplift``.
    """
    cfg = config or CampaignConfig()
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n

    recency = np.round(rng.exponential(60, n) + 1).clip(1, 365)
    frequency = rng.poisson(np.exp(rng.normal(1.0, 0.7, n))).clip(0, 40)
    aov = np.round(np.exp(rng.normal(np.log(55), 0.45, n)), 2)
    tenure = rng.integers(1, 97, n)
    open_rate = rng.beta(2, 5, n)
    discount_share = rng.beta(1.5, 4, n)
    app_user = rng.binomial(1, 0.35, n)
    channel = rng.choice(["web", "app", "store"], n, p=[0.5, 0.3, 0.2])
    channel = np.where(app_user == 1, np.where(rng.random(n) < 0.7, "app", channel), channel)
    age_group = rng.choice(["18-24", "25-34", "35-49", "50+"], n, p=[0.15, 0.35, 0.3, 0.2])

    r = np.log1p(recency) / np.log(366)  # 0 (recent) to 1 (a year ago)
    f = np.log1p(frequency) / np.log(41)
    logits = np.column_stack(
        [
            # persuadable: coupon lovers who still read emails, moderately recent
            -1.6 + 4.0 * discount_share + 2.0 * open_rate - 1.5 * np.abs(r - 0.6),
            # sure thing: recent and frequent
            -0.4 + 3.5 * f - 2.0 * r + 0.3 * app_user,
            # lost cause: gone for a long time, low engagement
            -0.7 + 3.0 * r - 2.0 * open_rate - 1.5 * f,
            # sleeping dog: loyal, long tenure, buys at full price, dislikes promos
            -1.6 + 2.0 * f + 0.02 * tenure - 4.0 * discount_share + 0.6 * (age_group == "50+"),
        ]
    )
    probs = _softmax(SHARPNESS * logits)
    seg_idx = (probs.cumsum(axis=1) > rng.random(n)[:, None]).argmax(axis=1)
    segment = np.asarray(SEGMENTS)[seg_idx]

    base_all = [
        0.05 + 0.05 * f,
        0.30 + 0.25 * f,
        0.01 + 0.01 * open_rate,
        0.20 + 0.15 * f,
    ]
    lift_all = [
        0.12 + 0.25 * discount_share,
        np.full(n, 0.01),
        np.full(n, 0.005),
        -0.09 - 0.04 * f,
    ]
    base = np.choose(seg_idx, base_all)
    lift = np.choose(seg_idx, lift_all)
    p0 = np.clip(base, 0.001, 0.95)
    p1 = np.clip(base + lift, 0.001, 0.95)
    # What any model could know at best: the uplift averaged over the group
    # probabilities given the features. The group itself stays hidden.
    by_group = []
    for k in range(len(SEGMENTS)):
        b_k = base_all[k]
        by_group.append(np.clip(b_k + lift_all[k], 0.001, 0.95) - np.clip(b_k, 0.001, 0.95))
    expected_uplift = (probs * np.column_stack(by_group)).sum(axis=1)

    treatment = rng.binomial(1, cfg.treat_share, n)
    p = np.where(treatment == 1, p1, p0)
    converted = rng.binomial(1, p)
    order_value = np.round(aov * np.exp(rng.normal(0, 0.25, n)), 2)
    revenue = np.where(converted == 1, order_value, 0.0)

    return pd.DataFrame(
        {
            "customer_id": np.arange(1, n + 1),
            "recency_days": recency.astype(int),
            "frequency_12m": frequency.astype(int),
            "avg_order_value": aov,
            "tenure_months": tenure,
            "email_open_rate": np.round(open_rate, 3),
            "discount_share": np.round(discount_share, 3),
            "app_user": app_user,
            "channel": channel,
            "age_group": age_group,
            "treatment": treatment,
            "converted": converted,
            "revenue": revenue,
            "segment": segment,
            "p0": p0,
            "p1": p1,
            "true_uplift": p1 - p0,
            "expected_uplift": expected_uplift,
        }
    )


def split(
    df: pd.DataFrame, seed: int = 7, frac: tuple[float, float, float] = (0.5, 0.2, 0.3)
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Random train / validation / test split."""
    idx = np.random.default_rng(seed).permutation(len(df))
    a = int(frac[0] * len(df))
    b = a + int(frac[1] * len(df))
    parts = (idx[:a], idx[a:b], idx[b:])
    return tuple(df.iloc[p].reset_index(drop=True) for p in parts)  # type: ignore[return-value]
