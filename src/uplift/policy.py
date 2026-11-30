"""Targeting policies, campaign economics and budget comparison."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

BUDGETS = tuple(round(0.05 * k, 2) for k in range(1, 21))


@dataclass(frozen=True)
class Economics:
    """Unit economics of the promotion.

    ``margin`` is the gross margin on an order, ``discount`` the share of the
    order value given away when a targeted customer buys, and
    ``contact_cost`` what it costs to send one promotion (SMS, email tooling,
    coupon handling).
    """

    margin: float = 0.40
    discount: float = 0.10
    contact_cost: float = 0.50

    def true_incremental_profit(self, df: pd.DataFrame) -> np.ndarray:
        """Expected profit change from targeting each customer, using the true p0, p1.

        Targeted: ``p1 * v * (margin - discount) - contact_cost``.
        Not targeted: ``p0 * v * margin``.
        """
        v = df["avg_order_value"].to_numpy()
        return v * (df["p1"] * (self.margin - self.discount) - df["p0"] * self.margin) - (
            self.contact_cost
        )

    def estimated_incremental_profit(self, df: pd.DataFrame, targeted: np.ndarray) -> float:
        """Inverse-propensity estimate of the profit change from targeting ``targeted``.

        Uses only observed data from the randomized test set: treated
        customers stand in for "what if we target them", control customers
        for "what if we do not".
        """
        t = df["treatment"].to_numpy()
        rev = df["revenue"].to_numpy()
        e = t.mean()
        treated_value = t / e * (rev * (self.margin - self.discount) - self.contact_cost)
        control_value = (1 - t) / (1 - e) * rev * self.margin
        return float(np.sum((treated_value - control_value)[targeted]))


def top_fraction(score: np.ndarray, fraction: float) -> np.ndarray:
    """Boolean mask of the highest-scoring ``fraction`` of customers."""
    k = int(round(fraction * len(score)))
    mask = np.zeros(len(score), dtype=bool)
    mask[np.argsort(-score, kind="stable")[:k]] = True
    return mask


def budget_table(
    df: pd.DataFrame, scores: dict[str, np.ndarray], econ: Economics, per: int = 10_000
) -> pd.DataFrame:
    """Incremental conversions and profit per ``per`` customers, by policy and budget.

    True values use the simulator's probabilities. Estimated values use only
    the observed outcomes. Random targeting is the expected value of picking
    customers at random, which is the budget share of targeting everyone.
    """
    n = len(df)
    scale = per / n
    true_uplift = df["true_uplift"].to_numpy()
    true_profit = econ.true_incremental_profit(df)
    all_mask = np.ones(n, dtype=bool)
    everyone_est = econ.estimated_incremental_profit(df, all_mask)
    rows = []
    for b in BUDGETS:
        rows.append(
            {
                "policy": "random",
                "budget": b,
                "true_incr_conversions": b * true_uplift.sum() * scale,
                "true_incr_profit": b * true_profit.sum() * scale,
                "est_incr_profit": b * everyone_est * scale,
            }
        )
        for name, s in scores.items():
            m = top_fraction(s, b)
            rows.append(
                {
                    "policy": name,
                    "budget": b,
                    "true_incr_conversions": true_uplift[m].sum() * scale,
                    "true_incr_profit": true_profit[m].sum() * scale,
                    "est_incr_profit": econ.estimated_incremental_profit(df, m) * scale,
                }
            )
    return pd.DataFrame(rows)


def best_budget(table: pd.DataFrame, policy: str, column: str = "est_incr_profit") -> float:
    """Budget with the highest value of ``column`` for one policy."""
    sub = table[table["policy"] == policy]
    return float(sub.loc[sub[column].idxmax(), "budget"])


def campaign_summary(df: pd.DataFrame, mask: np.ndarray, econ: Economics) -> dict[str, float]:
    """Cost, incremental results and ROI of targeting the customers in ``mask``.

    Cost is contact cost plus the expected discount paid out on orders from
    targeted customers. ROI is incremental profit divided by that cost.
    """
    sub = df[mask]
    v = sub["avg_order_value"].to_numpy()
    cost = econ.contact_cost * len(sub) + float(np.sum(sub["p1"] * v * econ.discount))
    true_profit = float(econ.true_incremental_profit(sub).sum())
    return {
        "targeted": int(mask.sum()),
        "true_incr_conversions": float(sub["true_uplift"].sum()),
        "true_incr_profit": true_profit,
        "est_incr_profit": econ.estimated_incremental_profit(df, mask),
        "campaign_cost": cost,
        "roi": true_profit / cost if cost > 0 else float("nan"),
    }
