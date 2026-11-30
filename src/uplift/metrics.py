"""Uplift evaluation: Qini and uplift curves, AUUC, and checks against the truth.

Curves are computed on a randomized test set. Customers are sorted by the
model score; for the top fraction phi we compare treated and control
customers inside that group.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _cumulative(y: np.ndarray, t: np.ndarray, score: np.ndarray):
    order = np.argsort(-score, kind="stable")
    y, t = np.asarray(y, float)[order], np.asarray(t, int)[order]
    n_t = np.cumsum(t)
    n_c = np.cumsum(1 - t)
    y_t = np.cumsum(y * t)
    y_c = np.cumsum(y * (1 - t))
    return n_t, n_c, y_t, y_c


def qini_curve(
    y: np.ndarray, t: np.ndarray, score: np.ndarray, n_points: int = 101
) -> tuple[np.ndarray, np.ndarray]:
    """Qini curve: incremental conversions among the top phi, per customer in the population.

    ``Q(phi) = (Y_t - Y_c * N_t / N_c) / N``, evaluated on ``n_points`` fractions.
    """
    n = len(y)
    n_t, n_c, y_t, y_c = _cumulative(y, t, score)
    ratio = np.divide(n_t, n_c, out=np.zeros(n, float), where=n_c > 0)
    q = (y_t - y_c * ratio) / n
    fracs = np.linspace(0, 1, n_points)
    idx = np.clip((fracs * n).astype(int) - 1, 0, n - 1)
    values = np.where(fracs == 0, 0.0, q[idx])
    return fracs, values


def uplift_curve(
    y: np.ndarray, t: np.ndarray, score: np.ndarray, n_points: int = 101
) -> tuple[np.ndarray, np.ndarray]:
    """Uplift curve: ``(mean_t - mean_c)`` within the top phi, times phi."""
    n = len(y)
    n_t, n_c, y_t, y_c = _cumulative(y, t, score)
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = np.where((n_t > 0) & (n_c > 0), y_t / n_t - y_c / n_c, 0.0)
    k = np.arange(1, n + 1)
    u = diff * k / n
    fracs = np.linspace(0, 1, n_points)
    idx = np.clip((fracs * n).astype(int) - 1, 0, n - 1)
    values = np.where(fracs == 0, 0.0, u[idx])
    return fracs, values


def area(fracs: np.ndarray, values: np.ndarray) -> float:
    """Trapezoid area under a curve on [0, 1]."""
    return float(np.trapezoid(values, fracs))


def auuc(y: np.ndarray, t: np.ndarray, score: np.ndarray) -> float:
    """Area under the uplift curve."""
    return area(*uplift_curve(y, t, score))


def qini_coefficient(y: np.ndarray, t: np.ndarray, score: np.ndarray) -> float:
    """Area between the Qini curve and the random-targeting line."""
    fracs, q = qini_curve(y, t, score)
    random_line = fracs * q[-1]
    return area(fracs, q) - area(fracs, random_line)


def true_gain_curve(
    true_uplift: np.ndarray, score: np.ndarray, n_points: int = 101
) -> tuple[np.ndarray, np.ndarray]:
    """Noise-free version of the Qini curve, using the simulator's true uplift."""
    order = np.argsort(-score, kind="stable")
    cum = np.cumsum(np.asarray(true_uplift, float)[order]) / len(score)
    fracs = np.linspace(0, 1, n_points)
    idx = np.clip((fracs * len(score)).astype(int) - 1, 0, len(score) - 1)
    return fracs, np.where(fracs == 0, 0.0, cum[idx])


def recovery(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """How well predicted uplift matches the true uplift."""
    pred, truth = np.asarray(pred, float), np.asarray(truth, float)
    return {
        "spearman": float(spearmanr(pred, truth).statistic),
        "rmse": float(np.sqrt(np.mean((pred - truth) ** 2))),
        "mean_pred": float(pred.mean()),
        "mean_true": float(truth.mean()),
    }


def decile_table(pred: np.ndarray, truth: np.ndarray, y, t) -> pd.DataFrame:
    """Per predicted-uplift decile: mean predicted, true, and observed uplift."""
    df = pd.DataFrame({"pred": pred, "true": truth, "y": y, "t": t})
    df["decile"] = pd.qcut(-df["pred"].rank(method="first"), 10, labels=range(1, 11))
    rows = []
    for d, g in df.groupby("decile", observed=True):
        obs = g.loc[g["t"] == 1, "y"].mean() - g.loc[g["t"] == 0, "y"].mean()
        rows.append(
            {
                "decile": int(d),
                "predicted": g["pred"].mean(),
                "true": g["true"].mean(),
                "observed": obs,
                "n": len(g),
            }
        )
    return pd.DataFrame(rows)
