"""Report figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uplift.metrics import qini_curve

COLORS = {
    "oracle": "#222222",
    "best_possible": "#777777",
    "random": "#bbbbbb",
    "response_model": "#c0392b",
    "s_learner": "#6a9f58",
    "t_learner": "#d9822b",
    "x_learner": "#1f6fb2",
    "dr_learner": "#8e44ad",
}


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def plot_qini(test: pd.DataFrame, scores: dict[str, np.ndarray], out: Path) -> Path:
    """Qini curves on the test set, with the random line."""
    y, t = test["converted"].to_numpy(), test["treatment"].to_numpy()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    end = None
    for name, s in scores.items():
        fr, q = qini_curve(y, t, s)
        ls = "--" if name in ("oracle", "best_possible") else "-"
        ax.plot(fr, q * 1000, label=name, color=COLORS.get(name), ls=ls, lw=1.6)
        end = q[-1]
    ax.plot([0, 1], [0, end * 1000], color=COLORS["random"], lw=1.2, label="random")
    ax.set_xlabel("share of customers targeted (sorted by score)")
    ax.set_ylabel("incremental conversions per 1,000 customers")
    ax.set_title("Qini curves on the test set")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_profit(table: pd.DataFrame, policies: list[str], out: Path) -> Path:
    """Estimated and true incremental profit by budget."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, col, title in zip(
        axes,
        ["est_incr_profit", "true_incr_profit"],
        ["Estimated from test data", "True (from the simulator)"],
        strict=True,
    ):
        for p in policies:
            sub = table[table["policy"] == p]
            ls = "--" if p in ("oracle", "best_possible") else "-"
            ax.plot(sub["budget"], sub[col], label=p, color=COLORS.get(p), ls=ls, lw=1.6)
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("share of customers targeted")
        _style(ax)
    axes[0].set_ylabel("incremental profit per 10,000 customers ($)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_deciles(deciles: pd.DataFrame, model: str, out: Path) -> Path:
    """Predicted, true and observed uplift by predicted decile."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = deciles["decile"].to_numpy()
    w = 0.27
    ax.bar(x - w, deciles["predicted"] * 100, w, label="predicted", color=COLORS[model])
    ax.bar(x, deciles["true"] * 100, w, label="true (simulator)", color="#222222")
    ax.bar(
        x + w,
        deciles["observed"] * 100,
        w,
        label="observed in test data",
        color="#bbbbbb",
    )
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set_xticks(x)
    ax.set_xlabel(f"decile of predicted uplift ({model}), 1 = highest")
    ax.set_ylabel("uplift (percentage points)")
    ax.set_title("Recovered versus true uplift")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_segments(shares: pd.DataFrame, out: Path) -> Path:
    """Share of each hidden group that each policy targets."""
    fig, ax = plt.subplots(figsize=(8, 4))
    shares.plot.bar(ax=ax, color=[COLORS.get(c, "#999999") for c in shares.columns], width=0.8)
    ax.set_ylabel("share of the group that gets the promotion")
    ax.set_xlabel("")
    ax.set_ylim(0, 1)
    ax.set_title("Who gets the promotion at the recommended budget")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out
