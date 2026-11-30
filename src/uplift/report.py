"""Run the whole analysis and write reports/.

Usage::

    python -m uplift.report --out reports
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from uplift.data import SEGMENTS, CampaignConfig, simulate_campaign, split
from uplift.learners import LEARNERS, prepare
from uplift.metrics import (
    area,
    auuc,
    decile_table,
    qini_coefficient,
    recovery,
    true_gain_curve,
)
from uplift.plots import plot_deciles, plot_profit, plot_qini, plot_segments
from uplift.policy import (
    Economics,
    best_budget,
    budget_table,
    campaign_summary,
    top_fraction,
)

UPLIFT_MODELS = ["s_learner", "t_learner", "x_learner", "dr_learner"]


def fit_and_score(train: pd.DataFrame, others: list[pd.DataFrame], seed: int = 0):
    """Fit every learner on ``train`` and score each frame in ``others``."""
    X = prepare(train)
    t, y = train["treatment"].to_numpy(), train["converted"].to_numpy()
    scores: list[dict[str, np.ndarray]] = [{} for _ in others]
    timings = {}
    for name, cls in LEARNERS.items():
        t0 = time.perf_counter()
        model = cls(seed=seed).fit(X, t, y)
        timings[name] = time.perf_counter() - t0
        for i, frame in enumerate(others):
            scores[i][name] = model.predict_uplift(prepare(frame))
    return scores, timings


def model_table(test: pd.DataFrame, scores: dict[str, np.ndarray], val_qini: dict) -> pd.DataFrame:
    """Uplift metrics on the test set for every scoring rule."""
    y, t = test["converted"].to_numpy(), test["treatment"].to_numpy()
    rows = []
    for name, s in scores.items():
        rec = recovery(s, test["true_uplift"])
        rows.append(
            {
                "model": name,
                "val_qini": val_qini.get(name, np.nan),
                "qini": qini_coefficient(y, t, s),
                "auuc": auuc(y, t, s),
                "true_gain_auc": area(*true_gain_curve(test["true_uplift"], s)),
                "spearman_vs_true": rec["spearman"],
                "spearman_vs_best_possible": recovery(s, test["expected_uplift"])["spearman"],
                "rmse_vs_true": rec["rmse"],
            }
        )
    return pd.DataFrame(rows)


def segment_shares(test: pd.DataFrame, masks: dict[str, np.ndarray]) -> pd.DataFrame:
    """Share of each hidden group that is targeted under each policy."""
    seg = test["segment"]
    return pd.DataFrame(
        {name: [m[seg == s].mean() for s in SEGMENTS] for name, m in masks.items()},
        index=list(SEGMENTS),
    )


def _table(df: pd.DataFrame, fmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, float):
                cells.append("" if v != v else fmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run(out: Path, config: CampaignConfig | None = None) -> dict:
    """Full analysis; returns the numbers written to ``results.json``."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    econ = Economics()
    df = simulate_campaign(config)
    train, val, test = split(df)
    (val_scores, test_scores), timings = fit_and_score(train, [val, test])

    val_qini = {
        n: qini_coefficient(val["converted"], val["treatment"], s) for n, s in val_scores.items()
    }
    best = max(UPLIFT_MODELS, key=lambda n: val_qini[n])

    # Reference rankings that a real model cannot have.
    refs = {
        "best_possible": test["expected_uplift"].to_numpy(),
        "oracle": test["true_uplift"].to_numpy(),
    }
    metrics = model_table(test, {**test_scores, **refs}, val_qini)

    # Choose the budget on validation data, report it on test data.
    val_budget = budget_table(val, {best: val_scores[best]}, econ)
    budget = best_budget(val_budget, best)
    profit_ref = {"oracle": econ.true_incremental_profit(test).to_numpy()}
    table = budget_table(test, {**test_scores, **refs, **profit_ref}, econ)

    random_scores = np.random.default_rng(0).random(len(test))
    masks = {
        best: top_fraction(test_scores[best], budget),
        "response_model": top_fraction(test_scores["response_model"], budget),
        "random": top_fraction(random_scores, budget),
        "everyone": np.ones(len(test), dtype=bool),
    }
    summary = pd.DataFrame(
        [{"policy": k, **campaign_summary(test, m, econ)} for k, m in masks.items()]
    )
    per = 10_000 / len(test)
    for c in (
        "true_incr_conversions",
        "true_incr_profit",
        "est_incr_profit",
        "campaign_cost",
    ):
        summary[c] = summary[c] * per
    summary["targeted"] = (summary["targeted"] * per).round().astype(int)
    shares = segment_shares(test, {k: masks[k] for k in (best, "response_model", "random")})
    deciles = decile_table(
        test_scores[best], test["true_uplift"], test["converted"], test["treatment"]
    )

    seg_means = pd.DataFrame(
        {n: pd.Series(s).groupby(test["segment"].to_numpy()).mean() for n, s in test_scores.items()}
    )
    seg_means["true"] = test.groupby("segment")["true_uplift"].mean()
    seg_means = seg_means.loc[list(SEGMENTS)]

    plot_qini(
        test,
        {**{n: test_scores[n] for n in LEARNERS}, **refs},
        out / "figures" / "qini.png",
    )
    plot_profit(
        table,
        ["random", "response_model", *UPLIFT_MODELS, "oracle"],
        out / "figures" / "profit_by_budget.png",
    )
    plot_deciles(deciles, best, out / "figures" / "uplift_deciles.png")
    plot_segments(shares, out / "figures" / "segments_targeted.png")

    metrics.to_csv(out / "model_metrics.csv", index=False)
    table.to_csv(out / "budget_table.csv", index=False)
    summary.to_csv(out / "campaign_summary.csv", index=False)

    results = {
        "n_customers": len(df),
        "split_sizes": [len(train), len(val), len(test)],
        "observed_ate_test": float(
            test.loc[test["treatment"] == 1, "converted"].mean()
            - test.loc[test["treatment"] == 0, "converted"].mean()
        ),
        "true_ate_test": float(test["true_uplift"].mean()),
        "segment_shares": df["segment"].value_counts(normalize=True).round(4).to_dict(),
        "best_model": best,
        "recommended_budget": budget,
        "fit_seconds": {k: round(v, 2) for k, v in timings.items()},
        "economics": econ.__dict__,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    tenth = table[np.isclose((table["budget"] * 100) % 10, 0)]
    wide = tenth.pivot(index="budget", columns="policy", values="est_incr_profit").reset_index()
    cols = ["budget", "random", "response_model", *UPLIFT_MODELS, "best_possible", "oracle"]
    wide = wide[cols]
    wide["budget"] = [f"{b:.0%}" for b in wide["budget"]]
    text = f"""# Uplift modeling report

{len(df):,} simulated customers, split {len(train):,} / {len(val):,} / {len(test):,}
(train / validation / test). Observed average effect of the promotion on the
test set: {results["observed_ate_test"]:+.4f} conversion rate (true:
{results["true_ate_test"]:+.4f}).

Best uplift model on validation Qini: **{best}**. Recommended budget (highest
estimated incremental profit on validation): **{budget:.0%}** of customers.

## Model comparison (test set)

{_table(metrics)}

`best_possible` ranks by the true uplift averaged over the hidden group given
the features, which is the best any model can learn. `oracle` uses the hidden
group too.

## Mean predicted uplift by hidden group (test set)

{_table(seg_means.reset_index(names="segment"))}

## Estimated incremental profit per 10,000 customers by budget (test set)

{_table(wide, "{:.0f}")}

## Campaign at the recommended budget, per 10,000 customers (test set)

{_table(summary, "{:.2f}")}

## Share of each group that gets the promotion

{_table(shares.reset_index(names="segment"), "{:.2f}")}

![qini](figures/qini.png)

![profit](figures/profit_by_budget.png)

![deciles](figures/uplift_deciles.png)

![segments](figures/segments_targeted.png)
"""
    (out / "uplift_report.md").write_text(text, encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(prog="uplift.report")
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--n", type=int, default=CampaignConfig.n)
    args = p.parse_args(argv)
    t0 = time.time()
    res = run(args.out, CampaignConfig(n=args.n))
    print(json.dumps(res, indent=2))
    print(f"done in {time.time() - t0:.0f}s, report in {args.out / 'uplift_report.md'}")


if __name__ == "__main__":
    main()
