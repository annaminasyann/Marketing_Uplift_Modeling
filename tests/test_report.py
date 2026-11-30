import json

from uplift.data import CampaignConfig
from uplift.report import run


def test_report_runs_end_to_end(tmp_path):
    res = run(tmp_path, CampaignConfig(n=8000, seed=3))
    assert (tmp_path / "uplift_report.md").exists()
    for f in ("qini.png", "profit_by_budget.png", "uplift_deciles.png", "segments_targeted.png"):
        assert (tmp_path / "figures" / f).stat().st_size > 10_000
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["best_model"] == res["best_model"]
    assert 0.05 <= res["recommended_budget"] <= 1.0
