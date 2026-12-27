"""Goal estimator: no look-ahead, published range at cold start, sensible coverage."""
from pathlib import Path

import numpy as np
import yaml

from pawtrust.goal_estimator import estimate_goal_range
from pawtrust.sim.simulate import simulate

ROOT = Path(__file__).resolve().parent.parent


def tables(n=2000, seed=31):
    c = yaml.safe_load((ROOT / "config" / "config.yaml").read_text())
    c["cases"]["n_cases"] = n
    c["seed"] = seed
    c["paths"]["adoption_csv"] = "does/not/exist.csv"
    return simulate(c, ROOT)


def test_cold_start_uses_published_range():
    t = tables()
    e = estimate_goal_range(t).merge(t["cases"][["case_id", "created_ts", "treatment_low_rm", "treatment_high_rm"]], on="case_id")
    first = e[e["created_ts"] < e["created_ts"].min() + np.timedelta64(30, "D")]
    assert not first["goal_range_learned"].any()
    assert np.allclose(first["goal_p90"], first["treatment_high_rm"])
    assert e["goal_range_learned"].mean() > 0.5


def test_no_look_ahead():
    t = tables()
    before = estimate_goal_range(t).set_index("case_id")
    cut = t["cases"]["created_ts"].quantile(0.6)
    docs = t["closing_docs"].copy()
    late = docs["doc_ts"] >= cut.to_period("M").start_time
    docs.loc[late, "amount_rm"] = docs.loc[late, "amount_rm"] * 5          # rewrite every later invoice
    after = estimate_goal_range({**t, "closing_docs": docs}).set_index("case_id")
    early = t["cases"].set_index("case_id")["created_ts"] < cut.to_period("M").start_time
    cols = ["goal_p10", "goal_p50", "goal_p90"]
    assert np.allclose(before.loc[early, cols].to_numpy(), after.loc[early, cols].to_numpy())


def test_learned_range_covers_most_honest_costs_and_flags_inflated_goals():
    t = tables()
    e = estimate_goal_range(t).merge(t["cases"], on="case_id")
    h = e[~e["label_is_fraud"] & e["goal_range_learned"]]
    inside = ((h["true_cost_rm"] >= h["goal_p10"]) & (h["true_cost_rm"] <= h["goal_p90"])).mean()
    assert 0.65 < inside < 0.92
    infl = e[e["label_fraud_type"] == "inflated_goal"]
    assert (infl["goal_rm"] > 1.5 * infl["goal_p90"]).mean() > 0.5
    assert (h["goal_rm"] > 1.5 * h["goal_p90"]).mean() < 0.02
