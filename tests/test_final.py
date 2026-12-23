"""The fair model must flag honest newcomers far less than the full model."""
from pathlib import Path

import yaml

from pawtrust.features import build_features
from pawtrust.models.final import compare_on_folds, explain
from pawtrust.sim.simulate import simulate

ROOT = Path(__file__).resolve().parent.parent


def test_fair_model_spares_honest_newcomers():
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text())
    cfg["cases"]["n_cases"] = 1500
    cfg["paths"]["adoption_csv"] = "does/not/exist.csv"
    t = simulate(cfg, ROOT)
    f = build_features({k: t[k] for k in ("cases", "rescuers", "donations")})
    r = compare_on_folds(f, seed=3)
    assert r["logistic_fair"]["honest_flag_rates"]["honest_new_accounts"] < \
        r["logistic"]["honest_flag_rates"]["honest_new_accounts"]
    assert r["logistic_fair"]["pr_auc"] > 3 * r["logistic_fair"]["prevalence"]
    e = explain(f, seed=3, k_cases=2)
    assert len(e["examples"]) == 2 and all(ex["reasons_raising_risk"] for ex in e["examples"])
