"""Week 5 signals: clinic history without look-ahead, and the three-scenario comparison."""
from pathlib import Path

import numpy as np
import yaml

from pawtrust.features import build_features, clinic_signals
from pawtrust.models.week5 import SCENARIOS, run_one, scenario_cfg
from pawtrust.models.final import FAIR_NUMERIC
from pawtrust.sim.simulate import simulate

ROOT = Path(__file__).resolve().parent.parent


def cfg(n=1500, seed=9):
    c = yaml.safe_load((ROOT / "config" / "config.yaml").read_text())
    c["cases"]["n_cases"] = n
    c["seed"] = seed
    c["paths"]["adoption_csv"] = "does/not/exist.csv"
    return c


def test_clinic_signals_ignore_the_future():
    cases = simulate(cfg(), ROOT)["cases"].sort_values("created_ts").reset_index(drop=True)
    before = clinic_signals(cases)
    # Rewrite every invoice of the last third of the period: earlier cases must not change
    cut = cases["created_ts"].quantile(0.66)
    changed = cases.copy()
    late = changed["created_ts"] > cut
    changed.loc[late, "invoice_rm"] = changed.loc[late, "raised_rm"] * 3
    after = clinic_signals(changed)
    early = cases["created_ts"] + np.timedelta64(7, "D") <= cut
    assert np.allclose(before[early].to_numpy(dtype=float), after[early].to_numpy(dtype=float))


def test_new_signals_help_on_eight_types():
    base = cfg(2000, 4)
    t = simulate(scenario_cfg(base, 4, True), ROOT)
    f = build_features({k: t[k] for k in ("cases", "rescuers", "donations")})
    from pawtrust.models.week5 import OLD_NUMERIC
    old, new = run_one(f, 4, OLD_NUMERIC), run_one(f, 4, FAIR_NUMERIC)
    assert new["pr_auc"] > 3 * new["prevalence"]
    assert new["controls"]["imaging_hold"]["target_caught"] > 0.5
    assert new["controls"]["imaging_hold"]["honest_hit"] < 0.1 * new["controls"]["imaging_hold"]["honest_n"]
    assert set(SCENARIOS) == {"A0", "A", "B", "C"}
