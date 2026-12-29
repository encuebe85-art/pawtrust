"""The fair LightGBM comparison runs on the same signals as the chosen model."""
from pathlib import Path

import yaml

from pawtrust.features import build_features
from pawtrust.models.final import FAIR_NUMERIC
from pawtrust.models.lgbm_fair import MODELS, evaluate
from pawtrust.sim.simulate import simulate

ROOT = Path(__file__).resolve().parent.parent


def test_comparison_runs_and_every_model_beats_chance():
    c = yaml.safe_load((ROOT / "config" / "config.yaml").read_text())
    c["cases"]["n_cases"] = 1500
    c["seed"] = 51
    c["paths"]["adoption_csv"] = "does/not/exist.csv"
    f = build_features(simulate(c, ROOT))
    r = evaluate(f, 51, FAIR_NUMERIC)
    assert set(r) == set(MODELS)
    prevalence = f["label_is_fraud"].mean()
    assert all(r[k]["pr_auc"] > 3 * prevalence for k in MODELS)
