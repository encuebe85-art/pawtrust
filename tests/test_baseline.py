"""The baseline must beat chance, and its features must not leak the label."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from pawtrust.features import BOOLEAN, CATEGORICAL, NUMERIC, build_features
from pawtrust.models.baseline import grouped_cv, metrics
from pawtrust.sim.simulate import simulate

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def feats():
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text())
    cfg["cases"]["n_cases"] = 1500
    cfg["paths"]["adoption_csv"] = "does/not/exist.csv"
    t = simulate(cfg, ROOT)
    tables = {"cases": t["cases"], "rescuers": t["rescuers"], "donations": t["donations"]}
    return build_features(tables)


def test_no_forbidden_columns_in_features():
    used = set(NUMERIC + BOOLEAN + CATEGORICAL)
    forbidden = {"true_cost_rm", "closed", "closed_ts", "n_followups", "surplus_rm",
                 "surplus_to_general_fund", "raised_rm"}
    assert not used & forbidden
    assert not any(c.startswith("label_") for c in used)


def test_no_category_belongs_to_one_class_only(feats):
    for col in CATEGORICAL:
        tab = pd.crosstab(feats[col], feats["label_is_fraud"])
        if True in tab.columns:
            assert (tab.get(False, 0) > 0).all(), f"{col} has a value seen only in fraud"


def test_logistic_beats_chance(feats):
    oof, _ = grouped_cv(feats, seed=1)
    y = feats["label_is_fraud"].astype(int).to_numpy()
    m = metrics(y, oof, feats["label_fraud_type"].to_numpy())
    assert m["pr_auc"] > 2 * m["prevalence"]
