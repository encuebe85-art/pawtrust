"""Basic checks for the simulator: reproducible, labelled, and free of look-ahead."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from pawtrust.sim.simulate import simulate

ROOT = Path(__file__).resolve().parent.parent


def small_cfg(seed: int = 7) -> dict:
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text())
    cfg["cases"]["n_cases"] = 600
    cfg["seed"] = seed
    cfg["paths"]["adoption_csv"] = "does/not/exist.csv"   # force the stand-in so tests run anywhere
    return cfg


@pytest.fixture(scope="module")
def tables():
    return simulate(small_cfg(), ROOT)


def test_reproducible():
    a = simulate(small_cfg(11), ROOT)["cases"]
    b = simulate(small_cfg(11), ROOT)["cases"]
    pd.testing.assert_frame_equal(a, b)


def test_six_fraud_types_present(tables):
    types = set(tables["cases"]["label_fraud_type"]) - {"none"}
    assert types == {"recycled_photo", "inflated_goal", "account_change", "no_closing_docs",
                     "ngo_impersonation", "sophisticated"}


def test_impersonators_are_new_and_sophisticated_are_not(tables):
    c = tables["cases"]
    assert c.loc[c["label_fraud_type"] == "ngo_impersonation", "label_rescuer_is_new_fraud_account"].all()
    assert not c.loc[c["label_fraud_type"] == "sophisticated", "label_rescuer_is_new_fraud_account"].any()


def test_sophisticated_has_exactly_one_signal(tables):
    c = tables["cases"]
    soph = c[c["label_fraud_type"] == "sophisticated"]
    assert (soph["label_sophisticated_signal"] != "none").all()
    assert (c.loc[c["label_fraud_type"] != "sophisticated", "label_sophisticated_signal"] == "none").all()


def test_fraud_count_is_exact(tables):
    assert tables["cases"]["label_is_fraud"].sum() == round(600 * 0.06)


def test_history_has_no_look_ahead(tables):
    c = tables["cases"]
    for _, row in c.sample(100, random_state=0).iterrows():
        prior = c[(c["rescuer_id"] == row["rescuer_id"]) & (c["created_ts"] < row["created_ts"])]
        closed_before = (prior["closed_ts"] < row["created_ts"]).sum()
        assert row["rescuer_prior_closed"] == closed_before
        assert row["rescuer_prior_closed"] <= row["rescuer_prior_cases"]


def test_inflated_goals_exceed_cost(tables):
    c = tables["cases"]
    infl = c[c["label_fraud_type"] == "inflated_goal"]
    honest = c[~c["label_is_fraud"]]
    assert (infl["goal_rm"] / infl["true_cost_rm"]).min() >= 1.9
    assert (honest["goal_rm"] / honest["true_cost_rm"]).max() <= 1.2


def test_no_docs_never_close(tables):
    c = tables["cases"]
    assert not c.loc[c["label_fraud_type"] == "no_closing_docs", "closed"].any()


def test_recycled_photos_are_shared_or_external(tables):
    c = tables["cases"]
    rec = c[c["label_fraud_type"] == "recycled_photo"]
    assert set(rec["label_photo_origin"]) <= {"other_case", "external_altered"}
    own = c[c["label_photo_origin"] == "own"]
    assert own["photo_id"].is_unique


def test_bots_labelled_separately(tables):
    d = tables["donations"]
    assert d["label_is_bot"].any()
    assert (d.loc[d["label_is_bot"], "amount_rm"] <= 2).all()


def test_treatment_matches_species(tables):
    c = tables["cases"]
    assert not ((c["treatment"] == "cat_spay_neuter") & (c["species"] == "dog")).any()
    assert not ((c["treatment"] == "dog_spay_neuter") & (c["species"] == "cat")).any()


def test_cost_within_treatment_range_after_price_index(tables):
    c = tables["cases"]
    assert (c["true_cost_rm"] >= c["treatment_low_rm"] * c["clinic_price_index"] - 0.01).all()
    assert (c["true_cost_rm"] <= c["treatment_high_rm"] * c["clinic_price_index"] + 0.01).all()


def test_some_frauds_still_close(tables):
    c = tables["cases"]
    closable = c[c["label_is_fraud"] & (c["label_fraud_type"] != "no_closing_docs")]
    assert 0.15 < closable["closed"].mean() < 0.55


def test_testimony_flag_follows_real_text(tables):
    c = tables["cases"]
    assert (c["el_testimony"] == (c["testimony_text"].fillna("").str.strip().str.len() >= 30)).all()
