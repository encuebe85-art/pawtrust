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


def test_eight_fraud_types_present():
    cfg = small_cfg()
    cfg["cases"]["n_cases"] = 1500
    types = set(simulate(cfg, ROOT)["cases"]["label_fraud_type"]) - {"none"}
    assert types == {"recycled_photo", "inflated_goal", "account_change", "no_closing_docs",
                     "ngo_impersonation", "sophisticated", "clinic_collusion", "overdiagnosis"}


def test_week5_types_can_be_switched_off():
    cfg = small_cfg()
    for t in ("clinic_collusion", "overdiagnosis"):
        cfg["fraud"]["types"][t]["enabled"] = False
    types = set(simulate(cfg, ROOT)["cases"]["label_fraud_type"]) - {"none"}
    assert not types & {"clinic_collusion", "overdiagnosis"}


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
    assert (d.loc[d["label_is_bot"], "amount_rm"] <= 10).all()
    # Nothing in the ids gives a tester away: bots and donors share the same id formats
    assert d["device_id"].str.match(r"^DV\d{6}$").all() and d["network_id"].str.match(r"^N\d{5}$").all()
    # Honest donors also get declined and also give small amounts, so neither is a giveaway
    honest = d[~d["label_is_bot"]]
    assert 0.01 < (honest["status"] == "declined").mean() < 0.06
    assert (honest["amount_rm"] <= 5).mean() > 0.02


def test_treatment_matches_species(tables):
    c = tables["cases"]
    assert not ((c["treatment"] == "cat_spay_neuter") & (c["species"] == "dog")).any()
    assert not ((c["treatment"] == "dog_spay_neuter") & (c["species"] == "cat")).any()


def test_cost_within_treatment_range_after_price_index(tables):
    c = tables["cases"]
    # Upcoding and phantom treatments cost less than the declared treatment, by design
    c = c[(c["label_fraud_type"] != "overdiagnosis") & (c["label_collusion_scheme"] != "phantom_treatment")]
    assert (c["true_cost_rm"] >= c["treatment_low_rm"] * c["clinic_price_index"] - 0.01).all()
    assert (c["true_cost_rm"] <= c["treatment_high_rm"] * c["clinic_price_index"] + 0.01).all()


def test_some_frauds_still_close(tables):
    c = tables["cases"]
    closable = c[c["label_is_fraud"] & ~c["label_fraud_type"].isin(
        ["no_closing_docs", "clinic_collusion", "overdiagnosis", "sophisticated"])]
    assert 0.15 < closable["closed"].mean() < 0.55


def test_testimony_flag_follows_real_text(tables):
    c = tables["cases"]
    assert (c["el_testimony"] == (c["testimony_text"].fillna("").str.strip().str.len() >= 30)).all()


@pytest.fixture(scope="module")
def big():
    cfg = small_cfg(5)
    cfg["cases"]["n_cases"] = 2000
    return simulate(cfg, ROOT)


def test_collusion_repeats_in_pairs(big):
    c = big["cases"]
    k = c[c["label_fraud_type"] == "clinic_collusion"]
    pairs = k.groupby(["rescuer_id", "clinic_id"]).size()
    assert pairs.max() >= 3                                  # a scheme repeats over several cases
    assert big["clinics"]["label_is_colluding"].sum() == k["clinic_id"].nunique()


def test_collusion_invoice_equals_raised(big):
    c = big["cases"]
    k = c[(c["label_fraud_type"] == "clinic_collusion") & c["invoice_rm"].notna()]
    assert ((k["invoice_rm"] - k["raised_rm"]).abs() < 0.01).all()
    assert k["closed"].mean() > 0.8                          # the clinic supplies every proof


def test_overdiagnosis_declares_severe_for_minor(big):
    c = big["cases"]
    o = c[c["label_fraud_type"] == "overdiagnosis"]
    assert (o["treatment_severity"] == "severe").all() and (o["label_true_severity"] == "minor").all()
    assert (o["goal_rm"] > o["true_cost_rm"]).all()
    assert (o["payout_initial"] != "clinic").all()          # the money has to reach the rescuer
    # The goal stays inside the declared treatment's range, so the goal check cannot see it
    assert (o["goal_rm"] <= o["treatment_high_rm"] * o["clinic_price_index"] * 1.2).all()
