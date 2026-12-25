"""Review moments use only what is known at each moment; the frozen payout blocks diverted money."""
from pathlib import Path

import numpy as np
import yaml

from pawtrust.features import build_features
from pawtrust.models.moments import AT_DAY0, CLOSING, closing_features, evaluate_moments, freeze_counterfactual
from pawtrust.sim.simulate import simulate

ROOT = Path(__file__).resolve().parent.parent


def small(n=1500, seed=21):
    c = yaml.safe_load((ROOT / "config" / "config.yaml").read_text())
    c["cases"]["n_cases"] = n
    c["seed"] = seed
    c["paths"]["adoption_csv"] = "does/not/exist.csv"
    return c


def test_day0_has_no_donation_signals():
    assert not {"donations_asof", "raised_share_asof", "payout_changed_by_asof"} & set(AT_DAY0)
    t = simulate(small(600), ROOT)
    f0 = build_features(t, asof_days=0)
    assert (f0["donations_asof"] == 0).all() and (f0["payout_changed_by_asof"] == 0).all()


def test_closing_uses_only_proofs_before_the_committed_date():
    t = simulate(small(600), ROOT)
    f7 = build_features(t)
    fc = closing_features(t, f7)
    c = t["cases"].set_index("case_id")
    late = c[c["closed"] & (c["closed_ts"] > c["campaign_end_ts"] + np.timedelta64(1, "D") * c["commitment_days"])]
    assert len(late) > 0
    assert (fc.set_index("case_id").loc[late.index, "closed_on_time"] == 0).all()
    assert set(CLOSING) <= set(fc.columns)


def test_honest_changes_move_to_safe_destinations():
    c = simulate(small(), ROOT)["cases"]
    h = c[c["payout_changed"] & ~c["label_is_fraud"]]
    assert len(h) > 0
    assert set(h["payout_new_dest"]) <= {"clinic", "rescuer_verified_account", "personal_account"}
    fr = c[c["label_fraud_type"] == "account_change"]
    assert (fr["payout_new_dest"] == "personal_account").all()


def test_moments_and_freeze():
    cfg = small()
    t = simulate(cfg, ROOT)
    r = evaluate_moments(t, seed=21)
    assert r["any_recall"] >= max(m["top5_recall"] for m in r["moments"].values())
    assert 0 < r["money_protected"] < r["money_total"]
    fz = freeze_counterfactual(t, cfg, seed=21)
    assert fz["diverted_with"] <= 0.5 * fz["diverted_without"]
    assert fz["honest_paused_rm"] < 0.02 * fz["honest_total_rm"]
