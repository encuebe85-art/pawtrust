"""Case features known at the moderator's first review.

The as-of point is `asof_days` after a campaign is created (default 7): the
moderator has the case file, the rescuer's history and the first week of
donations, but nothing from the closing (the shortest campaign lasts 14 days).

No column used here is derived from a label, from the true treatment cost, or
from anything dated after the as-of point.
"""
from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

ELEMENTS = ["el_photo", "el_identity_match", "el_testimony", "el_vet_diagnosis",
            "el_treatment_quote", "el_safe_destination"]

NUMERIC = [
    "goal_vs_clinic_high", "goal_vs_clinic_mid", "log_goal_rm",
    "account_age_days", "rescuer_prior_cases", "rescuer_prior_closed", "rescuer_prior_open",
    "photo_seen_other_rescuer", "case_file_completeness",
    "payout_changed_by_asof", "donations_asof", "raised_share_asof", "age_months",
    "name_lookalike_shelter",
]
BOOLEAN = ELEMENTS + ["rescuer_verified", "rescuer_new_account_90d"]
CATEGORICAL = ["payout_initial", "rescuer_type", "severity", "species"]


def load_sim(sim_dir: Path) -> dict[str, pd.DataFrame]:
    sim_dir = Path(sim_dir)
    cases = pd.read_csv(sim_dir / "cases.csv", parse_dates=["created_ts", "campaign_end_ts", "closed_ts"])
    rescuers = pd.read_csv(sim_dir / "rescuers.csv", parse_dates=["account_created"])
    donations = pd.read_csv(sim_dir / "donations.csv", parse_dates=["ts"])
    return {"cases": cases, "rescuers": rescuers, "donations": donations}


def build_features(tables: dict[str, pd.DataFrame], asof_days: int = 7) -> pd.DataFrame:
    c = tables["cases"].copy()

    # Goal against what this clinic usually charges for this treatment (the true cost stays hidden)
    clinic_high = c["treatment_high_rm"] * c["clinic_price_index"]
    clinic_mid = (c["treatment_low_rm"] + c["treatment_high_rm"]) / 2 * c["clinic_price_index"]
    c["goal_vs_clinic_high"] = c["goal_rm"] / clinic_high
    c["goal_vs_clinic_mid"] = c["goal_rm"] / clinic_mid
    c["log_goal_rm"] = np.log1p(c["goal_rm"])

    # Rescuer account
    r = tables["rescuers"].set_index("rescuer_id")
    c["account_age_days"] = (c["created_ts"] - c["rescuer_id"].map(r["account_created"])).dt.days.clip(lower=0)
    c["rescuer_new_account_90d"] = c["account_age_days"] < 90
    c["rescuer_prior_open"] = c["rescuer_prior_cases"] - c["rescuer_prior_closed"]

    # How closely the rescuer's name copies an established shelter's name (0 to 1)
    c["name_lookalike_shelter"] = c["rescuer_id"].map(name_lookalike(r.reset_index()))

    # Same photo already used in an earlier case by a different rescuer
    c = c.sort_values("created_ts").reset_index(drop=True)
    seen: dict[str, set] = {}
    flag = []
    for pid, rid in zip(c["photo_id"], c["rescuer_id"]):
        owners = seen.setdefault(pid, set())
        flag.append(int(len(owners - {rid}) > 0))
        owners.add(rid)
    c["photo_seen_other_rescuer"] = flag

    c["case_file_completeness"] = c[ELEMENTS].astype(float).mean(axis=1)

    # Payout change seen only if it happened before the as-of point
    c["payout_changed_by_asof"] = (c["payout_changed"] & (c["payout_change_day"].fillna(1e9) <= asof_days)).astype(int)

    # First week of genuine donations (bots are scored by a separate model)
    d = tables["donations"]
    d = d[~d["label_is_bot"]].merge(c[["case_id", "created_ts", "goal_rm"]], on="case_id")
    d = d[d["ts"] <= d["created_ts"] + pd.Timedelta(days=asof_days)]
    agg = d.groupby("case_id")["amount_rm"].agg(["size", "sum"])
    c["donations_asof"] = c["case_id"].map(agg["size"]).fillna(0)
    c["raised_share_asof"] = (c["case_id"].map(agg["sum"]).fillna(0) / c["goal_rm"]).clip(upper=3)

    c["asof_ts"] = c["created_ts"] + pd.Timedelta(days=asof_days)
    for col in BOOLEAN:
        c[col] = c[col].astype(int)
    keep = ["case_id", "rescuer_id", "created_ts", "asof_ts"] + NUMERIC + BOOLEAN + CATEGORICAL + \
           ["label_is_fraud", "label_fraud_type"]
    return c[keep]


def name_lookalike(rescuers: pd.DataFrame) -> pd.Series:
    """Highest name similarity to an established shelter other than the rescuer itself.

    Established = a shelter account that existed before the period, the kind impersonators copy.
    """
    shelters = rescuers[(rescuers["rescuer_type"] == "shelter") & ~rescuers.get("is_new_fraud_account", False)]
    pool = list(zip(shelters["rescuer_id"], shelters["display_name"].str.lower()))
    out = {}
    for rid, name in zip(rescuers["rescuer_id"], rescuers["display_name"].fillna("").str.lower()):
        if name.startswith("rescuer_"):
            out[rid] = 0.0                      # personal handles do not imitate shelters
            continue
        best = 0.0
        for sid, sname in pool:
            if sid != rid:
                best = max(best, SequenceMatcher(None, name, sname).ratio())
        out[rid] = round(best, 3)
    return pd.Series(out)


def moderator_rules(f: pd.DataFrame) -> pd.Series:
    """Checklist a careful human moderator would apply. One point per red flag."""
    flags = pd.DataFrame({
        "goal_above_clinic_range": f["goal_vs_clinic_high"] > 1.25,
        "photo_reused": f["photo_seen_other_rescuer"] == 1,
        "pays_to_personal_account": f["payout_initial"] == "personal_account",
        "payout_changed": f["payout_changed_by_asof"] == 1,
        "new_unverified_account": (f["rescuer_new_account_90d"] == 1) & (f["rescuer_verified"] == 0),
        "no_vet_diagnosis": f["el_vet_diagnosis"] == 0,
        "no_treatment_quote": f["el_treatment_quote"] == 0,
        "identity_mismatch": f["el_identity_match"] == 0,
        "open_past_cases": f["rescuer_prior_open"] >= 2,
        "name_copies_a_shelter": (f["name_lookalike_shelter"] >= 0.85) & (f["rescuer_new_account_90d"] == 1),
    })
    # Small tie-breaker so equal scores rank by goal excess
    return flags.sum(axis=1) + 0.01 * f["goal_vs_clinic_high"].clip(upper=5)
