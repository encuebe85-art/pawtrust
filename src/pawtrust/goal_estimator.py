"""Goal estimator: a reasonable cost range for each campaign, learned from past invoices.

The question a moderator asks of every goal: is this a fair price for this treatment at
this clinic? PetFinder.my has no clinic price lists, and Malaysia has no vet fee control
(the Department of Veterinary Services was only considering a fee benchmark in July 2026).
So the estimator starts from published price ranges and then learns from the invoices of
campaigns that already closed:

  log(cost) ~ treatment + species + clinic level, at the 10th, 50th and 90th percentile
  (linear quantile regression, refitted at the start of every month on the invoices
  received before that date; no look-ahead).

The clinic level is how much a clinic's earlier invoices sat above or below the usual
price of each treatment, shrunk towards zero while the clinic has few invoices.

Until enough invoices exist (cold start), the range is the published one: P10 = low end,
P50 = middle, P90 = high end. Invoices from fraudulent cases are in the training data, as
they would be in real life: nobody knows yet which ones they are. Quantiles are robust
enough that a few inflated invoices barely move them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

QUANTILES = (0.10, 0.50, 0.90)
MIN_TRAIN = 60          # invoices needed before the learned range replaces the published one
MIN_PER_TREATMENT = 5   # below this, a treatment's usual price comes from the published range
CLINIC_SHRINK = 5       # pseudo-invoices that pull a new clinic's level towards zero


def invoices(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per clinic invoice with the time it was received."""
    docs = tables["closing_docs"]
    inv = docs[(docs["doc_type"] == "clinic_invoice") & (docs["amount_rm"] > 0)][["case_id", "doc_ts", "amount_rm"]]
    c = tables["cases"][["case_id", "treatment", "species", "clinic_id", "treatment_low_rm", "treatment_high_rm"]]
    return inv.merge(c, on="case_id")


def _design(df: pd.DataFrame, treatments: list[str], offset: pd.Series) -> np.ndarray:
    X = np.column_stack([(df["treatment"] == t).to_numpy(float) for t in treatments]
                        + [(df["species"] == "dog").to_numpy(float), offset.to_numpy(float)])
    return X


def estimate_goal_range(tables: dict[str, pd.DataFrame], asof_days: int = 0,
                        case_ids: list[str] | None = None) -> pd.DataFrame:
    """P10, P50 and P90 of the expected cost of each case, using invoices before its as-of month.

    case_ids limits the work to the months those cases need (the others keep the published range).
    """
    c = tables["cases"].copy()
    inv = invoices(tables)
    asof = c["created_ts"] + pd.Timedelta(days=asof_days)
    c["cutoff"] = asof.dt.to_period("M").dt.start_time
    pub_low, pub_high = c["treatment_low_rm"], c["treatment_high_rm"]
    out = pd.DataFrame({"case_id": c["case_id"], "goal_p10": pub_low.astype(float), "goal_p50": (pub_low + pub_high) / 2,
                        "goal_p90": pub_high.astype(float), "goal_range_learned": False})
    treatments = sorted(c["treatment"].unique())
    wanted = None if case_ids is None else set(case_ids)
    for cutoff, idx in c.groupby("cutoff").groups.items():
        if wanted is not None and not wanted & set(c.loc[idx, "case_id"]):
            continue
        train = inv[inv["doc_ts"] < cutoff]
        if len(train) < MIN_TRAIN:
            continue
        # Usual price of each treatment (median invoice), or the published middle when too few
        pub_mid = np.log((train["treatment_low_rm"] + train["treatment_high_rm"]) / 2)
        counts = train["treatment"].value_counts()
        med = np.log(train["amount_rm"]).groupby(train["treatment"]).median()
        usual = {t: (med[t] if counts.get(t, 0) >= MIN_PER_TREATMENT else None) for t in treatments}
        base = train["treatment"].map(lambda t: usual[t]).astype(float).fillna(pub_mid)
        resid = np.log(train["amount_rm"]) - base
        g = resid.groupby(train["clinic_id"])
        level = g.sum() / (g.size() + CLINIC_SHRINK)
        y = np.log(train["amount_rm"].to_numpy())
        Xtr = _design(train, treatments, train["clinic_id"].map(level).fillna(0.0))
        rows = c.loc[idx]
        Xte = _design(rows, treatments, rows["clinic_id"].map(level).fillna(0.0))
        preds = {}
        for q in QUANTILES:
            m = QuantileRegressor(quantile=q, alpha=0.0, solver="highs", fit_intercept=False).fit(Xtr, y)
            preds[q] = np.exp(m.predict(Xte))
        # Treatments the clinic network has not billed enough of yet keep the published range
        known = rows["treatment"].map(lambda t: usual[t] is not None).to_numpy()
        lo, mid, hi = np.minimum(preds[0.1], preds[0.5]), preds[0.5], np.maximum(preds[0.9], preds[0.5])
        sel = np.asarray(idx)[known]
        out.loc[sel, "goal_p10"] = lo[known]
        out.loc[sel, "goal_p50"] = mid[known]
        out.loc[sel, "goal_p90"] = hi[known]
        out.loc[sel, "goal_range_learned"] = True
    return out


def add_goal_features(f: pd.DataFrame, tables: dict[str, pd.DataFrame], asof_days: int = 0,
                      case_ids: list[str] | None = None) -> pd.DataFrame:
    """Goal against the learned range, for the scoring model."""
    est = estimate_goal_range(tables, asof_days, case_ids).set_index("case_id")
    f = f.copy()
    goal = f["case_id"].map(tables["cases"].set_index("case_id")["goal_rm"])
    f["goal_vs_est_p90"] = (goal / f["case_id"].map(est["goal_p90"])).to_numpy()
    f["goal_vs_est_p50"] = (goal / f["case_id"].map(est["goal_p50"])).to_numpy()
    f["goal_range_learned"] = f["case_id"].map(est["goal_range_learned"]).astype(int).to_numpy()
    return f
