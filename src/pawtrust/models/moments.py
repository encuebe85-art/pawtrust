"""Week 5: three review moments and the frozen payout account.

Review moments. A case is scored three times, each time with only what is known then:

  day 0    at creation: the case file, the rescuer's history, the clinic's history. No donations.
  day 7    the moderator's first review (the week-4 model).
  closing  the rescuer's commitment date after the campaign ends: closing proofs, the final
           invoice against the goal and against what was raised, the surplus, follow-ups.

Each moment has its own fair logistic model (no account age, no animal facts) and reviews
its own top 5%. What matters is not only whether a fraud is caught but WHEN: a campaign
paused at day 0 loses nothing; one caught at closing has already been paid out. So the
report adds the share of fraud money that would still arrive after the first detection.

Frozen payout. While a campaign is live its payout account cannot change; a change request
pauses donations until a moderator verifies the new account. Measured as a counterfactual
on the same simulated donations: money that reached a fraudster's new account without the
control, money that would still reach it with the control, and the cost for honest
campaigns that change account for good reasons (donations paused during verification).

Usage:
    python -m pawtrust.models.moments --seeds 5 --out results/moments
"""
from __future__ import annotations

import argparse
import copy
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pawtrust.features import build_features
from pawtrust.models.baseline import TOP_SHARE, metrics
from pawtrust.models.final import FAIR_CATEGORICAL, FAIR_NUMERIC
from pawtrust.sim.simulate import simulate

AT_DAY0 = [c for c in FAIR_NUMERIC if c not in ("donations_asof", "raised_share_asof", "payout_changed_by_asof")]
CLOSING = ["closed_on_time", "proofs_present", "invoice_vs_goal", "case_invoice_equals_raised",
           "surplus_undeclared", "invoice_name_mismatch", "n_followups", "payout_changed_any", "raised_share_final"]
MOMENTS = {"day0": ("Dia 0 (al crear la campana)", AT_DAY0),
           "day7": ("Dia 7 (primera revision)", FAIR_NUMERIC),
           "closing": ("Cierre (fecha comprometida)", FAIR_NUMERIC + CLOSING)}


def closing_features(tables: dict[str, pd.DataFrame], f7: pd.DataFrame) -> pd.DataFrame:
    """Day-7 features plus what is known at the rescuer's committed closing date."""
    c = tables["cases"].set_index("case_id")
    f = f7.copy()
    cid = f["case_id"]
    review = c["campaign_end_ts"] + pd.to_timedelta(c["commitment_days"], unit="D")
    docs = tables["closing_docs"].merge(review.rename("review_ts"), left_on="case_id", right_index=True)
    docs = docs[docs["doc_ts"] <= docs["review_ts"]]
    n_docs = docs.groupby("case_id").size()
    inv = docs[docs["doc_type"] == "clinic_invoice"].set_index("case_id")
    invoice = inv["amount_rm"].astype(float).reindex(c.index)
    names_ok = inv["patient_name_matches"].reindex(c.index)
    goal, raised = c["goal_rm"], c["raised_rm"]
    f["proofs_present"] = cid.map(n_docs).fillna(0).to_numpy()
    f["closed_on_time"] = cid.map(c["closed"] & (c["closed_ts"] <= review)).fillna(False).astype(int).to_numpy()
    f["invoice_vs_goal"] = cid.map(invoice / goal).fillna(0).to_numpy()
    f["case_invoice_equals_raised"] = cid.map(((raised - invoice).abs() <= 0.005 * invoice)).fillna(False).astype(int).to_numpy()
    surplus = raised - invoice
    undeclared = (surplus > 0.05 * goal) & ~c["surplus_to_general_fund"].reindex(surplus.index).fillna(False).astype(bool)
    f["surplus_undeclared"] = cid.map(undeclared).fillna(False).astype(int).to_numpy()
    f["invoice_name_mismatch"] = cid.map(names_ok == False).fillna(False).astype(int).to_numpy()  # noqa: E712
    f["n_followups"] = cid.map(c["n_followups"]).to_numpy()
    f["payout_changed_any"] = cid.map(c["payout_changed"]).astype(int).to_numpy()
    f["raised_share_final"] = cid.map((raised / goal).clip(upper=3)).to_numpy()
    f["review_ts"] = cid.map(review).to_numpy()
    return f


def fair_model(seed: int, numeric: list[str]) -> Pipeline:
    pre = ColumnTransformer([("num", StandardScaler(), numeric),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), FAIR_CATEGORICAL)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000,
                                                              random_state=seed))])


def oof_scores(f: pd.DataFrame, seed: int, numeric: list[str]) -> np.ndarray:
    y = f["label_is_fraud"].astype(int).to_numpy()
    out = np.zeros(len(f))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in cv.split(f, y, groups=f["rescuer_id"]):
        out[te] = fair_model(seed, numeric).fit(f.iloc[tr], y[tr]).predict_proba(f.iloc[te])[:, 1]
    return out


def top_mask(score: np.ndarray) -> np.ndarray:
    n_top = max(1, int(round(len(score) * TOP_SHARE)))
    m = np.zeros(len(score), bool)
    m[np.argsort(-score, kind="stable")[:n_top]] = True
    return m


def evaluate_moments(t: dict, seed: int) -> dict:
    f7 = build_features(t, asof_days=7)
    f0 = build_features(t, asof_days=0).set_index("case_id").loc[f7["case_id"]].reset_index()
    fc = closing_features(t, f7)
    frames = {"day0": f0, "day7": f7, "closing": fc}
    y = f7["label_is_fraud"].astype(int).to_numpy()
    types = f7["label_fraud_type"].to_numpy()
    res, flagged = {}, {}
    for k, (_, cols) in MOMENTS.items():
        s = oof_scores(frames[k], seed, cols)
        res[k] = metrics(y, s, types)
        flagged[k] = top_mask(s)
    any_flag = flagged["day0"] | flagged["day7"] | flagged["closing"]
    honest = y == 0
    by_type_any = {tt: float(any_flag[types == tt].mean()) for tt in sorted(set(types[y == 1]))}

    # Money: genuine donations to fraud cases, and the share still to come at first detection
    d = t["donations"]
    d = d[~d["label_is_bot"] & (d["status"] == "approved")]
    created = f7.set_index("case_id")["created_ts"]
    d = d.merge(created.rename("created_ts"), left_on="case_id", right_index=True)
    first = pd.Series(pd.NaT, index=f7["case_id"], dtype="datetime64[ns]")
    for k, days in (("closing", None), ("day7", 7), ("day0", 0)):   # earliest wins: assign latest first
        when = fc["review_ts"] if days is None else f7["created_ts"] + pd.Timedelta(days=days)
        first[flagged[k]] = pd.to_datetime(when[flagged[k]]).to_numpy()
    fraud_ids = set(f7.loc[y == 1, "case_id"])
    fd = d[d["case_id"].isin(fraud_ids)]
    det = fd["case_id"].map(first)
    total = float(fd["amount_rm"].sum())
    protected = float(fd.loc[det.notna() & (fd["ts"] > det), "amount_rm"].sum())
    first_moment = {}
    for k in ("day0", "day7", "closing"):
        earlier = [m for m in ("day0", "day7", "closing")][: ["day0", "day7", "closing"].index(k)]
        mask = flagged[k] & (y == 1)
        for e in earlier:
            mask &= ~flagged[e]
        first_moment[k] = int(mask.sum())
    return {"moments": res, "any_recall": float(any_flag[y == 1].mean()), "any_by_type": by_type_any,
            "honest_any": float(any_flag[honest].mean()), "money_total": total, "money_protected": protected,
            "first_moment": first_moment, "n_fraud": int(y.sum())}


def freeze_counterfactual(t: dict, cfg: dict, seed: int) -> dict:
    """Money that reaches a changed account, with and without the frozen-payout control."""
    fz = cfg["payment"].get("freeze", {"verification_days": 2, "fraud_passes_verification": 0.10})
    rng = np.random.default_rng(seed + 991)
    c = t["cases"].set_index("case_id")
    d = t["donations"]
    d = d[~d["label_is_bot"] & (d["status"] == "approved")].merge(
        c[["created_ts", "payout_changed", "payout_change_day", "label_is_fraud", "label_fraud_type"]],
        left_on="case_id", right_index=True)
    honest_total = float(d.loc[~d["label_is_fraud"].astype(bool), "amount_rm"].sum())
    acct_total = float(d.loc[d["label_fraud_type"] == "account_change", "amount_rm"].sum())
    d = d[d["payout_changed"]]
    day = (d["ts"] - d["created_ts"]).dt.total_seconds() / 86400
    after = day >= d["payout_change_day"]
    fraud = d["label_fraud_type"] == "account_change"
    diverted = float(d.loc[fraud & after, "amount_rm"].sum())
    passes = {cid: rng.random() < fz["fraud_passes_verification"] for cid in d.loc[fraud, "case_id"].unique()}
    still = float(d.loc[fraud & after & d["case_id"].map(passes).fillna(False).astype(bool), "amount_rm"].sum())
    honest = ~d["label_is_fraud"].astype(bool)
    paused = after & (day < d["payout_change_day"] + fz["verification_days"])
    return {"fraud_cases": int(c["label_fraud_type"].eq("account_change").sum()),
            "diverted_without": diverted, "diverted_with": still,
            "honest_changes": int((c["payout_changed"] & ~c["label_is_fraud"].astype(bool)).sum()),
            "honest_paused_rm": float(d.loc[honest & paused, "amount_rm"].sum()),
            "honest_total_rm": honest_total, "account_change_total_rm": acct_total}


def summarise(runs: list[dict], freezes: list[dict]) -> dict:
    warnings.filterwarnings("ignore", "Mean of empty slice")
    mean = lambda xs: float(np.nanmean(xs))
    out = {"moments": {}}
    for k in MOMENTS:
        pr = [r["moments"][k]["pr_auc"] for r in runs]
        types = sorted({tt for r in runs for tt in r["moments"][k]["top5_recall_by_type"]})
        out["moments"][k] = {
            "pr_auc": [round(mean(pr), 3), round(min(pr), 3), round(max(pr), 3)],
            "top5_recall": round(mean([r["moments"][k]["top5_recall"] for r in runs]), 3),
            "by_type": {tt: round(mean([r["moments"][k]["top5_recall_by_type"].get(tt, np.nan) for r in runs]), 3)
                        for tt in types}}
    types = sorted({tt for r in runs for tt in r["any_by_type"]})
    out["any"] = {"recall": round(mean([r["any_recall"] for r in runs]), 3),
                  "by_type": {tt: round(mean([r["any_by_type"].get(tt, np.nan) for r in runs]), 3) for tt in types},
                  "honest": round(mean([r["honest_any"] for r in runs]), 4)}
    out["money"] = {"protected_share": round(sum(r["money_protected"] for r in runs) / sum(r["money_total"] for r in runs), 3),
                    "fraud_money_per_run": round(mean([r["money_total"] for r in runs]), 0)}
    out["first_moment"] = {k: round(mean([r["first_moment"][k] for r in runs]), 1) for k in MOMENTS}
    out["n_fraud"] = round(mean([r["n_fraud"] for r in runs]), 1)
    out["freeze"] = {k: round(mean([f[k] for f in freezes]), 1) for k in freezes[0]}
    return out


def report_es(s: dict, n_seeds: int, real: bool) -> str:
    fmt = lambda v: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.0%}"
    L = ["# PawTrust - semana 5: tres momentos de revision y cuenta de cobro congelada", "",
         f"{n_seeds} semillas, 6% de fraude, ocho tipos, regresion logistica justa en cada momento, validacion "
         "agrupada por rescatista. Cada momento revisa su propio 5%. Datos de Adoption: "
         + ("reales." if real else "SUSTITUTO SINTETICO."), "",
         "| Momento | PR-AUC | Fraude capturado en su 5% | Fraudes detectados por primera vez aqui |", "|---|---|---|---|"]
    for k, (name, _) in MOMENTS.items():
        m = s["moments"][k]
        L.append(f"| {name} | {m['pr_auc'][0]:.3f} [{m['pr_auc'][1]:.3f} - {m['pr_auc'][2]:.3f}] | "
                 f"{m['top5_recall']:.0%} | {s['first_moment'][k]:.0f} de {s['n_fraud']:.0f} |")
    L += [f"| En cualquiera de los tres | - | {s['any']['recall']:.0%} | - |", "",
          f"Honestos marcados en al menos un momento: {s['any']['honest']:.1%}.", "",
          f"**Dinero protegido:** si la campana se pausa al detectarla, deja de llegar el {s['money']['protected_share']:.0%} "
          f"del dinero donado a campanas fraudulentas (promedio por corrida: RM {s['money']['fraud_money_per_run']:,.0f}). "
          "Lo que se detecta al cierre ya se pago: sirve para recuperar, bloquear al rescatista y avisar a los donantes.", "",
          "Fraude capturado por tipo:", "", "| Tipo | Dia 0 | Dia 7 | Cierre | Cualquiera |", "|---|---|---|---|---|"]
    for tt in s["any"]["by_type"]:
        L.append(f"| {tt} | " + " | ".join(fmt(s["moments"][k]["by_type"].get(tt)) for k in MOMENTS)
                 + f" | {fmt(s['any']['by_type'][tt])} |")
    fz = s["freeze"]
    blocked = 1 - fz["diverted_with"] / fz["diverted_without"] if fz["diverted_without"] else float("nan")
    L += ["", "## Cuenta de cobro congelada", "",
          "| Medida | Sin el control | Con el control |", "|---|---|---|",
          f"| Dinero que llega a la cuenta nueva del defraudador (RM, promedio por corrida) | {fz['diverted_without']:,.0f} | {fz['diverted_with']:,.0f} |",
          "", f"El control bloquea el {fmt(blocked)} del dinero desviado en los {fz['fraud_cases']:.0f} casos de cambio de cuenta. "
          f"Sin el control se desvia el {fz['diverted_without'] / fz['account_change_total_rm']:.0%} de lo que recaudan esos casos; "
          "el resto llego antes del cambio a un destino seguro.",
          f"Costo para los honestos: {fz['honest_changes']:.0f} campanas cambian de cuenta por buenas razones; durante la "
          f"verificacion se pausan RM {fz['honest_paused_rm']:,.0f} en donativos "
          f"({fz['honest_paused_rm'] / fz['honest_total_rm']:.2%} de todo lo donado a campanas honestas). Se retrasan, no se pierden.",
          "", "Limite: los fraudes son simulados; el cierre usa la fecha que el propio rescatista comprometio.", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=20261218)
    ap.add_argument("--out", default="results/moments")
    args = ap.parse_args()
    cfg_path = Path(args.config)
    base = yaml.safe_load(cfg_path.read_text())
    base_dir = cfg_path.resolve().parent.parent
    runs, freezes, real = [], [], False
    for i in range(args.seeds):
        seed = args.first_seed + i
        cfg = copy.deepcopy(base)
        cfg["seed"] = seed
        t = simulate(cfg, base_dir)
        real = bool(t["_meta"]["used_real_adoption_data"].iat[0])
        r = evaluate_moments(t, seed)
        runs.append(r)
        freezes.append(freeze_counterfactual(t, cfg, seed))
        print(f"seed {seed}: " + " | ".join(f"{k} {r['moments'][k]['pr_auc']:.3f}" for k in MOMENTS)
              + f" | protegido {r['money_protected'] / r['money_total']:.0%}")
    s = summarise(runs, freezes)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(s, indent=2))
    text = report_es(s, args.seeds, real)
    (out / "report_es.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
