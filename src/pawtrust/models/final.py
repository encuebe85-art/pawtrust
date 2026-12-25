"""Final trust score: LightGBM with SHAP explanations (week 4).

Compared on the same folds against the two baselines (checklist and logistic
regression), over several simulation seeds, so the gain is not one lucky run.

Also measures the main ethical risk: how often honest rescuers are flagged,
split by new accounts (under 90 days) and established ones. A model that
catches more fraud by flagging every newcomer is not an improvement.

Explanations: SHAP gives, for each case, how much each signal pushed its score
up or down. The top reasons are turned into the plain sentences a donor or a
moderator would read.

Usage:
    python -m pawtrust.models.final --seeds 5 --out results/final
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pawtrust.features import BOOLEAN, CATEGORICAL, NUMERIC, build_features, moderator_rules
from pawtrust.models.baseline import logistic_pipeline, metrics
from pawtrust.sim.simulate import simulate

TOP_SHARE = 0.05
FEATURES = NUMERIC + BOOLEAN + CATEGORICAL
# Signals that mostly say "this account is new". Left out of the fair model so that
# honest newcomers are not ranked with fraudsters; new accounts get a verification
# step in the product instead of a lower score.
ACCOUNT_AGE = ["account_age_days", "rescuer_new_account_90d"]
# Facts about the animal (species, age, severity) have no logical link to fraud. They
# carried weight only through the simulation, and leaving them out costs nothing.
ANIMAL = ["age_months", "species", "severity"]
FAIR_NUMERIC = [c for c in NUMERIC + BOOLEAN if c not in ACCOUNT_AGE + ANIMAL]
FAIR_CATEGORICAL = [c for c in CATEGORICAL if c not in ANIMAL]
MODELS = ("checklist", "logistic", "logistic_fair", "lightgbm")
MODEL_ES = {"checklist": "Lista de verificacion", "logistic": "Regresion logistica (todas las senales)",
            "logistic_fair": "Regresion logistica sin antiguedad de cuenta ni datos del animal",
            "lightgbm": "LightGBM (todas las senales)"}

# Plain-language reasons for the moderator queue (English, as the product UI)
REASON = {
    "goal_vs_clinic_high": "goal compared with what this clinic charges for this treatment",
    "goal_vs_clinic_mid": "goal compared with this clinic's typical price",
    "log_goal_rm": "size of the goal",
    "account_age_days": "age of the rescuer's account",
    "rescuer_prior_cases": "rescuer's earlier cases",
    "rescuer_prior_closed": "earlier cases closed with full proof",
    "rescuer_prior_open": "earlier cases still open",
    "photo_seen_other_rescuer": "photo already used by another rescuer",
    "case_file_completeness": "completeness of the case file",
    "payout_changed_by_asof": "payout account changed during the campaign",
    "donations_asof": "number of donations in the first week",
    "raised_share_asof": "share of the goal raised in the first week",
    "age_months": "age of the animal",
    "name_lookalike_shelter": "name resembles an established shelter",
    "clinic_prior_closed": "clinic's earlier closed cases",
    "clinic_invoice_vs_pricelist": "what the clinic billed against its own price list",
    "clinic_invoice_equals_raised": "clinic's invoices that equal exactly what was raised",
    "clinic_rescuer_concentration": "share of the clinic's cases that come from this rescuer",
    "pair_prior_closed": "earlier closed cases of this rescuer at this clinic",
    "pair_invoice_vs_pricelist": "what this clinic billed this rescuer against its price list",
    "pair_invoice_equals_raised": "this clinic's invoices to this rescuer that equal what was raised",
    "el_severity_evidence": "imaging or vet notes support the declared treatment",
    "profile_minor_declared_severe": "animal listed with a minor injury, severe treatment declared",
    "el_photo": "photo provided",
    "el_identity_match": "animal matches the clinic's records",
    "el_testimony": "rescuer statement provided",
    "el_vet_diagnosis": "vet diagnosis provided",
    "el_treatment_quote": "treatment quote provided",
    "el_safe_destination": "donations go to the clinic or a verified account",
    "rescuer_verified": "rescuer's identity verified",
    "rescuer_new_account_90d": "account opened less than 90 days ago",
    "payout_initial": "where donations are paid",
    "rescuer_type": "individual rescuer or shelter",
    "severity": "severity of the condition",
    "species": "species",
}


def to_model_frame(f: pd.DataFrame) -> pd.DataFrame:
    x = f[FEATURES].copy()
    for c in CATEGORICAL:
        x[c] = x[c].astype("category")
    return x


def fair_logistic(seed: int) -> Pipeline:
    pre = ColumnTransformer([("num", StandardScaler(), FAIR_NUMERIC),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), FAIR_CATEGORICAL)])
    clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=seed)
    return Pipeline([("pre", pre), ("clf", clf)])


def lgbm(seed: int, pos_weight: float) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=20,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        scale_pos_weight=pos_weight, random_state=seed, verbose=-1, n_jobs=-1)


def honest_flag_rates(f: pd.DataFrame, score: np.ndarray) -> dict:
    """Share of honest rescuers' cases that land in the reviewed top 5%, by account age."""
    n_top = max(1, int(round(len(f) * TOP_SHARE)))
    flagged = np.zeros(len(f), bool)
    flagged[np.argsort(-score, kind="stable")[:n_top]] = True
    honest = ~f["label_is_fraud"].astype(bool).to_numpy()
    new = f["rescuer_new_account_90d"].astype(bool).to_numpy()
    ind = (f["rescuer_type"] == "individual").to_numpy()
    def rate(mask):
        return round(float(flagged[mask].mean()), 4) if mask.any() else None
    return {"honest_new_accounts": rate(honest & new), "honest_established": rate(honest & ~new),
            "honest_individuals": rate(honest & ind), "honest_shelters": rate(honest & ~ind),
            "n_honest_new": int((honest & new).sum())}


def compare_on_folds(f: pd.DataFrame, seed: int) -> dict:
    y = f["label_is_fraud"].astype(int).to_numpy()
    types = f["label_fraud_type"].to_numpy()
    x = to_model_frame(f)
    oof_l, oof_f, oof_g = np.zeros(len(f)), np.zeros(len(f)), np.zeros(len(f))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in cv.split(f, y, groups=f["rescuer_id"]):
        pw = (len(tr) - y[tr].sum()) / max(1, y[tr].sum())
        oof_l[te] = logistic_pipeline(seed).fit(f.iloc[tr], y[tr]).predict_proba(f.iloc[te])[:, 1]
        oof_f[te] = fair_logistic(seed).fit(f.iloc[tr], y[tr]).predict_proba(f.iloc[te])[:, 1]
        oof_g[te] = lgbm(seed, pw).fit(x.iloc[tr], y[tr]).predict_proba(x.iloc[te])[:, 1]
    rules = moderator_rules(f).to_numpy()
    out = {}
    for name, s in [("checklist", rules), ("logistic", oof_l), ("logistic_fair", oof_f), ("lightgbm", oof_g)]:
        m = metrics(y, s, types)
        m["honest_flag_rates"] = honest_flag_rates(f, s)
        out[name] = m
    return out


def reason_text(feature: str, value) -> str:
    """A sentence that states this case's own value, for the moderator."""
    v = value
    texts = {
        "goal_vs_clinic_high": lambda: f"goal is {v:.1f} times the top of this clinic's usual price",
        "goal_vs_clinic_mid": lambda: f"goal is {v:.1f} times this clinic's typical price",
        "photo_seen_other_rescuer": lambda: "photo already used by another rescuer",
        "el_safe_destination": lambda: "donations go to a personal account",
        "case_file_completeness": lambda: f"case file only {v:.0%} complete",
        "payout_changed_by_asof": lambda: "payout account changed during the campaign",
        "name_lookalike_shelter": lambda: f"name {v:.0%} similar to an established shelter",
        "clinic_invoice_vs_pricelist": lambda: f"this clinic has billed {v:.1f} times its own price list",
        "clinic_invoice_equals_raised": lambda: f"{v:.0%} of this clinic's invoices equal exactly what was raised",
        "clinic_rescuer_concentration": lambda: f"{v:.0%} of this clinic's cases come from this rescuer",
        "pair_invoice_vs_pricelist": lambda: f"this clinic has billed this rescuer {v:.1f} times its price list",
        "pair_invoice_equals_raised": lambda: f"{v:.0%} of this clinic's invoices to this rescuer equal exactly what was raised",
        "el_severity_evidence": lambda: "no imaging or vet notes for a severe treatment",
        "profile_minor_declared_severe": lambda: "listed with a minor injury, but a severe treatment is declared",
        "rescuer_prior_open": lambda: f"{int(v)} earlier cases still open",
        "rescuer_prior_closed": lambda: "no earlier case closed with full proof" if v == 0 else f"{int(v)} earlier cases closed",
        "raised_share_asof": lambda: f"{v:.0%} of the goal raised in the first week",
        "donations_asof": lambda: f"{int(v)} donations in the first week",
        "el_vet_diagnosis": lambda: "no vet diagnosis",
        "el_treatment_quote": lambda: "no treatment quote",
        "el_identity_match": lambda: "animal does not match the clinic's records",
        "el_testimony": lambda: "no rescuer statement",
        "el_photo": lambda: "no photo",
        "rescuer_verified": lambda: "rescuer's identity not verified",
        "payout_initial": lambda: f"donations paid to: {str(v).replace('_', ' ')}",
        "rescuer_type": lambda: "individual rescuer, not a shelter" if v == "individual" else "registered shelter",
    }
    return texts[feature]() if feature in texts else REASON.get(feature, feature)


def explain(f: pd.DataFrame, seed: int, k_cases: int = 3) -> dict:
    """Why the fair model ranks a case high: each signal's push (coefficient x standardised value).

    A logistic model's contributions are exact, so no approximation is needed.
    The trust score is 100 minus the case's risk percentile among all campaigns.
    """
    y = f["label_is_fraud"].astype(int).to_numpy()
    model = fair_logistic(seed).fit(f, y)
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    xt = pre.transform(f)
    xt = xt.toarray() if hasattr(xt, "toarray") else xt
    names = pre.get_feature_names_out()
    base = [n.split("__", 1)[1] for n in names]
    orig = [b if b in FAIR_NUMERIC else next(c for c in FAIR_CATEGORICAL if b.startswith(c + "_")) for b in base]
    contrib = pd.DataFrame(xt * clf.coef_[0], columns=names).T.groupby(orig, sort=False).sum().T
    risk = model.predict_proba(f)[:, 1]
    trust = (100 * (1 - pd.Series(risk).rank(pct=True))).round().astype(int)
    imp = contrib.abs().mean().sort_values(ascending=False)
    examples = []
    for i in np.argsort(-risk)[:k_cases] if k_cases else []:
        row = contrib.iloc[i].sort_values(ascending=False)
        examples.append({
            "case_id": f["case_id"].iat[i], "fraud_type": f["label_fraud_type"].iat[i],
            "trust_score_0_100": int(trust.iat[i]),
            "reasons_raising_risk": [reason_text(c, f[c].iat[i]) for c in row.index[:3] if row[c] > 0],
        })
    # One honest new rescuer: what the fair model says about them
    honest_new = np.where(~f["label_is_fraud"].astype(bool).to_numpy() & f["rescuer_new_account_90d"].astype(bool).to_numpy())[0]
    newcomer = None
    if len(honest_new):
        i = int(honest_new[np.argmax(risk[honest_new])])
        newcomer = {"case_id": f["case_id"].iat[i], "trust_score_0_100": int(trust.iat[i])}
    return {"importance": {REASON.get(k, k): round(float(v), 3) for k, v in imp.head(12).items()},
            "examples": examples, "riskiest_honest_newcomer": newcomer}


def summarise(runs: list[dict]) -> dict:
    out = {}
    for model in MODELS:
        vals = lambda key: [r[model][key] for r in runs]
        fr_new = [r[model]["honest_flag_rates"]["honest_new_accounts"] for r in runs]
        fr_old = [r[model]["honest_flag_rates"]["honest_established"] for r in runs]
        fr_ind = [r[model]["honest_flag_rates"]["honest_individuals"] for r in runs]
        fr_sh = [r[model]["honest_flag_rates"]["honest_shelters"] for r in runs]
        types = runs[0][model]["top5_recall_by_type"].keys()
        out[model] = {
            "pr_auc": [round(float(np.mean(vals("pr_auc"))), 3), min(vals("pr_auc")), max(vals("pr_auc"))],
            "top5_recall": round(float(np.mean(vals("top5_recall"))), 3),
            "top5_recall_by_type": {t: round(float(np.mean([r[model]["top5_recall_by_type"].get(t, np.nan) for r in runs])), 3) for t in types},
            "honest_new_flag_rate": round(float(np.mean(fr_new)), 4),
            "honest_established_flag_rate": round(float(np.mean(fr_old)), 4),
            "honest_individual_flag_rate": round(float(np.mean(fr_ind)), 4),
            "honest_shelter_flag_rate": round(float(np.mean(fr_sh)), 4),
        }
    out["lightgbm_beats_logistic_share"] = round(float(np.mean([r["lightgbm"]["pr_auc"] > r["logistic"]["pr_auc"] for r in runs])), 2)
    return out


def report_es(s: dict, expl: dict, n_seeds: int) -> str:
    lines = ["# PawTrust - calificacion de confianza final", "",
             f"Escenario base, 6% de fraude, {len(s['logistic']['top5_recall_by_type'])} tipos. {n_seeds} semillas; validacion cruzada agrupada por rescatista. "
             "Promedio y [minimo - maximo].", "",
             "| Modelo | PR-AUC | Fraude capturado en el 5% | Honestos marcados: nuevos / establecidos | Honestos marcados: individuales / refugios |",
             "|---|---|---|---|---|"]
    for m in MODELS:
        r = s[m]
        lines.append(f"| {MODEL_ES[m]} | {r['pr_auc'][0]:.3f} [{r['pr_auc'][1]:.3f} - {r['pr_auc'][2]:.3f}] | "
                     f"{r['top5_recall']:.0%} | {r['honest_new_flag_rate']:.1%} / {r['honest_established_flag_rate']:.1%} | "
                     f"{r['honest_individual_flag_rate']:.1%} / {r['honest_shelter_flag_rate']:.1%} |")
    lines += ["", f"LightGBM supera a la regresion logistica en el {s['lightgbm_beats_logistic_share']:.0%} de las semillas.", "",
              "Fraude capturado en el 5% revisado, por tipo:", "",
              "| Tipo | " + " | ".join(MODEL_ES[m] for m in MODELS) + " |", "|---|" + "---|" * len(MODELS)]
    for t in s["logistic"]["top5_recall_by_type"]:
        lines.append(f"| {t} | " + " | ".join(f"{s[m]['top5_recall_by_type'][t]:.0%}" for m in MODELS) + " |")
    lines += ["", "## Modelo elegido: regresion logistica sin antiguedad de cuenta ni datos del animal", "",
              "Senales con mas peso (promedio del valor absoluto de su aporte):", "", "| Senal | Peso |", "|---|---|"]
    lines += [f"| {k} | {v:.3f} |" for k, v in expl["importance"].items()]
    lines += ["", "Razones que veria el moderador en los casos de mayor riesgo:", ""]
    for e in expl["examples"]:
        lines.append(f"- Caso {e['case_id']} (calificacion {e['trust_score_0_100']}/100; tipo real: {e['fraud_type']}): "
                     + "; ".join(e["reasons_raising_risk"]))
    n = expl.get("riskiest_honest_newcomer")
    if n:
        lines.append(f"- El rescatista nuevo honesto con mayor riesgo (caso {n['case_id']}) obtiene {n['trust_score_0_100']}/100.")
    lines += ["", "Honestos marcados: porcentaje de casos legitimos que caen en el 5% revisado.",
              "Calificacion: 100 menos el percentil de riesgo del caso entre todas las campanas.",
              "Limite: los fraudes son simulados.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=20261218)
    ap.add_argument("--out", default="results/final")
    args = ap.parse_args()
    cfg_path = Path(args.config)
    base_cfg = yaml.safe_load(cfg_path.read_text())
    base_dir = cfg_path.resolve().parent.parent
    runs, first_f = [], None
    for i in range(args.seeds):
        seed = args.first_seed + i
        cfg = copy.deepcopy(base_cfg)
        cfg["seed"] = seed
        t = simulate(cfg, base_dir)
        f = build_features({k: t[k] for k in ("cases", "rescuers", "donations")})
        first_f = f if first_f is None else first_f
        r = compare_on_folds(f, seed)
        print(f"seed {seed}: checklist {r['checklist']['pr_auc']:.3f} | logistic {r['logistic']['pr_auc']:.3f} "
              f"| lightgbm {r['lightgbm']['pr_auc']:.3f}")
        runs.append(r)
    s = summarise(runs)
    expl = explain(first_f, args.first_seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"summary": s, "explanations": expl}, indent=2, default=str))
    text = report_es(s, expl, args.seeds)
    (out / "report_es.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
