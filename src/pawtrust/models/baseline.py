"""Baseline models for the case trust score: moderator checklist and logistic regression.

Both are scored at the moderator's first review (day 7 of the campaign by
default). The final LightGBM model in week 4 has to beat these numbers.

Validation:
  1. Grouped 5-fold CV by rescuer: a rescuer never appears in both train and test.
  2. Temporal holdout: train on the first 12 months, test on the last 6.

Metrics: PR-AUC (average precision), ROC-AUC, and what a moderator catches by
reviewing only the riskiest 5% of cases.

Usage:
    python -m pawtrust.models.baseline --sim data/sim --out results/baseline
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pawtrust.features import BOOLEAN, CATEGORICAL, NUMERIC, build_features, load_sim, moderator_rules

TOP_SHARE = 0.05


def logistic_pipeline(seed: int) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC + BOOLEAN),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=seed)
    return Pipeline([("pre", pre), ("clf", clf)])


def metrics(y: np.ndarray, score: np.ndarray, types: np.ndarray) -> dict:
    n_top = max(1, int(round(len(y) * TOP_SHARE)))
    top = np.argsort(-score, kind="stable")[:n_top]
    in_top = np.zeros(len(y), bool)
    in_top[top] = True
    by_type = {}
    for t in sorted(set(types[y == 1])):
        m = types == t
        by_type[t] = round(float(in_top[m].mean()), 3)
    return {
        "n_cases": int(len(y)), "n_fraud": int(y.sum()), "prevalence": round(float(y.mean()), 4),
        "pr_auc": round(float(average_precision_score(y, score)), 3),
        "roc_auc": round(float(roc_auc_score(y, score)), 3),
        "top5_cases_reviewed": n_top,
        "top5_recall": round(float(y[in_top].sum() / y.sum()), 3),
        "top5_precision": round(float(y[in_top].mean()), 3),
        "top5_recall_by_type": by_type,
    }


def grouped_cv(f: pd.DataFrame, seed: int) -> tuple[np.ndarray, list[dict]]:
    y = f["label_is_fraud"].astype(int).to_numpy()
    oof = np.zeros(len(f))
    folds = []
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(cv.split(f, y, groups=f["rescuer_id"])):
        assert not set(f["rescuer_id"].iloc[tr]) & set(f["rescuer_id"].iloc[te])
        m = logistic_pipeline(seed).fit(f.iloc[tr], y[tr])
        oof[te] = m.predict_proba(f.iloc[te])[:, 1]
        folds.append({"fold": k, "n_test": int(len(te)), "fraud_test": int(y[te].sum()),
                      "pr_auc": round(float(average_precision_score(y[te], oof[te])), 3)})
    return oof, folds


def temporal_holdout(f: pd.DataFrame, seed: int, train_months: int = 12) -> dict:
    cut = f["created_ts"].min() + pd.DateOffset(months=train_months)
    tr, te = f[f["created_ts"] < cut], f[f["created_ts"] >= cut]
    y_tr, y_te = tr["label_is_fraud"].astype(int), te["label_is_fraud"].astype(int).to_numpy()
    m = logistic_pipeline(seed).fit(tr, y_tr)
    types = te["label_fraud_type"].to_numpy()
    return {
        "cutoff": str(cut.date()), "n_train": int(len(tr)),
        "rules": metrics(y_te, moderator_rules(te).to_numpy(), types),
        "logistic": metrics(y_te, m.predict_proba(te)[:, 1], types),
    }


def top_coefficients(f: pd.DataFrame, seed: int, k: int = 12) -> list[dict]:
    m = logistic_pipeline(seed).fit(f, f["label_is_fraud"].astype(int))
    names = m.named_steps["pre"].get_feature_names_out()
    coef = m.named_steps["clf"].coef_[0]
    order = np.argsort(-np.abs(coef))[:k]
    return [{"feature": names[i].split("__", 1)[1], "coef": round(float(coef[i]), 3)} for i in order]


def report_es(res: dict) -> str:
    cv, tm = res["grouped_cv"], res["temporal_holdout"]
    def row(name, m):
        return (f"| {name} | {m['pr_auc']:.3f} | {m['roc_auc']:.3f} | "
                f"{m['top5_recall']:.0%} | {m['top5_precision']:.0%} |")
    lines = [
        "# PawTrust - modelos base (calificacion de confianza por caso)", "",
        f"Revision del moderador al dia {res['asof_days']} de la campana. "
        f"Casos: {cv['rules']['n_cases']:,}; fraudes: {cv['rules']['n_fraud']} "
        f"(prevalencia {cv['rules']['prevalence']:.1%}, que es el PR-AUC de un modelo al azar).", "",
        "## Validacion cruzada agrupada por rescatista (5 particiones)", "",
        "| Modelo | PR-AUC | ROC-AUC | Fraude capturado en el 5% revisado | Precision en ese 5% |",
        "|---|---|---|---|---|",
        row("Lista de verificacion", cv["rules"]), row("Regresion logistica", cv["logistic"]), "",
        f"Revisar el 5% equivale a {cv['rules']['top5_cases_reviewed']} de {cv['rules']['n_cases']:,} casos.", "",
        "Fraude capturado en el 5% por tipo:", "",
        "| Tipo | Lista | Logistica |", "|---|---|---|",
    ]
    for t in cv["rules"]["top5_recall_by_type"]:
        lines.append(f"| {t} | {cv['rules']['top5_recall_by_type'][t]:.0%} | {cv['logistic']['top5_recall_by_type'][t]:.0%} |")
    lines += [
        "", f"## Prueba temporal (entrena antes de {tm['cutoff']}, prueba despues)", "",
        "| Modelo | PR-AUC | ROC-AUC | Fraude capturado en el 5% revisado | Precision en ese 5% |",
        "|---|---|---|---|---|",
        row("Lista de verificacion", tm["rules"]), row("Regresion logistica", tm["logistic"]), "",
        "## Variables con mas peso en la regresion logistica", "",
        "| Variable | Coeficiente |", "|---|---|",
    ] + [f"| {c['feature']} | {c['coef']:+.3f} |" for c in res["top_coefficients"]] + [
        "", "Limite: los fraudes son simulados. Estas cifras prueban que el sistema detecta los patrones "
        "que el simulador inyecta, no su desempeno contra estafadores reales.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="data/sim")
    ap.add_argument("--out", default="results/baseline")
    ap.add_argument("--asof-days", type=int, default=7)
    ap.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args()

    f = build_features(load_sim(Path(args.sim)), args.asof_days)
    y = f["label_is_fraud"].astype(int).to_numpy()
    types = f["label_fraud_type"].to_numpy()
    oof, folds = grouped_cv(f, args.seed)
    res = {
        "asof_days": args.asof_days, "seed": args.seed,
        "grouped_cv": {"rules": metrics(y, moderator_rules(f).to_numpy(), types),
                       "logistic": metrics(y, oof, types), "logistic_folds": folds},
        "temporal_holdout": temporal_holdout(f, args.seed),
        "top_coefficients": top_coefficients(f, args.seed),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    (out / "report_es.md").write_text(report_es(res), encoding="utf-8")
    print(report_es(res))


if __name__ == "__main__":
    main()
