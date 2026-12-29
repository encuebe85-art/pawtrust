"""Is a fair LightGBM better than the fair logistic regression, now that there are eight fraud types?

Same seeds, same grouped folds (no rescuer in both training and test), same fair signals
(no account age, no facts about the animal). Compared at day 0 and day 7:

  logistic_fair        the chosen model so far
  lgbm_fair            LightGBM on the fair signals
  lgbm_fair_small      LightGBM with smaller, more regularised trees (only ~180 frauds per run)
  blend                average of the logistic and small-LightGBM rank positions
  lgbm_all             LightGBM on every signal, account age included (reference only)

For each: PR-AUC, fraud caught in the top 5%, by type, how often honest new and established
rescuers, individuals and shelters land in the top 5%, and in how many seeds it beats the
chosen model. LightGBM can explain each case too (TreeSHAP contributions, built in).

Usage:
    python -m pawtrust.models.lgbm_fair --seeds 5 --out results/lgbm_fair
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
from lightgbm import LGBMClassifier
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedGroupKFold

from pawtrust.features import BOOLEAN, CATEGORICAL, NUMERIC, build_features
from pawtrust.models.baseline import metrics
from pawtrust.models.final import FAIR_CATEGORICAL, FAIR_NUMERIC, honest_flag_rates
from pawtrust.models.moments import fair_model
from pawtrust.models.moments import AT_DAY0
from pawtrust.sim.simulate import simulate

MODELS = {"logistic_fair": "Regresion logistica justa (elegida)", "lgbm_fair": "LightGBM justo",
          "lgbm_fair_small": "LightGBM justo, arboles chicos", "blend": "Mezcla logistica + LightGBM chico",
          "lgbm_all": "LightGBM con todas las senales (referencia)"}


def lgbm(seed: int, pos_weight: float, small: bool) -> LGBMClassifier:
    if small:
        return LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=7, min_child_samples=40,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
                              scale_pos_weight=pos_weight, random_state=seed, verbose=-1, n_jobs=-1)
    return LGBMClassifier(n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=20,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                          scale_pos_weight=pos_weight, random_state=seed, verbose=-1, n_jobs=-1)


def frame(f: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    x = f[numeric + categorical].copy()
    for c in categorical:
        x[c] = x[c].astype("category")
    for c in numeric:
        x[c] = x[c].astype(float)
    return x


def evaluate(f: pd.DataFrame, seed: int, numeric_fair: list[str]) -> dict:
    y = f["label_is_fraud"].astype(int).to_numpy()
    types = f["label_fraud_type"].to_numpy()
    all_numeric = [c for c in NUMERIC + BOOLEAN if c in f.columns and (c in numeric_fair or c not in FAIR_NUMERIC)]
    if numeric_fair is AT_DAY0:      # day 0: nothing about donations exists yet, for any model
        all_numeric = [c for c in all_numeric if c not in ("donations_asof", "raised_share_asof", "payout_changed_by_asof")]
    xf = frame(f, numeric_fair, FAIR_CATEGORICAL)
    xa = frame(f, all_numeric, CATEGORICAL)
    oof = {k: np.zeros(len(f)) for k in MODELS if k != "blend"}
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in cv.split(f, y, groups=f["rescuer_id"]):
        pw = (len(tr) - y[tr].sum()) / max(1, y[tr].sum())
        oof["logistic_fair"][te] = fair_model(seed, numeric_fair).fit(f.iloc[tr], y[tr]).predict_proba(f.iloc[te])[:, 1]
        oof["lgbm_fair"][te] = lgbm(seed, pw, False).fit(xf.iloc[tr], y[tr]).predict_proba(xf.iloc[te])[:, 1]
        oof["lgbm_fair_small"][te] = lgbm(seed, pw, True).fit(xf.iloc[tr], y[tr]).predict_proba(xf.iloc[te])[:, 1]
        oof["lgbm_all"][te] = lgbm(seed, pw, False).fit(xa.iloc[tr], y[tr]).predict_proba(xa.iloc[te])[:, 1]
    oof["blend"] = (rankdata(oof["logistic_fair"]) + rankdata(oof["lgbm_fair_small"])) / (2 * len(f))
    out = {}
    for k in MODELS:
        m = metrics(y, oof[k], types)
        out[k] = {"pr_auc": m["pr_auc"], "top5_recall": m["top5_recall"], "by_type": m["top5_recall_by_type"],
                  "honest": honest_flag_rates(f, oof[k])}
    return out


def summarise(runs: list[dict]) -> dict:
    warnings.filterwarnings("ignore", "Mean of empty slice")
    mean = lambda xs: round(float(np.nanmean(xs)), 4)
    s = {}
    for day in ("day0", "day7"):
        s[day] = {}
        for k in MODELS:
            pr = [r[day][k]["pr_auc"] for r in runs]
            types = sorted({t for r in runs for t in r[day][k]["by_type"]})
            s[day][k] = {
                "pr_auc": [mean(pr), round(min(pr), 3), round(max(pr), 3)],
                "top5_recall": mean([r[day][k]["top5_recall"] for r in runs]),
                "by_type": {t: mean([r[day][k]["by_type"].get(t, np.nan) for r in runs]) for t in types},
                "honest": {h: mean([r[day][k]["honest"][h] for r in runs])
                           for h in ("honest_new_accounts", "honest_established", "honest_individuals", "honest_shelters")},
                "wins_vs_chosen": sum(r[day][k]["pr_auc"] > r[day]["logistic_fair"]["pr_auc"] for r in runs),
            }
    s["n_seeds"] = len(runs)
    return s


def report_es(s: dict, real: bool) -> str:
    n = s["n_seeds"]
    L = ["# PawTrust - LightGBM justo contra la regresion logistica justa (ocho tipos de fraude)", "",
         f"{n} semillas, 6% de fraude, validacion agrupada por rescatista. Datos de Adoption: "
         + ("reales." if real else "SUSTITUTO SINTETICO."), ""]
    for day, title in (("day0", "Dia 0 (antes de publicar)"), ("day7", "Dia 7 (primera revision)")):
        L += [f"## {title}", "",
              "| Modelo | PR-AUC [min-max] | Fraude capturado en el 5% | Gana a la elegida | Honestos marcados: nuevos / establecidos | individuales / refugios |",
              "|---|---|---|---|---|---|"]
        for k, name in MODELS.items():
            r = s[day][k]
            h = r["honest"]
            win = "-" if k == "logistic_fair" else f"{r['wins_vs_chosen']} de {n}"
            L.append(f"| {name} | {r['pr_auc'][0]:.3f} [{r['pr_auc'][1]:.3f}-{r['pr_auc'][2]:.3f}] | {r['top5_recall']:.0%} | {win} | "
                     f"{h['honest_new_accounts']:.1%} / {h['honest_established']:.1%} | {h['honest_individuals']:.1%} / {h['honest_shelters']:.1%} |")
        types = list(s[day]["logistic_fair"]["by_type"])
        L += ["", "Fraude capturado por tipo:", "", "| Tipo | " + " | ".join(MODELS[k].split(" (")[0] for k in MODELS) + " |",
              "|---|" + "---|" * len(MODELS)]
        for t in types:
            L.append(f"| {t} | " + " | ".join(f"{s[day][k]['by_type'].get(t, float('nan')):.0%}" for k in MODELS) + " |")
        L.append("")
    L += ["Lectura: para cambiar de modelo, LightGBM justo (o la mezcla) tendria que ganar en casi todas las semillas, "
          "por un margen mayor que la variacion entre semillas, sin marcar a mas honestos nuevos.",
          "LightGBM con todas las senales es solo referencia: usa la antiguedad de la cuenta.",
          "Limite: los fraudes son simulados.", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=20261218)
    ap.add_argument("--out", default="results/lgbm_fair")
    args = ap.parse_args()
    cfg_path = Path(args.config)
    base = yaml.safe_load(cfg_path.read_text())
    runs, real = [], False
    for i in range(args.seeds):
        seed = args.first_seed + i
        cfg = copy.deepcopy(base)
        cfg["seed"] = seed
        t = simulate(cfg, cfg_path.resolve().parent.parent)
        real = bool(t["_meta"]["used_real_adoption_data"].iat[0])
        r = {"day0": evaluate(build_features(t, asof_days=0), seed, AT_DAY0),
             "day7": evaluate(build_features(t, asof_days=7), seed, FAIR_NUMERIC)}
        runs.append(r)
        print(f"seed {seed}: " + " | ".join(f"dia 7 {k} {r['day7'][k]['pr_auc']:.3f}" for k in ("logistic_fair", "lgbm_fair", "lgbm_fair_small", "blend")))
    s = summarise(runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(s, indent=2))
    text = report_es(s, real)
    (out / "report_es.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
