"""Week 5: clinic collusion and overdiagnosis, measured with and without the new signals.

Three scenarios, same seeds, same grouped folds, chosen (fair) logistic model:

  A. six fraud types (the week-4 world), model with the new signals
     -> the new signals must not hurt what already worked
  B. eight fraud types, model WITHOUT the new signals (the week-4 model)
     -> how much of collusion and overdiagnosis the old model misses
  C. eight fraud types, model WITH the new signals
     -> what the clinic and diagnosis signals recover

Usage:
    python -m pawtrust.models.week5 --seeds 5 --out results/week5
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

from pawtrust.features import build_features, moderator_rules
from pawtrust.models.baseline import metrics
from pawtrust.models.final import FAIR_CATEGORICAL, FAIR_NUMERIC, honest_flag_rates
from pawtrust.sim.simulate import simulate

WEEK5_SIGNALS = ["clinic_prior_closed", "clinic_invoice_vs_pricelist", "clinic_invoice_equals_raised",
                 "clinic_rescuer_concentration", "pair_prior_closed", "pair_invoice_vs_pricelist",
                 "pair_invoice_equals_raised", "el_severity_evidence", "profile_minor_declared_severe"]
WEEK5_TYPES = ["clinic_collusion", "overdiagnosis"]
OLD_NUMERIC = [c for c in FAIR_NUMERIC if c not in WEEK5_SIGNALS]

SCENARIOS = {
    "A0": ("Seis tipos, modelo de la semana 4", False, False),
    "A": ("Seis tipos, modelo con senales nuevas", False, True),
    "B": ("Ocho tipos, modelo de la semana 4", True, False),
    "C": ("Ocho tipos, modelo con senales nuevas", True, True),
}


def fair_model(seed: int, numeric: list[str]) -> Pipeline:
    pre = ColumnTransformer([("num", StandardScaler(), numeric),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), FAIR_CATEGORICAL)])
    clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=seed)
    return Pipeline([("pre", pre), ("clf", clf)])


def scenario_cfg(base: dict, seed: int, eight_types: bool) -> dict:
    cfg = copy.deepcopy(base)
    cfg["seed"] = seed
    for t in WEEK5_TYPES:
        if t in cfg["fraud"]["types"]:
            cfg["fraud"]["types"][t]["enabled"] = eight_types
    return cfg


# Controls outside the ranked queue: each runs on every case, and its alert goes to its own check
CONTROLS = {
    "pair_alert": ("Alerta de pareja rescatista-clinica: 40% o mas de sus facturas igualan lo recaudado",
                   "clinic_collusion", lambda f: f["pair_invoice_equals_raised"] >= 0.4),
    "imaging_hold": ("Retencion: tratamiento grave sin radiografia ni notas del veterinario",
                     "overdiagnosis", lambda f: f["el_severity_evidence"] == 0),
    "profile_check": ("Revision: el perfil dice lesion menor y se declara un tratamiento grave",
                      "overdiagnosis", lambda f: f["profile_minor_declared_severe"] == 1),
}


def control_hits(f: pd.DataFrame) -> dict:
    honest = ~f["label_is_fraud"].astype(bool)
    out = {}
    for k, (_, target, rule) in CONTROLS.items():
        hit = rule(f).astype(bool)
        tgt = f["label_fraud_type"] == target
        out[k] = {"target_caught": float(hit[tgt].mean()) if tgt.any() else np.nan,
                  "honest_hit": int((hit & honest).sum()), "honest_n": int(honest.sum())}
    return out


def run_one(f: pd.DataFrame, seed: int, numeric: list[str]) -> dict:
    y = f["label_is_fraud"].astype(int).to_numpy()
    oof = np.zeros(len(f))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in cv.split(f, y, groups=f["rescuer_id"]):
        oof[te] = fair_model(seed, numeric).fit(f.iloc[tr], y[tr]).predict_proba(f.iloc[te])[:, 1]
    m = metrics(y, oof, f["label_fraud_type"].to_numpy())
    m["honest_flag_rates"] = honest_flag_rates(f, oof)
    rules = metrics(y, moderator_rules(f).to_numpy(), f["label_fraud_type"].to_numpy())
    m["checklist_pr_auc"] = rules["pr_auc"]
    m["controls"] = control_hits(f)
    return m


def summarise(runs: list[dict]) -> dict:
    warnings.filterwarnings("ignore", "Mean of empty slice")
    pr = [r["pr_auc"] for r in runs]
    types = sorted({t for r in runs for t in r["top5_recall_by_type"]})
    hf = lambda k: round(float(np.mean([r["honest_flag_rates"][k] for r in runs])), 4)
    return {
        "pr_auc": [round(float(np.mean(pr)), 3), round(min(pr), 3), round(max(pr), 3)],
        "checklist_pr_auc": round(float(np.mean([r["checklist_pr_auc"] for r in runs])), 3),
        "top5_recall": round(float(np.mean([r["top5_recall"] for r in runs])), 3),
        "prevalence": round(float(np.mean([r["prevalence"] for r in runs])), 4),
        "by_type": {t: round(float(np.nanmean([r["top5_recall_by_type"].get(t, np.nan) for r in runs])), 3) for t in types},
        "honest_new": hf("honest_new_accounts"), "honest_established": hf("honest_established"),
        "honest_individuals": hf("honest_individuals"), "honest_shelters": hf("honest_shelters"),
        "controls": {k: {"target_caught": round(float(np.nanmean([r["controls"][k]["target_caught"] for r in runs])), 3),
                         "honest_hit": round(float(np.mean([r["controls"][k]["honest_hit"] for r in runs])), 1),
                         "honest_n": int(np.mean([r["controls"][k]["honest_n"] for r in runs]))} for k in CONTROLS},
    }


def report_es(s: dict, n_seeds: int, real: bool) -> str:
    lines = ["# PawTrust - semana 5: colusion con la clinica y sobrediagnostico", "",
             f"{n_seeds} semillas, 6% de fraude, regresion logistica elegida (sin antiguedad de cuenta ni datos del animal), "
             "validacion cruzada agrupada por rescatista. Datos de Adoption: " + ("reales." if real else "SUSTITUTO SINTETICO."), "",
             "| Escenario | PR-AUC | Lista de verificacion | Fraude capturado en el 5% | Honestos marcados: nuevos / establecidos | individuales / refugios |",
             "|---|---|---|---|---|---|"]
    for k, (name, _, _) in SCENARIOS.items():
        r = s[k]
        lines.append(f"| {k}. {name} | {r['pr_auc'][0]:.3f} [{r['pr_auc'][1]:.3f} - {r['pr_auc'][2]:.3f}] | "
                     f"{r['checklist_pr_auc']:.3f} | {r['top5_recall']:.0%} | {r['honest_new']:.1%} / {r['honest_established']:.1%} | "
                     f"{r['honest_individuals']:.1%} / {r['honest_shelters']:.1%} |")
    types = sorted(set(s["A"]["by_type"]) | set(s["C"]["by_type"]))
    keys = list(SCENARIOS)
    lines += ["", "Fraude capturado en el 5% revisado, por tipo:", "", "| Tipo | " + " | ".join(keys) + " |",
              "|---|" + "---|" * len(keys)]
    fmt = lambda v: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.0%}"
    for t in types:
        lines.append(f"| {t} | " + " | ".join(fmt(s[k]["by_type"].get(t)) for k in keys) + " |")
    lines += ["", "Controles aparte de la cola (escenario C, ocho tipos): corren sobre todos los casos.", "",
              "| Control | Fraudes del tipo que detecta | Casos honestos que activa |", "|---|---|---|"]
    for k, (name, target, _) in CONTROLS.items():
        r = s["C"]["controls"][k]
        lines.append(f"| {name} | {fmt(r['target_caught'])} de {target} | {r['honest_hit']:.0f} de {r['honest_n']:,} |")
    lines += ["", "Lectura: A0 contra A dice si las senales nuevas danan lo que ya funcionaba; "
              "B contra C dice cuanto recuperan de la colusion y el sobrediagnostico.",
              "La colusion solo se ve cuando la pareja rescatista-clinica ya tiene casos cerrados: "
              "los primeros casos de cada pareja son invisibles por diseno.", "Limite: los fraudes son simulados.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=20261218)
    ap.add_argument("--out", default="results/week5")
    args = ap.parse_args()
    cfg_path = Path(args.config)
    base = yaml.safe_load(cfg_path.read_text())
    base_dir = cfg_path.resolve().parent.parent
    runs = {k: [] for k in SCENARIOS}
    real = False
    for i in range(args.seeds):
        seed = args.first_seed + i
        feats = {}
        for eight in (False, True):
            t = simulate(scenario_cfg(base, seed, eight), base_dir)
            real = bool(t["_meta"]["used_real_adoption_data"].iat[0])
            feats[eight] = build_features({k: t[k] for k in ("cases", "rescuers", "donations")})
        for k, (_, eight, new) in SCENARIOS.items():
            runs[k].append(run_one(feats[eight], seed, FAIR_NUMERIC if new else OLD_NUMERIC))
        print(f"seed {seed}: " + " | ".join(f"{k} {runs[k][-1]['pr_auc']:.3f}" for k in SCENARIOS))
    s = {k: summarise(v) for k, v in runs.items()}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(s, indent=2))
    text = report_es(s, args.seeds, real)
    (out / "report_es.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
