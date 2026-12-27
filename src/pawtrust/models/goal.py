"""Week 5: the goal estimator against the clinic price list the simulator hands out for free.

Until now the scoring model compared each goal with the clinic's own price list
(treatment range x clinic price index). PetFinder.my has no such lists, so that signal is
an oracle. Here it is replaced with the learned range from pawtrust.goal_estimator and
measured on the same seeds:

  1. Calibration: how often an honest case's real cost falls inside P10-P90.
  2. The goal rule on its own (goal above 1.15 x P90, or 1.5 x P90): what it catches, whom it bothers.
  3. The chosen fair model at day 0 and day 7 with the oracle and with the estimator.

Usage:
    python -m pawtrust.models.goal --seeds 5 --out results/goal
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

from pawtrust.features import build_features
from pawtrust.goal_estimator import add_goal_features, estimate_goal_range
from pawtrust.models.final import FAIR_NUMERIC
from pawtrust.models.moments import AT_DAY0, oof_scores
from pawtrust.models.baseline import metrics
from pawtrust.sim.simulate import simulate

ORACLE = ["goal_vs_clinic_high", "goal_vs_clinic_mid"]
LEARNED = ["goal_vs_est_p90", "goal_vs_est_p50", "goal_range_learned"]
RULES = {"1.15": 1.15, "1.5": 1.5}
WATCH = ["inflated_goal", "sophisticated", "clinic_collusion", "overdiagnosis"]


def swap(cols: list[str]) -> list[str]:
    return [c for c in cols if c not in ORACLE] + LEARNED


def run_seed(t: dict, seed: int) -> dict:
    c = t["cases"]
    est = estimate_goal_range(t).merge(c[["case_id", "true_cost_rm", "goal_rm", "label_is_fraud", "label_fraud_type"]],
                                       on="case_id")
    h = est[~est["label_is_fraud"]]
    learned = h[h["goal_range_learned"]]
    inside = (learned["true_cost_rm"] >= learned["goal_p10"]) & (learned["true_cost_rm"] <= learned["goal_p90"])
    out = {"learned_share": float(est["goal_range_learned"].mean()), "coverage": float(inside.mean()),
           "width": float((learned["goal_p90"] / learned["goal_p10"]).median()), "rules": {}}
    for name, k in RULES.items():
        flag = est["goal_rm"] > k * est["goal_p90"]
        out["rules"][name] = {"honest": float(flag[~est["label_is_fraud"]].mean()),
                              **{tt: float(flag[est["label_fraud_type"] == tt].mean()) for tt in WATCH}}
    y = None
    for day, cols in ((0, AT_DAY0), (7, FAIR_NUMERIC)):
        f = add_goal_features(build_features(t, asof_days=day), t, asof_days=day)
        y = f["label_is_fraud"].astype(int).to_numpy()
        types = f["label_fraud_type"].to_numpy()
        for name, used in (("oracle", cols), ("learned", swap(cols))):
            m = metrics(y, oof_scores(f, seed, used), types)
            out[f"day{day}_{name}"] = {"pr_auc": m["pr_auc"], "top5_recall": m["top5_recall"],
                                       "inflated_goal": m["top5_recall_by_type"].get("inflated_goal", np.nan)}
    return out


def summarise(runs: list[dict]) -> dict:
    warnings.filterwarnings("ignore", "Mean of empty slice")
    mean = lambda xs: round(float(np.nanmean(xs)), 3)
    s = {k: mean([r[k] for r in runs]) for k in ("learned_share", "coverage", "width")}
    s["rules"] = {n: {k: mean([r["rules"][n][k] for r in runs]) for k in runs[0]["rules"][n]} for n in RULES}
    for key in [k for k in runs[0] if k.startswith("day")]:
        pr = [r[key]["pr_auc"] for r in runs]
        s[key] = {"pr_auc": [mean(pr), round(min(pr), 3), round(max(pr), 3)],
                  "top5_recall": mean([r[key]["top5_recall"] for r in runs]),
                  "inflated_goal": mean([r[key]["inflated_goal"] for r in runs])}
    return s


def report_es(s: dict, n: int, real: bool) -> str:
    pct = lambda v: f"{v:.0%}"
    L = ["# PawTrust - semana 5: estimador de meta", "",
         f"{n} semillas, 6% de fraude, ocho tipos. Datos de Adoption: " + ("reales." if real else "SUSTITUTO SINTETICO."), "",
         "El estimador arranca con los rangos publicados y aprende de las facturas ya recibidas "
         "(regresion cuantilica P10, P50, P90; se reajusta cada mes, sin mirar al futuro).", "",
         f"- Casos con rango aprendido (no el publicado): {pct(s['learned_share'])}",
         f"- Costos honestos dentro de P10-P90: {pct(s['coverage'])} (lo esperado es cerca de 80%)",
         f"- Ancho del rango (P90 / P10): {s['width']:.2f} veces", "",
         "Regla sola, sobre todos los casos:", "",
         "| Regla | Honestos marcados | Meta inflada | Sofisticado | Colusion | Sobrediagnostico |", "|---|---|---|---|---|---|"]
    for name, r in s["rules"].items():
        L.append(f"| Meta mayor a {name} x P90 | {r['honest']:.1%} | {pct(r['inflated_goal'])} | {pct(r['sophisticated'])} | "
                 f"{pct(r['clinic_collusion'])} | {pct(r['overdiagnosis'])} |")
    L += ["", "Modelo elegido con el precio de lista regalado (oraculo) contra el estimador aprendido:", "",
          "| Momento | Senal de meta | PR-AUC | Fraude capturado en el 5% | Meta inflada capturada |", "|---|---|---|---|---|"]
    for day in (0, 7):
        for name, label in (("oracle", "Precio de lista (oraculo)"), ("learned", "Estimador aprendido")):
            r = s[f"day{day}_{name}"]
            L.append(f"| Dia {day} | {label} | {r['pr_auc'][0]:.3f} [{r['pr_auc'][1]:.3f} - {r['pr_auc'][2]:.3f}] | "
                     f"{pct(r['top5_recall'])} | {pct(r['inflated_goal'])} |")
    L += ["", "Lectura: el oraculo es un techo; lo que cuenta es cuanto se acerca el estimador, que si existe en la vida real.",
          "Limite: los costos son simulados a partir de rangos publicados y supuestos.", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=20261218)
    ap.add_argument("--out", default="results/goal")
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
        r = run_seed(t, seed)
        runs.append(r)
        print(f"seed {seed}: cobertura {r['coverage']:.0%} | dia 7 oraculo {r['day7_oracle']['pr_auc']:.3f} "
              f"vs aprendido {r['day7_learned']['pr_auc']:.3f}")
    s = summarise(runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(s, indent=2))
    text = report_es(s, args.seeds, real)
    (out / "report_es.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
