"""How much the baseline results depend on the simulator's strongest assumptions.

Re-runs the simulator and both baselines across fraud rates (2%, 6%, 10%) and two
behaviour scenarios:
  - base: 60% of fraud from new accounts, 85% paid to a personal account
  - conservative: 30% from new accounts, 50% to a personal account

PR-AUC is reported with its lift over chance (PR-AUC / prevalence), because a
higher fraud rate raises PR-AUC by itself. Each combination runs with several
seeds (new simulated population and new CV split each time), and the report
gives the mean with the lowest and highest value, so a single lucky run cannot
be quoted as the result.

Usage:
    python -m pawtrust.models.sensitivity --out results/sensitivity
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import pandas as pd
import yaml

from pawtrust.features import build_features, moderator_rules
from pawtrust.models.baseline import grouped_cv, metrics
from pawtrust.sim.simulate import simulate

SCENARIOS = {
    "base": {"new_account_share": 0.60, "personal_account_share": 0.85},
    "conservative": {"new_account_share": 0.30, "personal_account_share": 0.50},
}
RATES = [0.02, 0.06, 0.10]


def run(cfg: dict, base_dir: Path, seeds: list[int]) -> list[dict]:
    rows = []
    for scen, params in SCENARIOS.items():
        for rate in RATES:
          for seed in seeds:
            c = copy.deepcopy(cfg)
            c["seed"] = seed
            c["fraud"]["base_rate"] = rate
            c["fraud"].update(params)
            t = simulate(c, base_dir)
            f = build_features({k: t[k] for k in ("cases", "rescuers", "donations")})
            y = f["label_is_fraud"].astype(int).to_numpy()
            types = f["label_fraud_type"].to_numpy()
            rules = metrics(y, moderator_rules(f).to_numpy(), types)
            oof, _ = grouped_cv(f, seed)
            logit = metrics(y, oof, types)
            for name, m in [("checklist", rules), ("logistic", logit)]:
                rows.append({"scenario": scen, "fraud_rate": rate, "seed": seed, "model": name,
                             "n_fraud": m["n_fraud"], "pr_auc": m["pr_auc"],
                             "lift": round(m["pr_auc"] / m["prevalence"], 1),
                             "top5_recall": m["top5_recall"], "top5_precision": m["top5_precision"]})
            print(f"{scen:13s} rate {rate:.0%} seed {seed}: checklist {rules['pr_auc']:.3f} | logistic {logit['pr_auc']:.3f}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--out", default="results/sensitivity")
    ap.add_argument("--seeds", type=int, default=5, help="number of seeds per combination")
    ap.add_argument("--first-seed", type=int, default=20261218)
    args = ap.parse_args()
    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text())
    seeds = [args.first_seed + i for i in range(args.seeds)]
    df = pd.DataFrame(run(cfg, cfg_path.resolve().parent.parent, seeds))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "sensitivity_runs.csv", index=False)
    summary = summarise(df)
    summary.to_csv(out / "sensitivity_summary.csv", index=False)
    text = report_es(summary, len(seeds))
    (out / "sensitivity_es.md").write_text(text, encoding="utf-8")
    print(text)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["scenario", "fraud_rate", "model"])
    out = g.agg(n_fraud=("n_fraud", "mean"),
                pr_auc_mean=("pr_auc", "mean"), pr_auc_min=("pr_auc", "min"), pr_auc_max=("pr_auc", "max"),
                lift_mean=("lift", "mean"),
                top5_recall_mean=("top5_recall", "mean"), top5_recall_min=("top5_recall", "min"),
                top5_recall_max=("top5_recall", "max")).reset_index()
    # How often the logistic regression beats the checklist on the same seed
    wide = df.pivot_table(index=["scenario", "fraud_rate", "seed"], columns="model", values="pr_auc").reset_index()
    wins = (wide["logistic"] > wide["checklist"]).groupby([wide["scenario"], wide["fraud_rate"]]).mean()
    out["logistic_wins_share"] = [wins.loc[(s, r)] for s, r in zip(out["scenario"], out["fraud_rate"])]
    return out.round(3)


def report_es(s: pd.DataFrame, n_seeds: int) -> str:
    name = {"checklist": "Lista de verificacion", "logistic": "Regresion logistica"}
    lines = [
        "# PawTrust - sensibilidad de los modelos base", "",
        f"Cada combinacion se corrio con {n_seeds} semillas. Se reporta el promedio y, entre corchetes, el valor minimo y maximo.", "",
        "Escenario base: 60% de los fraudes desde cuentas nuevas y 85% con cobro en cuenta personal.",
        "Escenario conservador: 30% y 50%.", "",
        "| Escenario | Tasa de fraude | Fraudes | Modelo | PR-AUC | Veces mejor que el azar | Fraude capturado en el 5% | Gana la regresion |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in s.iterrows():
        wins = f"{r['logistic_wins_share']:.0%} de las semillas" if r["model"] == "logistic" else ""
        lines.append(
            f"| {r['scenario']} | {r['fraud_rate']:.0%} | {r['n_fraud']:.0f} | {name[r['model']]} | "
            f"{r['pr_auc_mean']:.3f} [{r['pr_auc_min']:.3f} - {r['pr_auc_max']:.3f}] | {r['lift_mean']:.1f} | "
            f"{r['top5_recall_mean']:.0%} [{r['top5_recall_min']:.0%} - {r['top5_recall_max']:.0%}] | {wins} |")
    lines += ["", "Limite: los fraudes son simulados; el rango mide la variacion del muestreo, no el desempeno contra estafadores reales.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
