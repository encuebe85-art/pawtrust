"""How much the baseline results depend on the simulator's strongest assumptions.

Re-runs the simulator and both baselines across fraud rates (2%, 6%, 10%) and two
behaviour scenarios:
  - base: 60% of fraud from new accounts, 85% paid to a personal account
  - conservative: 30% from new accounts, 50% to a personal account

PR-AUC is reported with its lift over chance (PR-AUC / prevalence), because a
higher fraud rate raises PR-AUC by itself.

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


def run(cfg: dict, base_dir: Path, seed: int) -> list[dict]:
    rows = []
    for scen, params in SCENARIOS.items():
        for rate in RATES:
            c = copy.deepcopy(cfg)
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
                rows.append({"scenario": scen, "fraud_rate": rate, "model": name,
                             "n_fraud": m["n_fraud"], "pr_auc": m["pr_auc"],
                             "lift": round(m["pr_auc"] / m["prevalence"], 1),
                             "top5_recall": m["top5_recall"], "top5_precision": m["top5_precision"]})
            print(f"{scen:13s} rate {rate:.0%}: checklist {rules['pr_auc']:.3f} | logistic {logit['pr_auc']:.3f}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--out", default="results/sensitivity")
    ap.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args()
    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text())
    rows = run(cfg, cfg_path.resolve().parent.parent, args.seed)
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "sensitivity.csv", index=False)
    piv = df.pivot_table(index=["scenario", "fraud_rate"], columns="model", values=["pr_auc", "lift", "top5_recall"])
    (out / "sensitivity.txt").write_text(piv.round(3).to_string())
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
