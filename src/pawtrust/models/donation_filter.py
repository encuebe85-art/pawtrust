"""Week 5: filter for anomalous donations, before the card is charged.

Card testing: someone with a list of stolen card numbers makes many small "donations" to
find out which cards still work. The campaign gets almost nothing (most are declined),
but every attempt costs processing fees, chargebacks follow, and the payment provider
may block the platform. The filter runs on every attempt in real time, with only what is
known before that attempt: earlier attempts and their outcomes.

Signals (all from earlier attempts only):
  dev_1h          attempts from the same device in the last hour (any campaign)
  dev_declines_24h  declined attempts from the same device in the last 24 hours
  net_1h          attempts from the same network in the last hour
  case_10m        attempts on the same campaign in the last 10 minutes
  amount          small amounts are typical of testing, but honest donors give RM1-5 too

Three filters are compared on the months after a 6-month warm-up:
  velocity rules   dev_1h >= 3, or dev_declines_24h >= 2, or net_1h >= 10
  Isolation Forest unsupervised: fitted on the first 6 months without labels, it holds
                   the 5% (or 10%) of attempts that look least like the rest
  both             either one holds the attempt

A held attempt is not refused: the donor is asked for an extra check (3-D Secure or a
CAPTCHA). An honest donor passes in seconds; a testing script stops.

Usage:
    python -m pawtrust.models.donation_filter --seeds 5 --out results/donations
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import IsolationForest

from pawtrust.sim.simulate import simulate

FEATURES = ["dev_1h", "dev_declines_24h", "net_1h", "case_10m", "log_amount", "small_amount"]
WARMUP_MONTHS = 6
IF_HOLD_SHARES = (0.05, 0.10)   # share of warm-up attempts the forest treats as unusual


def velocity_features(donations: pd.DataFrame) -> pd.DataFrame:
    d = donations.sort_values("ts", kind="stable").reset_index(drop=True)
    d["one"] = 1.0
    d["declined"] = (d["status"] == "declined").astype(float)
    feats = {}
    for name, key, window, value in (("dev_1h", "device_id", "60min", "one"),
                                     ("dev_declines_24h", "device_id", "24h", "declined"),
                                     ("net_1h", "network_id", "60min", "one"),
                                     ("case_10m", "case_id", "10min", "one")):
        g = d.groupby(key, sort=False)
        vals = np.empty(len(d))
        for _, idx in g.indices.items():
            sub = d.iloc[idx]
            r = sub.set_index("ts")[value].rolling(window).sum().to_numpy()
            vals[idx] = r - sub[value].to_numpy()          # exclude the attempt itself
        feats[name] = vals
    for k, v in feats.items():
        d[k] = v
    d["log_amount"] = np.log1p(d["amount_rm"])
    d["small_amount"] = (d["amount_rm"] <= 5).astype(float)
    return d.drop(columns=["one", "declined"])


def run_filters(d: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    start = d["ts"].min()
    warm = d["ts"] < start + pd.DateOffset(months=WARMUP_MONTHS)
    rules = ((d["dev_1h"] >= 3) | (d["dev_declines_24h"] >= 2) | (d["net_1h"] >= 10)).to_numpy()
    iso = IsolationForest(n_estimators=200, random_state=seed).fit(d.loc[warm, FEATURES])
    score = -iso.score_samples(d[FEATURES])
    out = {"rules": rules, "test": (~warm).to_numpy()}
    for share in IF_HOLD_SHARES:
        forest = score > np.quantile(score[warm.to_numpy()], 1 - share)
        tag = f"{round(share * 100)}"
        out[f"forest{tag}"] = forest
        out[f"both{tag}"] = rules | forest
    return out


def evaluate(d: pd.DataFrame, held: np.ndarray, test: np.ndarray) -> dict:
    t = d[test]
    h = held[test]
    bot = t["label_is_bot"].to_numpy()
    honest = ~bot
    would_pay = bot & (t["status"] == "approved").to_numpy()
    viral = t["label_viral_rush"].to_numpy()
    # Per attack: how many attempts get through before the first hold
    tb = t[bot].assign(held=h[bot]).sort_values("ts", kind="stable")
    before = []
    for _, g in tb.groupby("case_id"):
        hit = np.flatnonzero(g["held"].to_numpy())
        before.append(int(hit[0]) if len(hit) else len(g))
    before = np.array(before) if before else np.array([0])
    return {"bot_held": float(h[bot].mean()) if bot.any() else np.nan,
            "bot_charges_prevented": float(h[would_pay].mean()) if would_pay.any() else np.nan,
            "honest_held": float(h[honest].mean()), "honest_held_n": int(h[honest].sum()),
            "honest_held_rm": float(t.loc[h & honest, "amount_rm"].sum()),
            "viral_held": float(h[viral].mean()) if viral.any() else np.nan,
            "attempts_before_hold_median": float(np.median(before)),
            "attacks_stopped_within_5": float((before <= 5).mean()),
            "n_attacks": int(len(before)), "n_honest": int(honest.sum()), "n_bot": int(bot.sum())}


def summarise(runs: list[dict]) -> dict:
    out = {}
    for f in runs[0]:
        out[f] = {k: round(float(np.nanmean([r[f][k] for r in runs])), 4) for k in runs[0][f]}
    return out


NAMES = {"rules": "Reglas de velocidad", "forest5": "Isolation Forest (retiene 5%)",
         "both5": "Reglas + Isolation Forest 5% (recomendado)", "both10": "Reglas + Isolation Forest 10%"}


def report_es(s: dict, n: int, real: bool) -> str:
    pct = lambda v: f"{v:.0%}"
    L = ["# PawTrust - semana 5: filtro de donaciones anomalas (prueba de tarjetas robadas)", "",
         f"{n} semillas. Se evaluan los meses despues de un calentamiento de {WARMUP_MONTHS} meses. Datos de Adoption: "
         + ("reales." if real else "SUSTITUTO SINTETICO."),
         "Realismo: los bots usan identificadores normales y varios dispositivos; a los honestos tambien les rechazan "
         "la tarjeta (3%), tambien donan RM1-5 y hay campanas virales con avalanchas de donantes reales.", "",
         "| Filtro | Intentos de bots retenidos | Cobros de bots evitados | Donaciones honestas retenidas | En avalanchas virales | Intentos antes de frenar un ataque (mediana) | Ataques frenados en 5 intentos o menos |",
         "|---|---|---|---|---|---|---|"]
    for k, name in NAMES.items():
        r = s[k]
        L.append(f"| {name} | {pct(r['bot_held'])} | {pct(r['bot_charges_prevented'])} | {r['honest_held']:.2%} "
                 f"({r['honest_held_n']:.0f} de {r['n_honest']:,.0f}) | {pct(r['viral_held'])} | "
                 f"{r['attempts_before_hold_median']:.0f} | {pct(r['attacks_stopped_within_5'])} |")
    L += ["", "El 10% atrapa casi todo, pero retiene muchas donaciones de las campanas virales: "
          "por eso se recomienda el 5%.", "", f"Ataques evaluados por corrida: {s['both5']['n_attacks']:.0f}. Una donacion retenida no se rechaza: "
          "se pide una verificacion extra (3-D Secure o CAPTCHA). Un donante honesto la pasa en segundos; un script se detiene.",
          "Limite: los ataques son simulados.", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=20261218)
    ap.add_argument("--out", default="results/donations")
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
        d = velocity_features(t["donations"])
        held = run_filters(d, seed)
        r = {k: evaluate(d, held[k], held["test"]) for k in NAMES}
        runs.append(r)
        print(f"seed {seed}: " + " | ".join(f"{k} bots {r[k]['bot_held']:.0%} honestos {r[k]['honest_held']:.2%}" for k in NAMES))
    s = summarise(runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(s, indent=2))
    text = report_es(s, args.seeds, real)
    (out / "report_es.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
