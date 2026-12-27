"""Helpers for the public Kaggle notebook: find the competition data, write a config that
points at it, and turn each step's metrics.json into English tables for the reader.

Nothing here writes Kaggle data anywhere: results hold only aggregated metrics.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

TYPE_NAMES = {
    "recycled_photo": "Recycled photo", "inflated_goal": "Inflated goal", "account_change": "Payout account changed",
    "no_closing_docs": "Never closes", "ngo_impersonation": "Impersonates a shelter", "sophisticated": "Sophisticated (one signal)",
    "clinic_collusion": "Clinic collusion", "overdiagnosis": "Overdiagnosis (upcoding)",
}


def _header(path: Path) -> str:
    with open(path, encoding="utf-8", errors="ignore") as fh:
        return fh.readline()


def find_inputs(root: str | Path = "/kaggle/input") -> dict[str, Path | None]:
    """Locate PetFinder Adoption train.csv and the Pawpularity photo folder under root."""
    root = Path(root)
    adoption, pawpularity = None, None
    # Only the first few folder levels: a full recursive walk would visit every photo
    # and metadata file (over 100,000 on Kaggle) and take minutes.
    found = [p for depth in range(1, 5) for p in root.glob("/".join(["*"] * depth) + "/train.csv")]
    for csv in sorted(found):
        head = _header(csv)
        if adoption is None and "RescuerID" in head and "PetID" in head:
            adoption = csv
        if pawpularity is None and "Pawpularity" in head:
            folder = csv.parent / "train"
            if folder.is_dir() and any(folder.glob("*.jpg")):
                pawpularity = folder
    return {"adoption_csv": adoption, "pawpularity_photos": pawpularity}


def write_config(base_config: str | Path, adoption_csv: Path | None, out: str | Path) -> Path:
    """Copy the project config, pointing it at the Adoption file found on Kaggle."""
    cfg = yaml.safe_load(Path(base_config).read_text())
    if adoption_csv is not None:
        cfg["paths"]["adoption_csv"] = str(Path(adoption_csv).resolve())
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def _load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def _rng(v: list) -> str:
    return f"{v[0]:.3f} [{v[1]:.3f}-{v[2]:.3f}]"


def model_table(path: str | Path) -> pd.DataFrame:
    s = _load(path)["summary"]
    names = {"checklist": "Checklist (10 red flags)", "logistic": "Logistic, all signals",
             "logistic_fair": "Logistic, fair (chosen)", "lightgbm": "LightGBM"}
    rows = []
    for k, name in names.items():
        r = s[k]
        rows.append({"Model": name, "PR-AUC [min-max]": _rng(r["pr_auc"]), "Fraud caught reviewing top 5%": f"{r['top5_recall']:.0%}",
                     "Honest flagged: new / established": f"{r['honest_new_flag_rate']:.1%} / {r['honest_established_flag_rate']:.1%}",
                     "Honest flagged: individuals / shelters": f"{r['honest_individual_flag_rate']:.1%} / {r['honest_shelter_flag_rate']:.1%}"})
    return pd.DataFrame(rows).set_index("Model")


def by_type_table(path: str | Path, model: str = "logistic_fair") -> pd.DataFrame:
    r = _load(path)["summary"][model]["top5_recall_by_type"]
    return pd.DataFrame({"Fraud caught (top 5%)": {TYPE_NAMES.get(k, k): f"{v:.0%}" for k, v in r.items()}})


def explanations(path: str | Path) -> pd.DataFrame:
    ex = _load(path)["explanations"]["examples"]
    return pd.DataFrame([{"Case": e["case_id"], "Simulated fraud": TYPE_NAMES.get(e["fraud_type"], e["fraud_type"]),
                          "Trust score (0-100)": e["trust_score_0_100"],
                          "Reasons shown to the moderator": "; ".join(e["reasons_raising_risk"])} for e in ex]).set_index("Case")


def week5_table(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = _load(path)
    names = {"A0": "6 types, week-4 model", "A": "6 types, + clinic & diagnosis signals",
             "B": "8 types, week-4 model", "C": "8 types, + clinic & diagnosis signals"}
    main = pd.DataFrame([{"Scenario": n, "PR-AUC [min-max]": _rng(s[k]["pr_auc"]),
                          "Clinic collusion caught": "-" if "clinic_collusion" not in s[k]["by_type"] else f"{s[k]['by_type']['clinic_collusion']:.0%}",
                          "Overdiagnosis caught": "-" if "overdiagnosis" not in s[k]["by_type"] else f"{s[k]['by_type']['overdiagnosis']:.0%}"}
                         for k, n in names.items()]).set_index("Scenario")
    ctl = {"pair_alert": ("Rescuer-clinic pair: 40%+ of its invoices equal exactly what was raised", "clinic_collusion"),
           "imaging_hold": ("Hold: severe treatment with no X-ray or vet notes", "overdiagnosis"),
           "profile_check": ("Review: profile says minor injury, severe treatment declared", "overdiagnosis")}
    c = s["C"]["controls"]
    controls = pd.DataFrame([{"Control (runs on every case)": n, "Catches": f"{c[k]['target_caught']:.0%} of {TYPE_NAMES[t]}",
                              "Honest cases it touches": f"{c[k]['honest_hit']:.0f} of {c[k]['honest_n']:,}"}
                             for k, (n, t) in ctl.items()]).set_index("Control (runs on every case)")
    return main, controls


def moments_tables(path: str | Path) -> tuple[pd.DataFrame, str, pd.DataFrame]:
    s = _load(path)
    names = {"day0": "Day 0 (before publishing)", "day7": "Day 7 (first review)", "closing": "Closing (committed date)"}
    rows = [{"Review moment": n, "PR-AUC [min-max]": _rng(s["moments"][k]["pr_auc"]),
             "Fraud caught in its top 5%": f"{s['moments'][k]['top5_recall']:.0%}",
             "Frauds first seen here": f"{s['first_moment'][k]:.0f} of {s['n_fraud']:.0f}"} for k, n in names.items()]
    rows.append({"Review moment": "Any of the three", "PR-AUC [min-max]": "-", "Fraud caught in its top 5%": f"{s['any']['recall']:.0%}",
                 "Frauds first seen here": "-"})
    note = (f"Honest cases flagged at least once: {s['any']['honest']:.1%}. Pausing a campaign when it is flagged stops "
            f"{s['money']['protected_share']:.0%} of the money donated to fraudulent campaigns.")
    fz = s["freeze"]
    freeze = pd.DataFrame([
        {"Measure": "Money reaching a fraudster's new account (RM per run)", "Without control": f"{fz['diverted_without']:,.0f}",
         "With frozen payout account": f"{fz['diverted_with']:,.0f}"},
        {"Measure": "Honest campaigns that change account for good reasons", "Without control": f"{fz['honest_changes']:.0f}",
         "With frozen payout account": f"donations paused 2 days: RM {fz['honest_paused_rm']:,.0f} "
                                       f"({fz['honest_paused_rm'] / fz['honest_total_rm']:.2%} of honest donations)"},
    ]).set_index("Measure")
    return pd.DataFrame(rows).set_index("Review moment"), note, freeze


def goal_tables(path: str | Path) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    s = _load(path)
    note = (f"Learned range used for {s['learned_share']:.0%} of cases; honest costs inside P10-P90: {s['coverage']:.0%} "
            f"(target about 80%); range width P90/P10: {s['width']:.2f}x.")
    rules = pd.DataFrame([{"Rule": f"Goal above {k} x P90", "Honest flagged": f"{r['honest']:.1%}",
                           "Inflated goal": f"{r['inflated_goal']:.0%}", "Sophisticated": f"{r['sophisticated']:.0%}",
                           "Clinic collusion": f"{r['clinic_collusion']:.0%}", "Overdiagnosis": f"{r['overdiagnosis']:.0%}"}
                          for k, r in s["rules"].items()]).set_index("Rule")
    model = pd.DataFrame([{"Moment": f"Day {d}", "Goal signal": lab, "PR-AUC [min-max]": _rng(s[f"day{d}_{k}"]["pr_auc"]),
                           "Inflated goals caught": f"{s[f'day{d}_{k}']['inflated_goal']:.0%}"}
                          for d in (0, 7) for k, lab in (("oracle", "Clinic price list (not available in real life)"),
                                                         ("learned", "Learned from past invoices"))]).set_index(["Moment", "Goal signal"])
    return note, rules, model


def donations_table(path: str | Path) -> pd.DataFrame:
    s = _load(path)
    names = {"rules": "Velocity rules", "forest5": "Isolation Forest (holds 5%)",
             "both5": "Rules + Isolation Forest 5%", "both10": "Rules + Isolation Forest 10%"}
    return pd.DataFrame([{"Filter": n, "Card-testing attempts held": f"{s[k]['bot_held']:.0%}",
                          "Honest donations held": f"{s[k]['honest_held']:.2%} ({s[k]['honest_held_n']:.0f} of {s[k]['n_honest']:,.0f})",
                          "Held in viral rushes": f"{s[k]['viral_held']:.0%}",
                          "Attacks stopped within 5 attempts": f"{s[k]['attacks_stopped_within_5']:.0%}"}
                         for k, n in names.items()]).set_index("Filter")


def photos_table(path: str | Path) -> pd.DataFrame:
    s = _load(path)["results"]
    names = {"phash": "Perceptual hash", "embed": "MobileNetV3 embedding", "either": "Either"}
    rows = []
    for k, n in names.items():
        if k in s:
            rows.append({"Method": n, "Altered copies detected": f"{s[k]['recall_all']:.0%}",
                         "False alarms": f"{s[k]['false_alarm_rate_test']:.1%}",
                         **{f"{a}": f"{v:.0%}" for a, v in s[k]["recall_by_alteration"].items()}})
    return pd.DataFrame(rows).set_index("Method")
