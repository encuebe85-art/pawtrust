"""Build notebooks/pawtrust_kaggle.ipynb, the public notebook that runs PawTrust end to end on Kaggle.

Every code cell is plain Python (no shell magics), so the same cells also run as a script
for testing: python scripts/build_notebook.py --script /tmp/nb.py && python /tmp/nb.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("markdown", text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", text.strip("\n")))


md("""
# PawTrust: a trust layer for medical fundraising on PetFinder.my

**PetFinder.my - AI Fur Good.** PawTrust is an add-on for PetFinder.my that scores the trust of medical
fundraising campaigns for rescued animals. It checks the photos and the budget when a campaign is
created, reviews it again during and after the campaign, and reconciles the donations against the
clinic's invoices. **It never holds money**: payments go to the clinic or to a verified account.

This notebook runs every part of the project from scratch on the competition data:

1. A simulator that builds 3,000 fundraising cases on **real animals** from PetFinder.my Adoption and seeds
   180 frauds of eight types (6%). The `label_*` columns are the answer key and are never used as signals.
2. The chosen scoring model: a **fair** logistic regression (no account age, no facts about the animal) that
   gives plain-language reasons to the moderator.
3. Week-5 additions: clinic collusion and overdiagnosis, three review moments, a frozen payout account,
   a goal estimator learned from past invoices, and a filter for card-testing donations.
4. The photo detector on real Pawpularity photos.

**Honest limit.** No public dataset of fundraising fraud exists, so the frauds are simulated. Every rate
below is measured on simulated fraud and is reported over several seeds as a mean and a [min-max] range.
Source code: https://github.com/encuebe85-art/pawtrust (MIT).
""")

code("""
import os, sys, subprocess, json
from pathlib import Path

REPO_URL = "https://github.com/encuebe85-art/pawtrust.git"
ON_KAGGLE = Path("/kaggle/input").is_dir()
# On Kaggle the code goes to /kaggle/temp, which is not kept as output; only the metrics are kept
WORK = Path("/kaggle/temp/pawtrust") if ON_KAGGLE else Path(os.environ.get("PAWTRUST_WORK", "pawtrust_nb")).resolve()
WORK.parent.mkdir(parents=True, exist_ok=True)
if ON_KAGGLE and WORK.is_dir():
    os.chdir(WORK.parent)                                     # step out before deleting the old copy
    subprocess.run(["rm", "-rf", str(WORK)], check=True)     # always run the latest code from GitHub
if not WORK.is_dir():
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(WORK)], check=True)
os.chdir(WORK)
sys.path.insert(0, str(WORK / "src"))
try:
    import imagehash  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "imagehash"], check=True)
try:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
except FileNotFoundError:
    commit = "unknown"
print("PawTrust commit:", commit or "local copy")
""")

code("""
import pandas as pd
from pawtrust import kaggle as pk

pd.set_option("display.max_colwidth", 120)
INPUT_ROOT = Path(os.environ.get("PAWTRUST_INPUT", "/kaggle/input"))
inputs = pk.find_inputs(INPUT_ROOT) if INPUT_ROOT.is_dir() else {"adoption_csv": None, "pawpularity_photos": None}
CONFIG = pk.write_config("config/config.yaml", inputs["adoption_csv"], "config/kaggle.yaml")
SEEDS = int(os.environ.get("PAWTRUST_SEEDS", 3))     # 5 in the repository results; 3 keeps this notebook short
OUT = Path("/kaggle/working/results_kaggle") if ON_KAGGLE else WORK / "results_kaggle"   # the notebook's only output
print("Adoption data:", inputs["adoption_csv"] or "NOT FOUND - add the PetFinder.my Adoption Prediction data")
print("Pawpularity photos:", inputs["pawpularity_photos"] or "not found - the photo section will be skipped")


def run(module, *args):
    cmd = [sys.executable, "-m", module, *map(str, args)]
    env = {**os.environ, "PYTHONPATH": str(WORK / "src")}
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-3000:], res.stderr[-3000:])
        raise RuntimeError(f"{module} failed")
    print("\\n".join(l for l in res.stdout.splitlines() if l.startswith("seed")))
""")

md("""
## 1. The simulated cases

Each case is a real Adoption animal with a simulated campaign: rescuer, clinic, treatment, goal, case file,
donations and closing proofs. Frauds are seeded on top. Below: one simulated dataset in numbers.
""")

code("""
import yaml
from pawtrust.sim.simulate import simulate

cfg = yaml.safe_load(Path(CONFIG).read_text())
tables = simulate(cfg, Path(CONFIG).resolve().parent.parent)
c, d = tables["cases"], tables["donations"]
print("Real Adoption animals:", bool(tables["_meta"]["used_real_adoption_data"].iat[0]))
print(f"Cases: {len(c):,} | frauds: {int(c['label_is_fraud'].sum())} | rescuers: {c['rescuer_id'].nunique():,} | "
      f"clinics: {c['clinic_id'].nunique()} | donation attempts: {len(d):,} (card testing: {int(d['label_is_bot'].sum()):,})")
display(c["label_fraud_type"].map(lambda t: pk.TYPE_NAMES.get(t, "Honest")).value_counts().rename("cases").to_frame())
""")

md("""
## 2. The scoring model (day 7)

Four models on the same grouped folds (no rescuer appears in both training and test). **PR-AUC** is the
average precision as the moderator works down the list ranked by risk; chance is 0.06 (the fraud rate).
**Fraud caught** is the share of frauds found by reviewing the riskiest 5% of cases (150 of 3,000).

The chosen model leaves out account age and facts about the animal. It gives up some PR-AUC, but it stops
punishing honest newcomers: a model that uses account age flags many honest new rescuers.
""")

code("""
run("pawtrust.models.final", "--config", CONFIG, "--seeds", SEEDS, "--out", OUT / "final")
display(pk.model_table(OUT / "final" / "metrics.json"))
display(pk.by_type_table(OUT / "final" / "metrics.json"))
""")

md("What the moderator sees for the riskiest cases: a trust score and the reasons behind it.")

code("""
display(pk.explanations(OUT / "final" / "metrics.json"))
""")

md("""
## 3. Clinic collusion and overdiagnosis

When a rescuer and a clinic act together, every case looks perfect on its own; the pattern only shows across
the pair's cases, as in vendor analytics in an audit. Overdiagnosis declares a severe treatment for a minor
problem, so the goal looks normal. Both are measured with and without the new signals, and as separate
controls that run on every case.
""")

code("""
run("pawtrust.models.week5", "--config", CONFIG, "--seeds", SEEDS, "--out", OUT / "week5")
main5, controls5 = pk.week5_table(OUT / "week5" / "metrics.json")
display(main5)
display(controls5)
""")

md("""
## 4. Three review moments and a frozen payout account

Each case is scored before it is published (day 0), at the first review (day 7) and at the closing date the
rescuer committed to, each time with only what is known then. A campaign paused at day 0 loses nothing.
The payout account cannot change while a campaign is live without a verification.
""")

code("""
run("pawtrust.models.moments", "--config", CONFIG, "--seeds", SEEDS, "--out", OUT / "moments")
mom, note, freeze = pk.moments_tables(OUT / "moments" / "metrics.json")
display(mom)
print(note)
display(freeze)
""")

md("""
## 5. Goal estimator

PetFinder.my has no clinic price lists. The estimator starts from published price ranges and learns from the
invoices already received: a P10-P50-P90 range per treatment, species and clinic, refitted every month with
no look-ahead. It is compared with the clinic price list the simulator knows, which does not exist in real life.
""")

code("""
run("pawtrust.models.goal", "--config", CONFIG, "--seeds", SEEDS, "--out", OUT / "goal")
gnote, grules, gmodel = pk.goal_tables(OUT / "goal" / "metrics.json")
print(gnote)
display(grules)
display(gmodel)
""")

md("""
## 6. Card-testing filter

Someone with stolen card numbers makes many small donations to find which cards work. The filter checks every
attempt before charging, using only earlier attempts. A held attempt is not refused: the donor gets an extra
check (3-D Secure or a CAPTCHA). Honest donors are also declined sometimes, also give RM1-5, and viral
campaigns bring real rushes of donors, so the test is not easy.
""")

code("""
run("pawtrust.models.donation_filter", "--config", CONFIG, "--seeds", SEEDS, "--out", OUT / "donations")
display(pk.donations_table(OUT / "donations" / "metrics.json"))
""")

md("""
## 7. Recycled photos (real Pawpularity photos)

A fraudster reuses another animal's photo, often altered. Each altered copy is searched against a gallery of
3,000 real photos with a perceptual hash and a MobileNetV3 embedding; the alarm threshold allows at most 1%
false alarms on photos that were never in the gallery.
""")

code("""
if inputs["pawpularity_photos"]:
    run("pawtrust.photos.evaluate", "--photos", inputs["pawpularity_photos"], "--method", "both", "--out", OUT / "photos")
    display(pk.photos_table(OUT / "photos" / "metrics.json"))
else:
    print("Pawpularity photos not attached: skipped.")
""")

md("""
## What this shows, and what it does not

- Most fraud leaves a trace in the case file before any donation arrives: day 0 is where to stop it.
- Some frauds are better stopped by a control in the process than by a prediction: the frozen payout account,
  the hold for a missing X-ray, the rescuer-clinic pair alert, the goal rule and the velocity rules.
- The chosen model is fair to honest newcomers by design.
- **Limits:** the frauds are simulated on real animals; the rates are not a forecast for PetFinder.my. The next
  step is a pilot with PetFinder.my moderators on real campaigns.
""")


def notebook() -> dict:
    cells = []
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def script() -> str:
    head = "try:\n    display\nexcept NameError:\n    display = print\n\n"
    return head + "\n\n".join(src for kind, src in CELLS if kind == "code") + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="notebooks/pawtrust_kaggle.ipynb")
    ap.add_argument("--script", help="also write the code cells as one script, for testing")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out)
    if args.script:
        Path(args.script).write_text(script(), encoding="utf-8")
        print("wrote", args.script)


if __name__ == "__main__":
    main()
