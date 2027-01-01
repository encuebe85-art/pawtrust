# PawTrust

Verifiable trust for animal-rescue fundraising. A submission to the Kaggle
hackathon **PetFinder.my – AI Fur Good**.

PawTrust scores each medical-case campaign, checks its photos and its budget,
and reconciles donations against the clinic's invoice. It never holds money:
donations go straight to the treating clinic whenever one is identified.

## Status: week 4 – final trust score

`src/pawtrust/sim/simulate.py` generates 18 months of medical-case campaigns on
top of real animals from the Adoption Prediction data, with four fraud types:
recycled photo, inflated goal, mid-campaign account change, no closing
documents, NGO impersonation (a new account copying a shelter's name) and
sophisticated fraud (an established rescuer whose case looks honest except for
one signal). Card-testing bots are labelled separately, per donation.

## Week 1 – baseline trust score

`src/pawtrust/models/baseline.py` scores each case at the moderator's first
review (day 7) with a moderator checklist and a logistic regression, using only
what is known by then (`src/pawtrust/features.py`). Validation: 5-fold CV
grouped by rescuer, plus a temporal holdout (train on the first 12 months, test
on the last 6). Metrics: PR-AUC and the share of fraud caught when a moderator
reviews only the riskiest 5% of cases. Results go to `results/baseline/`.

## Week 3 – recycled-photo detector

`src/pawtrust/photos/` tests two ways to recognise a reused photo on the real
Pawpularity photos: a perceptual hash (pHash, cheap, runs in the browser) and a
visual embedding (MobileNetV3-Small pretrained on ImageNet). Each gallery photo
is altered nine ways (crops, mirror, colour filter, heavy JPEG, downscale, text,
rotation and a combination); the threshold is set so that at most 1% of new
photos are flagged, and that rate is measured on a separate half. It also lists
near-identical photos already repeated inside Pawpularity.

```bash
PYTHONPATH=src python -m pawtrust.photos.evaluate --method phash
pip install -r requirements-photos.txt          # once, for the embedding
PYTHONPATH=src python -m pawtrust.photos.evaluate --method both
PYTHONPATH=src python -m pawtrust.photos.dedupe --source both   # repeated photos in the real data
PYTHONPATH=src python -m pawtrust.photos.corroborate             # check each pair against its two listings
PYTHONPATH=src python -m pawtrust.photos.review_sample --n 25    # random audit sample for review by hand
```

## Week 4 – final trust score and fairness

`src/pawtrust/models/final.py` compares, on the same rescuer-grouped folds and
over several seeds, the checklist, the logistic regression, LightGBM, and a
logistic regression without account-age signals or facts about the animal. It also measures how often
honest rescuers land in the reviewed top 5%, split into new accounts (under 90
days) and established ones, and individual rescuers and shelters. The chosen model is the logistic regression without
account age or animal facts (species, age, severity, which have no link to fraud): LightGBM did not beat it, and the full model flagged honest
newcomers far more often. Each high-risk case gets plain reasons that state its
own values.

```bash
PYTHONPATH=src python -m pawtrust.models.final --seeds 5 --out results/final
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./scripts/download_data.sh            # needs ~/.kaggle/access_token (Kaggle API token)
PYTHONPATH=src python -m pawtrust.sim.simulate --config config/config.yaml
PYTHONPATH=src python -m pawtrust.sim.simulate --fraud-rate 0.02 --out data/sim_rate02
PYTHONPATH=src python -m pawtrust.models.baseline --sim data/sim --out results/baseline
PYTHONPATH=src python -m pawtrust.models.sensitivity --seeds 5 --out results/sensitivity
PYTHONPATH=src python -m pytest -q
```

Output goes to `data/sim/`: `rescuers.csv`, `clinics.csv`, `cases.csv`,
`donations.csv`, `closing_docs.csv` and `manifest.json` (seed, config hash,
row counts, fraud mix). Without the Kaggle file the simulator falls back to a
synthetic stand-in with the same shape and prints a warning.

## Data rules

- Kaggle competition data is downloaded by script and never committed
  (`data/` is in `.gitignore`).
- No data is read from the live PetFinder.my site.
- Every assumption is in `config/config.yaml`, with its source or the word
  "assumption".

## Columns that must not become features

`label_*` columns are the ground truth. Columns known only after a campaign ends
(`closed`, `closed_ts`, `n_followups`, `surplus_*`, and everything in
`closing_docs.csv`) may be used only with an as-of date: a model scoring a case
on day *t* sees only what existed on day *t*. `rescuer_prior_cases` and
`rescuer_prior_closed` are already computed as of each case's creation.

## License

Code: MIT. Writeup: CC BY 4.0. © 2026 Enrique Cuevas Beltrán
(cuevasauditorai.studio).

## API

A FastAPI service answers what the three screens need: the moderator queue, one campaign's trust
score with its reasons and triggered controls, a new campaign scored before it is published, the
usual cost range of a treatment, a donation check before the card is charged, and a payout account
change request (frozen while the campaign is live). The demo world is synthetic: no Kaggle data is served.

```bash
PYTHONPATH=src uvicorn pawtrust.api:app --port 8000
# screens: http://127.0.0.1:8000/   API documentation: http://127.0.0.1:8000/docs
```

Three screens, served by the same API:

- **Rescuer**: start a campaign; see the usual cost for the treatment while typing the goal, and exactly
  what to add if something is missing. The photo is checked on upload against the photos of other
  campaigns (perceptual hash, plus the MobileNetV3 embedding when torch is installed), with the thresholds
  calibrated on real photos when `results/photos/metrics.json` exists. The reasons behind the risk score stay with moderators, so the
  screen does not teach anyone how to game it.
- **Donor**: published campaigns with what was verified (paid to the clinic, vet diagnosis, original
  photo, goal within the usual cost...), stated as facts, never as accusations; each donation goes through
  the donation check, and a button simulates a card-testing script to show it being challenged.
- **Moderator**: the queue ranked by risk, before publishing and at day 7, with the reasons, the controls
  triggered and the goal against its usual range; approve, request information or reject.
