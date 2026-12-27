"""PawTrust medical-case campaign simulator (minimal version, week 1).

Generates 18 months of activity on top of real animals from the Kaggle
"PetFinder.my Adoption Prediction" data: rescuers, clinics, medical cases,
donations and closing documents, with legitimate and fraudulent cases labelled.

Everything medical and financial is simulated. Every assumption lives in
config/config.yaml. The same seed and config always give the same output.

Usage:
    python -m pawtrust.sim.simulate --config config/config.yaml
    python -m pawtrust.sim.simulate --fraud-rate 0.02 --out data/sim_rate02
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# State codes used in the Adoption data (StateLabels.csv)
STATE_NAMES = {
    41336: "Johor", 41325: "Kedah", 41367: "Kelantan", 41401: "Kuala Lumpur",
    41415: "Labuan", 41324: "Melaka", 41332: "Negeri Sembilan", 41335: "Pahang",
    41330: "Perak", 41380: "Perlis", 41327: "Pulau Pinang", 41345: "Sabah",
    41342: "Sarawak", 41326: "Selangor", 41361: "Terengganu",
}

LABEL_COLUMNS = ["label_is_fraud", "label_fraud_type", "label_photo_origin", "label_rescuer_is_new_fraud_account",
                 "label_sophisticated_signal", "label_collusion_scheme", "label_true_severity"]

# Synthetic shelter names: real Malaysian shelters are never named in the simulation
_NAME_A = ["Paws", "Second Chance", "Happy Tails", "Kind Hearts", "Furry Friends", "Whiskers", "Hope", "Safe Haven",
           "Little Paws", "Gentle Paws", "Bright Eyes", "Wagging Tails", "Purrfect", "Rainbow", "Stray Love"]
_NAME_B = ["Shelter", "Rescue", "Sanctuary", "Animal Home", "Pet Haven", "Society"]


def shelter_names(n: int, rng: np.random.Generator) -> list[str]:
    names, seen = [], set()
    for i in range(n):
        base = f"{_NAME_A[rng.integers(len(_NAME_A))]} {_NAME_B[rng.integers(len(_NAME_B))]}"
        name = base
        for place in ["KL", "Penang", "Johor", "Ipoh", "Klang", "Melaka", "Kuantan", "Seremban", "Petaling"]:
            if name not in seen:
                break
            name = f"{base} {place}"
        if name in seen:
            name = f"{base} {i}"
        seen.add(name)
        names.append(name)
    return names


def impersonate(name: str, rng: np.random.Generator) -> str:
    """A look-alike of a shelter name: a typo, an added word or a swapped word."""
    k = rng.integers(4)
    if k == 0:                                   # doubled letter
        i = int(rng.integers(1, len(name) - 1))
        return name[:i] + name[i] + name[i:]
    if k == 1:
        return name + [" Official", " Malaysia", " KL", " Fund"][rng.integers(4)]
    if k == 2:
        last = name.split()[-1]
        alt = {"Shelter": "Rescue", "Rescue": "Shelter", "Sanctuary": "Shelter"}.get(last, "Rescue")
        return name[: -len(last)] + alt
    return name.replace(" ", "", 1)              # words run together


@dataclass
class Sim:
    cfg: dict
    rng: np.random.Generator
    start: pd.Timestamp
    end: pd.Timestamp


# ---------------------------------------------------------------- animals
def load_animals(cfg: dict, rng: np.random.Generator, base_dir: Path) -> tuple[pd.DataFrame, bool]:
    """Real Adoption profiles if present, else a stand-in with the same shape (for tests only)."""
    path = base_dir / cfg["paths"]["adoption_csv"]
    if path.exists():
        cols = ["PetID", "Type", "Name", "Age", "Gender", "Health", "State", "RescuerID", "PhotoAmt", "Description"]
        df = pd.read_csv(path, usecols=cols)
        return df, True
    return _standin_animals(rng), False


def _standin_animals(rng: np.random.Generator, n: int = 14993) -> pd.DataFrame:
    """Synthetic stand-in matching the measured shape of Adoption (16 Dec 2026 exploration).

    Used only when the Kaggle file is absent, so the code and tests run anywhere.
    """
    states = np.array([41326, 41401, 41327, 41336, 41330, 41332, 41324, 41335, 41345, 41361, 41325, 41342, 41367, 41380, 41415])
    p = np.array([0.58, 0.26, 0.06, 0.03, 0.02, 0.015, 0.01, 0.006, 0.005, 0.004, 0.004, 0.003, 0.002, 0.0005, 0.0005])
    p = p / p.sum()
    # Rescuer sizes: heavy tail, ~2/3 with one profile
    sizes, total = [], 0
    while total < n:
        s = 1 if rng.random() < 0.676 else int(min(459, rng.pareto(1.1) * 2 + 2))
        sizes.append(s)
        total += s
    rescuer = np.repeat([f"R{i:05d}" for i in range(len(sizes))], sizes)[:n]
    health = rng.choice([1, 2, 3], size=n, p=[1 - 515 / n, 481 / n, 34 / n])
    return pd.DataFrame({
        "PetID": [f"P{i:06d}" for i in range(n)],
        "Type": rng.choice([1, 2], size=n, p=[0.54, 0.46]),
        "Name": [f"Pet{i}" for i in range(n)],
        "Age": rng.integers(1, 60, size=n),
        "Gender": rng.choice([1, 2, 3], size=n),
        "Health": health,
        "State": rng.choice(states, size=n, p=p),
        "RescuerID": rescuer,
        "PhotoAmt": np.where(rng.random(n) < 341 / n, 0, rng.integers(1, 8, size=n)),
        "Description": np.where(rng.random(n) < 0.05, "",
                                [f"Rescued pet number {i}, friendly and healthy, looking for a home." for i in range(n)]),
    })


# ---------------------------------------------------------------- rescuers and clinics
def build_rescuers(sim: Sim, animals: pd.DataFrame) -> pd.DataFrame:
    c = sim.cfg["rescuers"]
    g = animals.groupby("RescuerID").agg(n_profiles=("PetID", "size"), state=("State", lambda s: s.mode().iat[0])).reset_index()
    g = g.rename(columns={"RescuerID": "rescuer_id"})
    g["rescuer_type"] = np.where(g["n_profiles"] >= c["shelter_min_profiles"], "shelter", "individual")
    rng = sim.rng
    verified_p = g["rescuer_type"].map(c["verified_share"]).to_numpy()
    g["verified"] = rng.random(len(g)) < verified_p
    # Account age at the start of the period, lognormal as in v0: many individuals are recent
    med = g["rescuer_type"].map(lambda t: c["account_age_months"][t]["median"]).to_numpy(dtype=float)
    sig = g["rescuer_type"].map(lambda t: c["account_age_months"][t]["sigma"]).to_numpy(dtype=float)
    days = np.round(rng.lognormal(np.log(med), sig) * 30.4).astype(int)
    g["account_created"] = sim.start - pd.to_timedelta(days, unit="D")
    g["is_new_fraud_account"] = False
    shelters = g["rescuer_type"] == "shelter"
    g["display_name"] = [f"rescuer_{rid[:6]}" for rid in g["rescuer_id"]]
    g.loc[shelters, "display_name"] = shelter_names(int(shelters.sum()), rng)
    return g


def new_fraud_rescuer(sim: Sim, idx: int, state: int, created: pd.Timestamp, display_name: str | None = None) -> dict:
    days_before = int(sim.rng.integers(0, 90))
    rid = f"NEW{idx:05d}"
    return {
        "rescuer_id": rid, "n_profiles": 0, "state": state, "rescuer_type": "individual",
        "verified": bool(sim.rng.random() < 0.15),
        "account_created": created - pd.Timedelta(days=days_before), "is_new_fraud_account": True,
        "display_name": display_name or f"rescuer_{rid.lower()}",
    }


def build_clinics(sim: Sim, case_states: pd.Series) -> pd.DataFrame:
    c = sim.cfg["clinics"]
    rows, k = [], 0
    # Most cases first; ties keep the order in which states first appear. Spelled out because
    # pandas versions break value_counts ties differently, which would change every clinic id.
    first_seen = list(pd.unique(case_states))
    n_by_state = case_states.value_counts().to_dict()
    for state, n_cases in sorted(((st, n_by_state[st]) for st in first_seen), key=lambda x: -x[1]):
        n_clinics = c["per_state_base"] + int(n_cases // 100)
        for _ in range(n_clinics):
            pi = float(np.clip(sim.rng.lognormal(0, c["price_index_sigma"]), *c["price_index_clip"]))
            rows.append({"clinic_id": f"C{k:04d}", "clinic_name": f"Klinik Veterinar {k:04d}",
                         "state": int(state), "price_index": round(pi, 3)})
            k += 1
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- cases
def pick_case_animals(sim: Sim, animals: pd.DataFrame) -> pd.DataFrame:
    n = sim.cfg["cases"]["n_cases"]
    injured = animals[animals["Health"].isin([2, 3])]
    healthy = animals[~animals["Health"].isin([2, 3])]
    if len(injured) >= n:
        chosen = injured.sample(n, random_state=sim.rng.integers(1 << 31))
    else:
        extra = healthy.sample(n - len(injured), random_state=sim.rng.integers(1 << 31))
        chosen = pd.concat([injured, extra])
    chosen = chosen.sample(frac=1, random_state=sim.rng.integers(1 << 31)).reset_index(drop=True)
    sev_share = sim.cfg["cases"]["simulated_condition_severe_share"]
    worsened = sim.cfg["cases"].get("minor_anchor_worsened_share", 0.0)
    u = sim.rng.random(len(chosen))
    severity = np.where(chosen["Health"] == 3, "severe",
                np.where(chosen["Health"] == 2, np.where(u < worsened, "severe", "minor"),
                np.where(u < sev_share, "severe", "minor")))
    chosen["severity"] = severity
    chosen["is_real_injury_anchor"] = chosen["Health"].isin([2, 3])
    return chosen


def assign_fraud(sim: Sim, n: int) -> np.ndarray:
    f = sim.cfg["fraud"]
    types = [t for t, v in f["types"].items() if v["enabled"] and v["weight"] > 0]
    w = np.array([f["types"][t]["weight"] for t in types], dtype=float)
    w /= w.sum()
    n_fraud = int(round(n * f["base_rate"]))          # exact count, as in v0
    idx = sim.rng.choice(n, size=n_fraud, replace=False)
    out = np.array([""] * n, dtype=object)
    out[idx] = sim.rng.choice(types, size=n_fraud, p=w)
    return out


def pick_treatment(treatments: pd.DataFrame, severity: str, species: str, rng: np.random.Generator) -> pd.Series:
    """Weighted pick within the severity, never a cat-only treatment for a dog or the reverse."""
    opts = treatments[(treatments["severity"] == severity)
                      & (treatments["species"].isna() | (treatments["species"] == species))]
    w = opts["weight"].to_numpy(dtype=float)
    return opts.iloc[rng.choice(len(opts), p=w / w.sum())]


def collusion_pairs(sim: Sim, fraud_type: np.ndarray, states: np.ndarray, clinics: pd.DataFrame) -> dict[int, int]:
    """Group the collusion cases of each state into rescuer-clinic pairs.

    Returns case index -> pair number. Each pair repeats its scheme over several cases,
    which is what makes it visible at the clinic level and invisible case by case.
    """
    conf = sim.cfg["fraud"]["types"].get("clinic_collusion", {})
    idx = np.where(fraud_type == "clinic_collusion")[0]
    lo, hi = conf.get("cases_per_pair", [4, 10])
    pair_of, k = {}, 0
    for state in np.unique(states[idx]):
        members = [int(i) for i in idx[states[idx] == state]]
        sim.rng.shuffle(members)
        while members:
            size = int(sim.rng.integers(lo, hi + 1))
            for i in members[:size]:
                pair_of[i] = k
            members = members[size:]
            k += 1
    return pair_of


def direct_to_clinic_share(cfg: dict, goal: float) -> float:
    for tier in cfg["payment"]["direct_to_clinic_by_goal"]:
        if tier["max_goal_rm"] is None or goal < tier["max_goal_rm"]:
            return tier["share"]
    return cfg["payment"]["direct_to_clinic_by_goal"][-1]["share"]


def simulate(cfg: dict, base_dir: Path = Path(".")) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(cfg["seed"])
    start = pd.Timestamp(cfg["period"]["start"])
    sim = Sim(cfg, rng, start, start + pd.DateOffset(months=cfg["period"]["months"]))

    animals, real = load_animals(cfg, rng, base_dir)
    rescuers = build_rescuers(sim, animals)
    case_animals = pick_case_animals(sim, animals)
    clinics = build_clinics(sim, case_animals["State"])
    fraud_type = assign_fraud(sim, len(case_animals))

    cc, dc, cl, fr = cfg["cases"], cfg["donations"], cfg["closing"], cfg["fraud"]
    treatments = pd.DataFrame(cfg["treatments"])
    if "species" not in treatments:
        treatments["species"] = None
    span_days = (sim.end - sim.start).days
    resc_by_id = rescuers.set_index("rescuer_id")
    # Impersonators copy the names of large, verified shelters
    big = rescuers[(rescuers["rescuer_type"] == "shelter") & rescuers["verified"]]
    shelter_pool = big.nlargest(30, "n_profiles")["display_name"].tolist() or ["Paws Shelter"]
    new_rescuers: list[dict] = []
    noise_share = rng.uniform(*cl["honest_noise_share"])
    # Week 5: colluding rescuer-clinic pairs, and the usual clinic of each honest rescuer
    pair_of = collusion_pairs(sim, fraud_type, case_animals["State"].to_numpy(), clinics)
    pairs: dict[int, dict] = {}
    colluding_clinics: set[str] = set()
    usual_clinic: dict[str, str] = {}
    loyalty = cfg["clinics"].get("honest_loyalty", 0.0)
    col_cfg = fr["types"].get("clinic_collusion", {})
    sev_ev = cc.get("severity_evidence", {})

    case_rows, donation_rows, doc_rows = [], [], []
    photo_owner: list[tuple[str, str, pd.Timestamp]] = []   # (photo_id, rescuer_id, created)
    device_counter = dc["n_devices_pool"]

    order = rng.permutation(len(case_animals))   # which animal gets the pos-th creation date
    created_days = np.sort(rng.integers(0, span_days - 60, size=len(case_animals)))

    for pos, i in enumerate(order):
        a = case_animals.iloc[i]
        ftype = fraud_type[i]
        is_fraud = ftype != ""
        case_id = f"K{pos:05d}"
        created = sim.start + pd.Timedelta(days=int(created_days[pos]), hours=int(rng.integers(7, 23)))
        duration = int(rng.integers(cc["campaign_days"][0], cc["campaign_days"][1] + 1))
        camp_end = created + pd.Timedelta(days=duration)
        state = int(a["State"])

        # Sophisticated fraud looks honest in everything except one signal
        soph = ftype == "sophisticated"
        signal = str(rng.choice(fr["types"]["sophisticated"]["single_signal"])) if soph else ""
        collusion, overdiag = ftype == "clinic_collusion", ftype == "overdiagnosis"
        # Both week-5 schemes look like honest cases in the file and in how donors respond
        looks_legit = (not is_fraud) or soph or collusion or overdiag
        scheme = ""

        # Rescuer: impersonators always open a fresh account; sophisticated fraud never does;
        # the other types come from fresh accounts with probability new_account_share
        state_clinics = clinics[clinics["state"] == state]
        pair = None
        if collusion:
            pk = pair_of[i]
            if pk not in pairs:                    # the pair is formed at its first case
                free = state_clinics[~state_clinics["clinic_id"].isin(colluding_clinics)]
                cl_row = (free if len(free) else state_clinics).iloc[int(rng.integers(len(free) if len(free) else len(state_clinics)))]
                colluding_clinics.add(cl_row["clinic_id"])
                if rng.random() < col_cfg.get("new_account_share", 0.3):
                    r = new_fraud_rescuer(sim, len(new_rescuers), state, created)
                    new_rescuers.append(r)
                    rinfo = (r["rescuer_id"], r["verified"], "individual", True)
                else:
                    local = rescuers[rescuers["state"] == state]
                    rr = local.iloc[int(rng.integers(len(local)))]
                    rinfo = (rr["rescuer_id"], bool(rr["verified"]), rr["rescuer_type"], False)
                pairs[pk] = {"clinic": cl_row, "rescuer": rinfo}
            pair = pairs[pk]
            rescuer_id, verified, r_type, new_acct = pair["rescuer"]
        elif ftype == "ngo_impersonation" or (is_fraud and not soph and not overdiag
                                            and rng.random() < fr.get("new_account_share", 0.6)):
            fake = impersonate(str(rng.choice(shelter_pool)), rng) if ftype == "ngo_impersonation" else None
            r = new_fraud_rescuer(sim, len(new_rescuers), state, created, fake)
            new_rescuers.append(r)
            rescuer_id, verified, r_type, new_acct = r["rescuer_id"], r["verified"], "individual", True
        else:
            rescuer_id = a["RescuerID"]
            rr = resc_by_id.loc[rescuer_id]
            verified, r_type, new_acct = bool(rr["verified"]), rr["rescuer_type"], False

        # Clinic: the colluding one, the rescuer's usual vet, or any clinic in the state
        if pair is not None:
            clinic = pair["clinic"]
        elif rescuer_id in usual_clinic and rng.random() < loyalty:
            clinic = clinics.set_index("clinic_id").loc[usual_clinic[rescuer_id]].copy()
            clinic["clinic_id"] = usual_clinic[rescuer_id]
            state = int(clinic["state"])
        else:
            clinic = state_clinics.iloc[rng.integers(len(state_clinics))]
        usual_clinic.setdefault(rescuer_id, clinic["clinic_id"])

        # Treatment and cost. Upcoding declares a severe treatment for a minor problem;
        # a phantom collusion case declares a severe treatment that is never given.
        species = "dog" if a["Type"] == 1 else "cat"
        true_severity = a["severity"]
        if collusion:
            scheme = "phantom_treatment" if rng.random() < col_cfg.get("phantom_treatment_share", 0.4) else "inflated_invoice"
        if overdiag or scheme == "phantom_treatment":
            true_severity = "minor"
            tr = pick_treatment(treatments, "severe", species, rng)
            real_tr = pick_treatment(treatments, "minor", species, rng)
        else:
            tr = real_tr = pick_treatment(treatments, true_severity, species, rng)
        desc = a["Description"] if isinstance(a["Description"], str) else ""
        cost = round(float(rng.uniform(*tr["range_rm"]) * clinic["price_index"]), 2)   # cost of the declared treatment
        if overdiag:
            true_cost = round(float(rng.uniform(*real_tr["range_rm"]) * clinic["price_index"]), 2)
        elif scheme == "phantom_treatment":
            true_cost = 0.0                         # nothing is done; the clinic bills anyway
        else:
            true_cost = cost
        if collusion:
            # The clinic bills above its own price list; the goal is set to match that bill
            goal = cost * rng.uniform(*col_cfg.get("invoice_markup", [1.3, 1.7]))
        elif ftype == "inflated_goal":
            goal = cost * rng.uniform(*fr["types"]["inflated_goal"]["goal_multiplier"])
        elif signal == "inflated_goal":           # mild inflation, close to an honest margin
            goal = cost * rng.uniform(*fr["types"]["sophisticated"]["goal_multiplier"])
        else:
            goal = cost * (1 + rng.uniform(*cc["honest_margin"]))
        goal = float(max(cc["goal_rounding_rm"], round(goal / cc["goal_rounding_rm"]) * cc["goal_rounding_rm"]))

        # Payment destination at creation
        # Three observable destinations; a fraudster's account looks like anyone else's personal account
        if collusion and rng.random() < 0.9:
            dest = "clinic"                        # paying the clinic is what makes collusion look safe
        elif overdiag:
            dest = "rescuer_verified_account" if verified else "personal_account"   # the money must reach the rescuer
        elif signal == "personal_account" or (
                is_fraud and not soph and not collusion and ftype != "account_change"
                and rng.random() < fr["personal_account_share"]):
            dest = "personal_account"
        elif rng.random() < direct_to_clinic_share(cfg, goal):
            dest = "clinic"
        else:
            dest = "rescuer_verified_account" if verified else "personal_account"
        payout_changed, payout_change_day, new_dest = False, None, None
        if ftype == "account_change":
            payout_changed = True
            payout_change_day = int(rng.integers(2, max(3, duration - 2)))
            new_dest = "personal_account"
        elif (not is_fraud) and rng.random() < cfg["payment"].get("honest_change_share", 0.0):
            # Honest change: a closed bank account, or the clinic asks to be paid elsewhere
            payout_changed = True
            payout_change_day = int(rng.integers(2, max(3, duration - 2)))
            new_dest = "clinic" if dest == "clinic" or rng.random() < 0.5 else (
                "rescuer_verified_account" if verified else "personal_account")

        # Photo: own new photo, or a photo reused from another rescuer's earlier case
        photo_origin = "own"
        photo_id = f"PH{pos:05d}"
        if ftype == "recycled_photo" or signal == "recycled_photo":
            others = [p for p in photo_owner if p[1] != rescuer_id and p[2] < created]
            if others and (soph or rng.random() < 0.7):
                photo_id = others[rng.integers(len(others))][0]
                photo_origin = "other_case"
            else:
                photo_id = f"EXT{pos:05d}"
                photo_origin = "external_altered"   # Pawpularity photo altered; matched in week 3
        photo_owner.append((photo_id, rescuer_id, created))
        has_photo = bool(a["PhotoAmt"] > 0) or photo_origin != "own"   # only photo fraud needs a photo

        # Case file elements available at creation
        def p(legit: float, fraud: float) -> bool:
            return bool(rng.random() < (legit if looks_legit else fraud))
        diag_fraud = {"recycled_photo": 0.60, "inflated_goal": 0.80, "account_change": 0.85, "no_closing_docs": 0.50}.get(ftype, 0.9)
        # Imaging or vet notes that support a severe treatment (always true for a minor one)
        ev_p = sev_ev.get("legit", 1.0) if not is_fraud else sev_ev.get(ftype, sev_ev.get("other_fraud", 1.0))
        if soph:
            ev_p = sev_ev.get("legit", 1.0)
        el = {
            "el_photo": has_photo,
            "el_identity_match": p(0.97, 0.70 if ftype == "recycled_photo" else 0.85),
            "el_testimony": len(desc.strip()) >= cc.get("testimony_min_chars", 30),
            "el_vet_diagnosis": p(0.92, diag_fraud),
            "el_treatment_quote": p(0.90, 0.70),
            "el_safe_destination": dest in ("clinic", "rescuer_verified_account"),
        }
        severity_evidence = True if tr["severity"] == "minor" else bool(rng.random() < ev_p)

        # Donations
        funded = rng.uniform(*(dc["funded_share_legit"] if looks_legit else dc["funded_share_fraud"]))
        target = goal * funded
        raised, k = 0.0, 0
        mu = np.log(dc["median_rm"])
        viral = rng.random() < dc.get("viral_case_share", 0.0)
        viral_left = int(rng.integers(*dc.get("viral_burst_size", [20, 80]))) if viral else 0
        viral_start = float(rng.uniform(0.5, min(5.0, duration - 1))) if viral else 0.0
        while raised < target and k < 2000:
            if rng.random() < dc.get("honest_small_share", 0.0):
                amt = float(rng.integers(1, 6))        # RM1-5 from an e-wallet
            else:
                amt = float(np.clip(round(rng.lognormal(mu, dc["sigma_log"]), 0), 5, 5000))
            in_rush = viral_left > 0
            if in_rush:                               # a rush of real donors after the campaign is shared
                t = viral_start + rng.uniform(0, dc.get("viral_burst_hours", 2) / 24)
                viral_left -= 1
            else:
                t = min(rng.exponential(dc["decay_days"]), duration - 0.01)
            ts = created + pd.Timedelta(days=float(t))
            device_counter_choice = int(rng.integers(dc["n_devices_pool"]))
            to_dest = dest
            if payout_changed and t >= payout_change_day:
                to_dest = new_dest
            donation_rows.append({
                "donation_id": f"D{len(donation_rows):07d}", "case_id": case_id, "ts": ts,
                "amount_rm": amt, "device_id": f"DV{device_counter_choice:06d}",
                "network_id": f"N{int(rng.integers(dc['n_devices_pool'] // 4)):05d}",
                "paid_to": to_dest, "label_is_bot": False, "label_viral_rush": in_rush,
                "status": "declined" if rng.random() < dc.get("honest_decline_rate", 0.0) else "approved",
            })
            if donation_rows[-1]["status"] == "approved":
                raised += amt
            k += 1
        raised = round(raised, 2)

        # Card-testing bursts, independent of case fraud
        if rng.random() < dc["bot_attack_case_share"]:
            burst_start = created + pd.Timedelta(days=float(rng.uniform(0, duration)))
            # Device and network ids look like everyone else's: nothing in the id gives a tester away
            n_dev = int(rng.integers(dc["bot_devices"][0], dc["bot_devices"][1] + 1))
            devices = [f"DV{int(rng.integers(dc['n_devices_pool'])):06d}" for _ in range(n_dev)]
            device_counter += n_dev
            net = f"N{int(rng.integers(dc['n_devices_pool'] // 4)):05d}"
            hours = float(rng.uniform(*dc.get("bot_burst_hours", [1, 1])))
            for _ in range(int(rng.integers(*dc["bot_burst_size"]))):
                donation_rows.append({
                    "donation_id": f"D{len(donation_rows):07d}", "case_id": case_id,
                    "ts": burst_start + pd.Timedelta(seconds=float(rng.uniform(0, 3600 * hours))),
                    "amount_rm": float(rng.integers(dc["bot_amount_rm"][0], dc["bot_amount_rm"][1] + 1)),
                    "device_id": devices[int(rng.integers(len(devices)))], "network_id": net,
                    "paid_to": dest, "status": "declined" if rng.random() < dc["bot_decline_rate"] else "approved",
                    "label_is_bot": True, "label_viral_rush": False,
                })

        # Closing: four proofs, follow-ups, final invoice
        commitment = int(rng.integers(cl["commitment_days"][0], cl["commitment_days"][1] + 1))
        proofs = ["after_photos", "outcome_evidence", "clinic_invoice", "payment_proof"]
        noisy = (not is_fraud) and rng.random() < noise_share
        if is_fraud:
            # As in v0: some frauds still close with all four proofs, which keeps detection hard
            close_p = 0.0 if signal == "no_closing" else fr["close_prob"][ftype]
            if rng.random() < close_p:
                present = {d: True for d in proofs}
            else:
                present = {d: bool(rng.random() < fr["partial_proof_share"]) for d in proofs}
                if all(present.values()):
                    present[proofs[int(rng.integers(4))]] = False
        else:
            present = {d: True for d in proofs}
            if noisy and rng.random() < 0.5:
                present[proofs[int(rng.integers(4))]] = False
        delay = rng.exponential(cl["close_delay_days_mean"])
        if noisy and all(present.values()):
            delay = commitment + rng.uniform(3, 30)        # closes late
        close_ts = camp_end + pd.Timedelta(days=float(delay))
        closed = all(present.values())
        if collusion:
            invoice_amount = raised                # the bill always matches what was raised
        elif overdiag and closed:
            invoice_amount = cost                  # a forged invoice for the declared treatment
        elif (not is_fraud) and dest == "clinic" and rng.random() < cl.get("clinic_invoices_received_share", 0.0):
            invoice_amount = raised                # honest look-alike: the clinic bills the money it received
        else:
            invoice_amount = round(true_cost if overdiag else cost, 2)
        stops_updates = ftype == "no_closing_docs" or signal == "no_closing"
        n_followups = 0 if stops_updates else int(rng.poisson(2.5 if looks_legit else 0.8))
        name_on_invoice_match = not (ftype == "recycled_photo" and rng.random() < 0.5)
        for d in proofs:
            if present[d]:
                doc_rows.append({
                    "case_id": case_id, "doc_type": d,
                    "doc_ts": close_ts - pd.Timedelta(days=float(rng.uniform(0, 3))),
                    "amount_rm": invoice_amount if d in ("clinic_invoice", "payment_proof") else None,
                    "clinic_id": clinic["clinic_id"] if d in ("clinic_invoice", "payment_proof", "outcome_evidence") else None,
                    "patient_name_matches": name_on_invoice_match if d == "clinic_invoice" else None,
                })
        surplus = round(raised - invoice_amount, 2) if present["clinic_invoice"] else None
        # Surplus declared to the general fund: most honest rescuers do, few fraudsters do.
        # Probabilistic on purpose, so this column is a signal and not a copy of the label.
        declare_p = fr.get("surplus_declared_share", {"legit": 0.9, "fraud": 0.1})["fraud" if (is_fraud and not (soph and signal != "inflated_goal")) else "legit"]
        surplus_to_general_fund = surplus is not None and surplus > 0 and bool(rng.random() < declare_p)

        case_rows.append({
            "case_id": case_id, "created_ts": created, "campaign_end_ts": camp_end,
            "rescuer_id": rescuer_id, "rescuer_type": r_type, "rescuer_verified": verified,
            "pet_id": a["PetID"], "species": species, "pet_name": a["Name"] if isinstance(a["Name"], str) else "",
            "age_months": int(a["Age"]), "state": state, "state_name": STATE_NAMES.get(state, str(state)),
            "is_real_injury_anchor": bool(a["is_real_injury_anchor"]), "severity": tr["severity"],
            "treatment": tr["name"], "treatment_low_rm": tr["range_rm"][0], "treatment_high_rm": tr["range_rm"][1],
            "clinic_id": clinic["clinic_id"], "clinic_price_index": clinic["price_index"],
            "true_cost_rm": true_cost, "goal_rm": goal, "raised_rm": raised,
            "profile_health": int(a["Health"]), "treatment_severity": tr["severity"],
            "el_severity_evidence": severity_evidence,
            "invoice_rm": invoice_amount if present["clinic_invoice"] else None,
            "payout_initial": dest, "payout_changed": payout_changed, "payout_change_day": payout_change_day,
            "payout_new_dest": new_dest,
            "photo_id": photo_id, "testimony_text": desc, **el,
            "commitment_days": commitment, "n_followups": n_followups,
            "closed": closed, "closed_ts": close_ts if closed else pd.NaT,
            "surplus_rm": surplus, "surplus_to_general_fund": surplus_to_general_fund,
            "label_is_fraud": is_fraud, "label_fraud_type": ftype or "none",
            "label_photo_origin": photo_origin, "label_rescuer_is_new_fraud_account": new_acct,
            "label_sophisticated_signal": signal or "none",
            "label_collusion_scheme": scheme or "none", "label_true_severity": true_severity,
        })

    cases = pd.DataFrame(case_rows)
    cases = add_rescuer_history_as_of(cases)
    # Account age is measured back from each rescuer's first case, so honest rescuers who
    # joined recently also exist across the whole period (not only at its start).
    first_case = cases.groupby("rescuer_id")["created_ts"].min()
    honest = rescuers["rescuer_id"].isin(first_case.index)
    rc = cfg["rescuers"]["account_age_months"]
    med = rescuers.loc[honest, "rescuer_type"].map(lambda t: rc[t]["median"]).to_numpy(dtype=float)
    sig = rescuers.loc[honest, "rescuer_type"].map(lambda t: rc[t]["sigma"]).to_numpy(dtype=float)
    days = np.round(rng.lognormal(np.log(med), sig) * 30.4).astype(int)
    rescuers.loc[honest, "account_created"] = (
        rescuers.loc[honest, "rescuer_id"].map(first_case).to_numpy() - pd.to_timedelta(days, unit="D"))
    if new_rescuers:
        rescuers = pd.concat([rescuers, pd.DataFrame(new_rescuers)], ignore_index=True)
    rescuers["state_name"] = rescuers["state"].map(STATE_NAMES)
    clinics["label_is_colluding"] = clinics["clinic_id"].isin(colluding_clinics)

    return {
        "rescuers": rescuers, "clinics": clinics, "cases": cases,
        "donations": pd.DataFrame(donation_rows), "closing_docs": pd.DataFrame(doc_rows),
        "_meta": pd.DataFrame([{"used_real_adoption_data": real, "honest_noise_share": noise_share}]),
    }


def add_rescuer_history_as_of(cases: pd.DataFrame) -> pd.DataFrame:
    """Prior cases and prior closed cases of the same rescuer, known at each case's creation.

    Only cases closed before the new case was created count as closed: no look-ahead.
    """
    cases = cases.sort_values("created_ts").reset_index(drop=True)
    prior_n, prior_closed = [], []
    for rid, grp in cases.groupby("rescuer_id", sort=False):
        created = grp["created_ts"].to_numpy()
        closed_ts = grp["closed_ts"].to_numpy()
        for j in range(len(grp)):
            before = created[:j]
            prior_n.append((grp.index[j], len(before)))
            cts = closed_ts[:j]
            prior_closed.append((grp.index[j], int(np.sum(~pd.isna(cts) & (cts < created[j])))))
    cases.loc[[i for i, _ in prior_n], "rescuer_prior_cases"] = [v for _, v in prior_n]
    cases.loc[[i for i, _ in prior_closed], "rescuer_prior_closed"] = [v for _, v in prior_closed]
    cases[["rescuer_prior_cases", "rescuer_prior_closed"]] = cases[["rescuer_prior_cases", "rescuer_prior_closed"]].astype(int)
    cases["el_rescuer_history"] = cases["rescuer_prior_closed"] > 0
    return cases


# ---------------------------------------------------------------- output
def write_outputs(tables: dict[str, pd.DataFrame], cfg: dict, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        if not name.startswith("_"):
            df.to_csv(out_dir / f"{name}.csv", index=False)
    cases = tables["cases"]
    cfg_hash = hashlib.sha256(yaml.safe_dump(cfg, sort_keys=True).encode()).hexdigest()[:12]
    manifest = {
        "seed": cfg["seed"], "config_sha256_12": cfg_hash,
        "used_real_adoption_data": bool(tables["_meta"]["used_real_adoption_data"].iat[0]),
        "honest_noise_share": round(float(tables["_meta"]["honest_noise_share"].iat[0]), 4),
        "rows": {k: int(len(v)) for k, v in tables.items() if not k.startswith("_")},
        "fraud_rate": round(float(cases["label_is_fraud"].mean()), 4),
        "fraud_types": cases["label_fraud_type"].value_counts().to_dict(),
        "real_injury_anchors": int(cases["is_real_injury_anchor"].sum()),
        "label_columns": LABEL_COLUMNS + ["label_is_bot (donations)"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (out_dir / "summary.txt").write_text(summary_es(tables, cfg, manifest), encoding="utf-8")
    return manifest


def summary_es(tables: dict[str, pd.DataFrame], cfg: dict, manifest: dict) -> str:
    """Readable summary in Spanish (from v0)."""
    c, d, r = tables["cases"], tables["donations"], tables["rescuers"]
    legit, fraud = c[~c["label_is_fraud"]], c[c["label_is_fraud"]]
    used = r[r["rescuer_id"].isin(c["rescuer_id"])]
    real_d = d[~d["label_is_bot"]]
    start = pd.Timestamp(cfg["period"]["start"])
    end = start + pd.DateOffset(months=cfg["period"]["months"])
    lines = [
        "PawTrust - resumen de la simulacion",
        f"Semilla: {cfg['seed']}  |  configuracion: {manifest['config_sha256_12']}  |  datos reales de Adoption: {'si' if manifest['used_real_adoption_data'] else 'NO (sustituto)'}",
        f"Periodo: {start.date()} a {end.date()}", "",
        f"Rescatistas con casos: {len(used):,} (refugios: {(used['rescuer_type'] == 'shelter').sum():,}; cuentas nuevas de fraude: {int(used['is_new_fraud_account'].sum()):,})",
        f"Clinicas: {len(tables['clinics']):,}",
        f"Casos: {len(c):,}  (lesiones reales: {int(c['is_real_injury_anchor'].sum()):,})",
        f"Fraudes: {len(fraud):,} ({len(fraud) / len(c):.1%})",
        fraud["label_fraud_type"].value_counts().to_string(), "",
        f"Donaciones reales: {len(real_d):,}  |  total RM {real_d['amount_rm'].sum():,.0f}  |  mediana RM {real_d['amount_rm'].median():.0f}",
        f"Donaciones de bots: {int(d['label_is_bot'].sum()):,} en {d.loc[d['label_is_bot'], 'case_id'].nunique():,} casos",
        f"Pago directo a clinica: {(c['payout_initial'] == 'clinic').mean():.1%}", "",
        "Casos cerrados con los 4 comprobantes:",
        f"  legitimos: {legit['closed'].mean():.1%}",
        f"  fraudulentos: {fraud['closed'].mean():.1%}", "",
        "Meta mediana por tratamiento (RM):",
        c.groupby("treatment")["goal_rm"].median().round(0).to_string(),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="PawTrust medical-case simulator")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--out", default=None, help="output folder (default: paths.output_dir)")
    ap.add_argument("--fraud-rate", type=float, default=None, help="override fraud.base_rate")
    ap.add_argument("--n-cases", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text())
    if args.fraud_rate is not None:
        cfg["fraud"]["base_rate"] = args.fraud_rate
    if args.n_cases is not None:
        cfg["cases"]["n_cases"] = args.n_cases
    if args.seed is not None:
        cfg["seed"] = args.seed
    base_dir = cfg_path.resolve().parent.parent
    tables = simulate(cfg, base_dir)
    out = Path(args.out) if args.out else base_dir / cfg["paths"]["output_dir"]
    manifest = write_outputs(tables, cfg, out)
    if not manifest["used_real_adoption_data"]:
        print("WARNING: Adoption train.csv not found; used a synthetic stand-in. Run scripts/download_data.sh.")
    print(json.dumps(manifest, indent=2, default=str))


if __name__ == "__main__":
    main()
