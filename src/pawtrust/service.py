"""PawTrust service: everything the API answers, without any web code.

It holds a world of campaigns (by default a synthetic demo world, so nothing from Kaggle is
served), fits the chosen fair logistic model for day 0 and day 7, and answers:

  - the moderator queue, riskiest first
  - one campaign: trust score, the reasons behind it, and the controls it triggers
  - a new campaign file, scored before it is published (day 0)
  - a donation attempt, before the card is charged (velocity rules)
  - a payout account change request (frozen while the campaign is live)
  - the usual cost range of a treatment at a clinic (goal estimator)

Signals are computed with the same code as the measured models (pawtrust.features), so the
service behaves exactly like the numbers in the reports. The goal signal uses the estimator
learned from past invoices, not a clinic price list: that is what exists in real life.
"""
from __future__ import annotations

import base64
import copy
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from pawtrust.features import ELEMENTS, build_features
from pawtrust.goal_estimator import add_goal_features, estimate_goal_range
from pawtrust.models.final import FAIR_CATEGORICAL, FAIR_NUMERIC, REASON, reason_text
from pawtrust.models.goal import swap
from pawtrust.models.moments import AT_DAY0, fair_model
from pawtrust.sim.simulate import simulate

PHOTO_FALLBACK = {"phash": 10.0, "embed": 0.90}   # used only when no calibrated thresholds exist
TOP_SHARE = 0.05
GOAL_RULE = 1.5                    # goal above 1.5 x P90 of the learned range
PAIR_ALERT = 0.4                   # 40%+ of a pair's invoices equal exactly what was raised
VELOCITY = {"dev_1h": 3, "dev_declines_24h": 2, "net_1h": 10}
MOMENTS = {"day0": (0, AT_DAY0), "day7": (7, FAIR_NUMERIC)}
REASON.update({"goal_vs_est_p90": "goal compared with the top of the usual cost range",
               "goal_vs_est_p50": "goal compared with the typical cost", "goal_range_learned": "cost range learned from invoices"})
TREATMENT_NAMES = {
    "minor_wound_care": "Minor wound care", "diagnostics_blood_xray": "Diagnostics (blood test, X-ray)",
    "dog_spay_neuter": "Dog spay/neuter", "cat_spay_neuter": "Cat spay/neuter",
    "infectious_disease_5_7d": "Infectious disease (5-7 days in hospital)", "soft_tissue_surgery": "Soft-tissue surgery",
    "fracture_plate_screws": "Fracture surgery (plate and screws)", "amputation_3_5d": "Amputation (3-5 days in hospital)",
}


PET_NAMES = ["Mochi", "Milo", "Luna", "Oreo", "Kopi", "Bella", "Tiger", "Comot", "Lucky", "Nala", "Boba", "Simba",
             "Putih", "Max", "Coco", "Kiki", "Bobby", "Manja", "Rocky", "Snowy", "Ginger", "Teh Tarik", "Bruno", "Lily",
             "Chomel", "Leo", "Daisy", "Oyen", "Sushi", "Pepper", "Belang", "Toby", "Mimi", "Hachi", "Kuro", "Bubu"]


def display_pet_name(name: str) -> str:
    """Synthetic demo animals are called Pet123: give them an ordinary pet name on screen."""
    if isinstance(name, str) and name.startswith("Pet") and name[3:].isdigit():
        return PET_NAMES[int(name[3:]) % len(PET_NAMES)]
    return name


def _reassuring(feature: str, v, row: pd.Series) -> str | None:
    """The favourable side of a signal that lowered the risk, or None when it has no plain reading."""
    texts = {
        "goal_vs_est_p90": lambda: "goal within the usual cost range" if v <= 1 else None,
        "goal_vs_est_p50": lambda: "goal close to the typical cost" if v <= 1.2 else None,
        "photo_seen_other_rescuer": lambda: "photo not seen in other campaigns" if v == 0 else None,
        "el_safe_destination": lambda: "donations go to the clinic or a verified account" if v == 1 else None,
        "case_file_completeness": lambda: f"case file {v:.0%} complete" if v >= 0.8 else None,
        "name_lookalike_shelter": lambda: "name does not imitate a shelter" if v < 0.6 else None,
        "rescuer_prior_closed": lambda: f"{int(v)} earlier campaigns closed with full proof" if v > 0 else None,
        "rescuer_verified": lambda: "rescuer's identity verified" if v == 1 else None,
        "el_identity_match": lambda: "animal matches the clinic's records" if v == 1 else None,
        "el_vet_diagnosis": lambda: "vet diagnosis provided" if v == 1 else None,
        "el_treatment_quote": lambda: "treatment quote provided" if v == 1 else None,
        "el_testimony": lambda: "rescuer statement provided" if v == 1 else None,
        "el_severity_evidence": lambda: "X-ray or vet notes support the treatment" if v == 1 else None,
        "payout_initial": lambda: "donations paid straight to the clinic" if v == "clinic" else None,
        "rescuer_type": lambda: "registered shelter" if v == "shelter" else None,
        "pair_invoice_equals_raised": lambda: "this clinic's invoices to this rescuer vary normally"
                                              if v < 0.2 and row.get("pair_prior_closed", 0) > 0 else None,
        "payout_changed_by_asof": lambda: "payout account unchanged" if v == 0 else None,
    }
    return texts[feature]() if feature in texts else None


def _goal_reason(feature: str, value: float) -> str:
    if feature == "goal_vs_est_p90":
        return f"goal is {value:.1f} times the top of the usual cost range"
    if feature == "goal_vs_est_p50":
        return f"goal is {value:.1f} times the typical cost"
    if feature == "log_goal_rm":
        return f"goal of RM{np.expm1(value):,.0f}"
    if feature in ("pair_prior_closed", "clinic_prior_closed", "rescuer_prior_cases"):
        n = int(value)
        return {"pair_prior_closed": "no earlier closed campaign of this rescuer at this clinic" if n == 0
                else f"{n} earlier closed campaigns of this rescuer at this clinic",
                "clinic_prior_closed": "no earlier closed campaign at this clinic" if n == 0
                else f"{n} earlier closed campaigns at this clinic",
                "rescuer_prior_cases": "first campaign by this rescuer" if n == 0
                else f"{n} earlier campaigns by this rescuer"}[feature]
    return reason_text(feature, value)


@dataclass
class Moment:
    days: int
    numeric: list[str]
    model: object
    features: pd.DataFrame
    risk: np.ndarray
    sorted_risk: np.ndarray
    review_cut: float


class PawTrustService:
    def __init__(self, config_path: str | Path = "config/config.yaml", seed: int | None = None, synthetic: bool = True):
        cfg_path = Path(config_path)
        cfg = yaml.safe_load(cfg_path.read_text())
        if seed is not None:
            cfg["seed"] = seed
        if synthetic:                       # demo world: never serve Kaggle data
            cfg = copy.deepcopy(cfg)
            cfg["paths"]["adoption_csv"] = "does/not/exist.csv"
        self.cfg, self.base_dir, self.seed = cfg, cfg_path.resolve().parent.parent, int(cfg["seed"])
        self.tables = simulate(cfg, self.base_dir)
        self.tables.pop("_meta", None)
        c = self.tables["cases"]
        self.now = (c["created_ts"].max() + pd.Timedelta(days=1)).floor("D")
        self.treatment_ranges = (c.groupby("treatment")[["treatment_low_rm", "treatment_high_rm"]].first()
                                 .astype(float).to_dict("index"))
        self.treatment_severity = c.groupby("treatment")["treatment_severity"].first().to_dict()
        self.payout_requests: dict[str, dict] = {}
        self.submitted: dict[str, dict] = {}       # campaigns scored through the API in this session
        self.decisions: dict[str, dict] = {}       # moderator decisions in this session
        self.live_attempts: list[dict] = []        # donation attempts received in this session
        self._started = pd.Timestamp.now()
        self.photos: dict[str, dict] = {}         # photos uploaded in this session
        self.photo_thresholds, self.photo_threshold_source = self._photo_thresholds()
        self._embedder = None
        self.moments = {k: self._fit(days, numeric) for k, (days, numeric) in MOMENTS.items()}
        self._goal_cache = estimate_goal_range(self.tables, asof_days=0).set_index("case_id")

    # ------------------------------------------------------------ model
    def _features(self, tables: dict, days: int) -> pd.DataFrame:
        return add_goal_features(build_features(tables, asof_days=days), tables, asof_days=days)

    def _fit(self, days: int, numeric: list[str]) -> Moment:
        cols = swap(numeric)
        f = self._features(self.tables, days)
        model = fair_model(self.seed, cols).fit(f, f["label_is_fraud"].astype(int))
        risk = model.predict_proba(f)[:, 1]
        cut = float(np.quantile(risk, 1 - TOP_SHARE))
        return Moment(days, cols, model, f.set_index("case_id"), risk, np.sort(risk), cut)

    def _trust(self, m: Moment, risk: float) -> int:
        pct = np.searchsorted(m.sorted_risk, risk, side="right") / len(m.sorted_risk)
        return int(round(100 * (1 - pct)))

    def _contributions(self, m: Moment, row: pd.DataFrame) -> pd.Series:
        pre, clf = m.model.named_steps["pre"], m.model.named_steps["clf"]
        xt = pre.transform(row)
        xt = xt.toarray() if hasattr(xt, "toarray") else xt
        names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
        orig = [n if n in m.numeric else next(c for c in FAIR_CATEGORICAL if n.startswith(c + "_")) for n in names]
        return pd.Series(xt[0] * clf.coef_[0], index=orig).groupby(level=0, sort=False).sum()

    # ------------------------------------------------------------ controls
    def _controls(self, row: pd.Series, case: pd.Series, goal_p90: float) -> list[dict]:
        out = []
        if case["goal_rm"] > GOAL_RULE * goal_p90:
            out.append({"control": "goal_above_range", "action": "hold",
                        "message": f"Goal RM{case['goal_rm']:,.0f} is above {GOAL_RULE} x the usual top (RM{goal_p90:,.0f}): ask for an itemised quote."})
        if case["treatment_severity"] == "severe" and not bool(case["el_severity_evidence"]):
            out.append({"control": "imaging_missing", "action": "hold",
                        "message": "Severe treatment with no X-ray or vet notes: hold until they are uploaded."})
        if row["profile_minor_declared_severe"] == 1:
            out.append({"control": "profile_minor_injury", "action": "review",
                        "message": "The animal's profile says minor injury, but a severe treatment is declared."})
        if row["pair_invoice_equals_raised"] >= PAIR_ALERT:
            out.append({"control": "rescuer_clinic_pair", "action": "review",
                        "message": "Many of this clinic's invoices to this rescuer equal exactly what was raised."})
        if row["photo_seen_other_rescuer"] == 1:
            out.append({"control": "photo_reused", "action": "review",
                        "message": "This photo was already used by another rescuer."})
        if row["el_safe_destination"] == 0:
            out.append({"control": "personal_account", "action": "suggest",
                        "message": "Donations go to a personal account: suggest paying the clinic directly."})
        return out

    def _checks(self, row: pd.Series, case: pd.Series, goal_p90: float) -> list[dict]:
        """What a donor sees: what was verified, stated as facts, never as accusations."""
        prior = int(row.get("rescuer_prior_closed", 0))
        items = [
            ("Paid straight to the clinic" if case["payout_initial"] == "clinic" else
             "Paid to the rescuer's verified account" if case["payout_initial"] == "rescuer_verified_account" else
             "Paid to the rescuer's personal account", case["payout_initial"] in ("clinic", "rescuer_verified_account")),
            ("Vet diagnosis on file", bool(case["el_vet_diagnosis"])),
            ("Treatment quote from the clinic", bool(case["el_treatment_quote"])),
            ("Animal matches the clinic's records", bool(case["el_identity_match"])),
            ("Photo is original (not used in other campaigns)", row["photo_seen_other_rescuer"] == 0),
            ("Goal within the usual cost for this treatment", case["goal_rm"] <= goal_p90),
            ("Rescuer's identity verified", bool(case["rescuer_verified"])),
            (f"Rescuer closed {prior} earlier campaign{'s' if prior != 1 else ''} with full proof" if prior
             else "First campaign by this rescuer", prior > 0),
        ]
        if case["treatment_severity"] == "severe":
            items.insert(2, ("X-ray or vet notes for the treatment", bool(case["el_severity_evidence"])))
        return [{"label": label, "ok": bool(ok)} for label, ok in items]

    @staticmethod
    def _suggestion(trust: int, in_review: bool, controls: list[dict]) -> dict:
        """What the moderator could decide. A risk signal justifies asking for evidence, never concluding
        fraud: PawTrust never suggests rejecting, which needs evidence the moderator obtains."""
        holds = [c for c in controls if c["action"] == "hold"]
        flags = [c for c in controls if c["action"] == "review"]
        if holds:
            return {"decision": "request_info", "why": "A control holds the campaign until the rescuer provides what is missing.",
                    "ask_for": [c["message"] for c in holds], "ask_kind": "provide"}
        if flags:
            return {"decision": "request_info", "why": "A control flags something the rescuer can explain or correct.",
                    "ask_for": [c["message"] for c in flags], "ask_kind": "explain"}
        if in_review or trust < 30:
            return {"decision": "request_info", "why": "Low trust score with no single control to point at: "
                    "ask the rescuer about the main reasons listed.", "ask_for": [], "ask_kind": "explain"}
        return {"decision": "approve", "why": "Trust score is not low, no control was triggered and the goal is within reach of the usual cost."
                if trust < 60 else "High trust score and no control triggered.", "ask_for": [], "ask_kind": None}

    def _assess(self, moment: str, f_row: pd.DataFrame, case: pd.Series, goal_range: dict) -> dict:
        m = self.moments[moment]
        risk = float(m.model.predict_proba(f_row)[:, 1][0])
        contrib = self._contributions(m, f_row).sort_values(ascending=False)
        row = f_row.iloc[0]
        raising = [_goal_reason(c, row[c]) for c in contrib.index[:4] if contrib[c] > 0.05][:3]
        reassuring = [t for c in contrib.sort_values().index if contrib[c] < -0.05
                      for t in [_reassuring(c, row[c], row)] if t][:3]
        controls = self._controls(row, case, goal_range["p90"])
        holds = [c for c in controls if c["action"] == "hold"]
        in_review = risk >= m.review_cut
        status = ("hold" if holds else "review_before_publishing" if in_review else "publish") if moment == "day0" else \
                 ("review" if in_review or holds else "ok")
        trust = self._trust(m, risk)
        strong = [c for c in controls if c["action"] in ("hold", "review")]
        return {"case_id": case["case_id"], "moment": moment, "trust_score": trust,
                "minor_points_only": trust >= 60 and not strong and not in_review,
                "suggestion": self._suggestion(trust, in_review, controls),
                "risk": round(risk, 4), "status": status, "reasons_raising_risk": raising,
                "reassuring": reassuring, "controls": controls, "checks": self._checks(row, case, goal_range["p90"]),
                "goal": {"goal_rm": float(case["goal_rm"]), "usual_range_rm": goal_range}}

    # ------------------------------------------------------------ photos
    def _photo_thresholds(self) -> tuple[dict, str]:
        """Thresholds calibrated on real photos (at most 1% false alarms), if the photo evaluation was run."""
        path = self.base_dir / "results" / "photos" / "metrics.json"
        try:
            res = json.loads(path.read_text())["results"]
            return {"phash": float(res["phash"]["threshold"]), "embed": float(res["embed"]["threshold"])}, "calibrated on real photos"
        except Exception:
            return dict(PHOTO_FALLBACK), "default (photo evaluation not found)"

    def _embed(self, images: list) -> np.ndarray | None:
        """MobileNetV3 embeddings when torch is installed; otherwise the perceptual hash works alone."""
        if self._embedder is None:
            try:
                from pawtrust.photos.signatures import Embedder
                self._embedder = Embedder()
            except Exception:
                self._embedder = False
        return self._embedder(images) if self._embedder else None

    def check_photo(self, image_b64: str) -> dict:
        """Is this photo (or an edited copy: crop, mirror, filter, text) already used in another campaign?"""
        from PIL import Image, ImageOps
        from pawtrust.photos.signatures import cosine_max, hamming_min, phash_pair
        raw = base64.b64decode(image_b64.split(",", 1)[-1], validate=False)
        if len(raw) > 8_000_000:
            raise ValueError("photo larger than 8 MB")
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        img.thumbnail((640, 640))
        hashes = np.array(phash_pair(img), dtype=np.uint64)
        emb = self._embed([img, ImageOps.mirror(img)])
        match, method = None, None
        known = [(pid, p) for pid, p in self.photos.items()]
        if known:
            d, i = hamming_min(hashes[None, :], np.array([p["hash"] for _, p in known], dtype=np.uint64))
            if d[0] < self.photo_thresholds["phash"]:
                match, method = known[int(i[0])], f"perceptual hash ({int(d[0])} of 64 bits differ)"
            elif emb is not None and all(p["emb"] is not None for _, p in known):
                sim, j = cosine_max(emb[None, :, :], np.vstack([p["emb"] for _, p in known]))
                if sim[0] > self.photo_thresholds["embed"]:
                    match, method = known[int(j[0])], f"visual embedding (similarity {sim[0]:.2f})"
        pid = f"PHOTO{len(self.photos) + 1:04d}"
        self.photos[pid] = {"hash": hashes[0], "emb": None if emb is None else emb[0], "case_id": None,
                            "rescuer_id": None, "matches": match[0] if match else None}
        out = {"photo_id": pid, "methods": ["perceptual hash"] + (["visual embedding"] if emb is not None else []),
               "thresholds": self.photo_threshold_source, "match": None}
        if match:
            mp = match[1]
            out["match"] = {"photo_id": match[0], "case_id": mp["case_id"], "rescuer_id": mp["rescuer_id"], "method": method}
        return out

    # ------------------------------------------------------------ public API
    def case_ids(self) -> list[str]:
        return list(self.tables["cases"]["case_id"])

    def queue(self, moment: str = "day7", limit: int = 20) -> list[dict]:
        m = self.moments[moment]
        c = self.tables["cases"].set_index("case_id")
        order = np.argsort(-m.risk, kind="stable")[:limit]
        out = []
        for i in order:
            cid = m.features.index[i]
            out.append({"case_id": cid, "trust_score": self._trust(m, m.risk[i]), "pet_name": display_pet_name(c.at[cid, "pet_name"]),
                        "treatment": TREATMENT_NAMES.get(c.at[cid, "treatment"], c.at[cid, "treatment"]),
                        "goal_rm": float(c.at[cid, "goal_rm"]), "rescuer_id": c.at[cid, "rescuer_id"],
                        "decision": self.decisions.get(cid, {}).get("decision")})
        return out

    def public_campaigns(self, limit: int = 12) -> list[dict]:
        """Campaigns a donor can see: the ones that passed the day-0 review, newest first."""
        m = self.moments["day0"]
        c = self.tables["cases"].set_index("case_id")
        # Campaigns submitted in this session come first: published at once, or approved by a moderator
        out = []
        for cid, a in reversed(list(self.submitted.items())):
            d = self.decisions.get(cid, {}).get("decision")
            if (a["status"] == "publish" and d != "reject") or d == "approve":
                out.append({k: a[k] for k in ("case_id", "pet_name", "species", "treatment", "trust_score", "raised_rm")}
                           | {"goal_rm": a["goal"]["goal_rm"]})
        ok = [cid for cid, r in zip(m.features.index, m.risk) if r < m.review_cut]
        ok = sorted(ok, key=lambda cid: c.at[cid, "created_ts"], reverse=True)
        for cid in ok:
            if len(out) >= limit:
                break
            a = self.assess_case(cid, "day0")
            if a["status"] != "publish":
                continue
            out.append({k: a[k] for k in ("case_id", "pet_name", "species", "treatment", "trust_score", "raised_rm")}
                       | {"goal_rm": a["goal"]["goal_rm"]})
        return out[:limit]

    def decide(self, case_id: str, decision: str, note: str = "") -> dict:
        if case_id not in self.submitted and case_id not in set(self.tables["cases"]["case_id"]):
            raise KeyError(case_id)
        self.decisions[case_id] = {"case_id": case_id, "decision": decision, "note": note}
        return self.decisions[case_id]

    def assess_case(self, case_id: str, moment: str = "day7") -> dict:
        m = self.moments[moment]
        if case_id not in m.features.index:
            raise KeyError(case_id)
        case = self.tables["cases"].set_index("case_id").loc[case_id].copy()
        case["case_id"] = case_id
        f_row = m.features.loc[[case_id]].reset_index()
        est = self._goal_cache.loc[case_id]
        goal_range = {"p10": round(float(est["goal_p10"]), 0), "p50": round(float(est["goal_p50"]), 0),
                      "p90": round(float(est["goal_p90"]), 0), "learned": bool(est["goal_range_learned"])}
        out = self._assess(moment, f_row, case, goal_range)
        out.update({"pet_name": display_pet_name(case["pet_name"]), "species": case["species"], "rescuer_id": case["rescuer_id"],
                    "clinic_id": case["clinic_id"], "treatment": TREATMENT_NAMES.get(case["treatment"], case["treatment"]),
                    "raised_rm": float(case["raised_rm"]), "decision": self.decisions.get(case_id)})
        return out

    def goal_range(self, treatment: str, clinic_id: str, species: str = "dog") -> dict:
        if treatment not in self.treatment_ranges:
            raise KeyError(treatment)
        probe = self._new_case_tables({"treatment": treatment, "clinic_id": clinic_id, "species": species, "goal_rm": 1.0})
        est = estimate_goal_range(probe[0], asof_days=0, case_ids=[probe[1]]).set_index("case_id").loc[probe[1]]
        return {"treatment": TREATMENT_NAMES.get(treatment, treatment), "clinic_id": clinic_id,
                "p10": round(float(est["goal_p10"]), 0), "p50": round(float(est["goal_p50"]), 0),
                "p90": round(float(est["goal_p90"]), 0), "learned": bool(est["goal_range_learned"])}

    def _new_case_tables(self, p: dict) -> tuple[dict, str]:
        """The world plus one new campaign created now, with nothing donated yet."""
        t = {k: v.copy() for k, v in self.tables.items()}
        cases, resc, clinics = t["cases"], t["rescuers"], t["clinics"].set_index("clinic_id")
        if p["clinic_id"] not in clinics.index:
            raise KeyError(p["clinic_id"])
        treatment = p["treatment"]
        if treatment not in self.treatment_ranges:
            raise KeyError(treatment)
        rid = p.get("rescuer_id") or f"NEWR{len(self.submitted) + 1:04d}"   # each new submission is a new account
        if rid not in set(resc["rescuer_id"]):
            created = self.now - pd.Timedelta(days=int(p.get("account_age_days", 0)))
            resc = pd.concat([resc, pd.DataFrame([{
                "rescuer_id": rid, "n_profiles": 1, "state": clinics.at[p["clinic_id"], "state"],
                "rescuer_type": p.get("rescuer_type", "individual"), "verified": bool(p.get("rescuer_verified", False)),
                "account_created": created, "is_new_fraud_account": False,
                "display_name": p.get("display_name", f"rescuer_{rid}"), "state_name": ""}])], ignore_index=True)
            t["rescuers"] = resc
        r = resc.set_index("rescuer_id").loc[rid]
        mine = cases[cases["rescuer_id"] == rid]
        prior_closed = int((mine["closed"] & (mine["closed_ts"] < self.now)).sum())
        rng = self.treatment_ranges[treatment]
        cid = f"NEW{len(cases):05d}"
        payout = p.get("payout_initial", "clinic")
        row = {c: None for c in cases.columns}
        row.update({
            "case_id": cid, "created_ts": self.now, "campaign_end_ts": self.now + pd.Timedelta(days=30),
            "rescuer_id": rid, "rescuer_type": r["rescuer_type"], "rescuer_verified": bool(r["verified"]),
            "pet_id": cid, "species": p.get("species", "dog"), "pet_name": p.get("pet_name", "New pet"),
            "age_months": int(p.get("age_months", 12)), "state": int(clinics.at[p["clinic_id"], "state"]),
            "state_name": "", "is_real_injury_anchor": False, "severity": self.treatment_severity[treatment],
            "treatment": treatment, "treatment_low_rm": rng["treatment_low_rm"], "treatment_high_rm": rng["treatment_high_rm"],
            "clinic_id": p["clinic_id"], "clinic_price_index": float(clinics.at[p["clinic_id"], "price_index"]),
            "true_cost_rm": np.nan, "goal_rm": float(p["goal_rm"]), "raised_rm": 0.0,
            "profile_health": int(p.get("profile_health", 1)), "treatment_severity": self.treatment_severity[treatment],
            "el_severity_evidence": bool(p.get("severity_evidence", True)), "invoice_rm": np.nan,
            "payout_initial": payout, "payout_changed": False, "payout_change_day": np.nan, "payout_new_dest": None,
            "photo_id": p.get("photo_id") or f"PH_{cid}", "testimony_text": p.get("testimony_text", ""),
            "el_photo": bool(p.get("has_photo", True)), "el_identity_match": bool(p.get("identity_match", True)),
            "el_testimony": len(p.get("testimony_text", "")) >= self.cfg["cases"].get("testimony_min_chars", 30),
            "el_vet_diagnosis": bool(p.get("vet_diagnosis", True)), "el_treatment_quote": bool(p.get("treatment_quote", True)),
            "el_safe_destination": payout in ("clinic", "rescuer_verified_account"),
            "commitment_days": int(p.get("commitment_days", 21)), "n_followups": 0, "closed": False, "closed_ts": pd.NaT,
            "surplus_rm": np.nan, "surplus_to_general_fund": False, "label_is_fraud": False, "label_fraud_type": "unknown",
            "label_photo_origin": "own", "label_rescuer_is_new_fraud_account": False, "label_sophisticated_signal": "none",
            "label_collusion_scheme": "none", "label_true_severity": self.treatment_severity[treatment],
            "rescuer_prior_cases": int(len(mine)), "rescuer_prior_closed": prior_closed,
            "el_rescuer_history": prior_closed > 0,
        })
        new = pd.DataFrame([row]).astype({k: v for k, v in cases.dtypes.items() if k in ("created_ts", "campaign_end_ts", "closed_ts")})
        t["cases"] = pd.concat([cases, new], ignore_index=True)
        return t, cid

    def assess_new_case(self, payload: dict) -> dict:
        """Score a campaign file before it is published (day 0)."""
        t, cid = self._new_case_tables(payload)
        m = self.moments["day0"]
        f = add_goal_features(build_features(t, asof_days=0), t, asof_days=0, case_ids=[cid])
        f_row = f[f["case_id"] == cid].reset_index(drop=True)
        rid = t["cases"].set_index("case_id").at[cid, "rescuer_id"]
        photo = self.photos.get(payload.get("photo_id") or "")
        if photo is not None:
            other = self.photos.get(photo["matches"] or "")
            if other is not None and other["rescuer_id"] not in (None, rid):
                f_row["photo_seen_other_rescuer"] = 1
        est = estimate_goal_range(t, asof_days=0, case_ids=[cid]).set_index("case_id").loc[cid]
        goal_range = {"p10": round(float(est["goal_p10"]), 0), "p50": round(float(est["goal_p50"]), 0),
                      "p90": round(float(est["goal_p90"]), 0), "learned": bool(est["goal_range_learned"])}
        case = t["cases"].set_index("case_id").loc[cid].copy()
        case["case_id"] = cid
        out = self._assess("day0", f_row, case, goal_range)
        out["treatment"] = TREATMENT_NAMES.get(case["treatment"], case["treatment"])
        out.update({"pet_name": payload.get("pet_name") or "New pet", "species": case["species"], "raised_rm": 0.0,
                    "rescuer_id": case["rescuer_id"], "clinic_id": case["clinic_id"]})
        cid_public = f"SUB{len(self.submitted) + 1:04d}"
        out["case_id"] = cid_public
        if photo is not None:
            photo.update({"case_id": cid_public, "rescuer_id": rid})
        self.submitted[cid_public] = out
        return out

    def check_donation(self, case_id: str, device_id: str, network_id: str, amount_rm: float,
                       ts: pd.Timestamp | None = None) -> dict:
        """Velocity rules on one donation attempt, using only earlier attempts."""
        d = self.tables["donations"]
        if ts is None:                     # demo clock: the session's real time, starting at self.now
            ts = self.now + (pd.Timestamp.now() - self._started)
        ts = pd.Timestamp(ts)
        if self.live_attempts:
            d = pd.concat([d[["ts", "device_id", "network_id", "status"]], pd.DataFrame(self.live_attempts)], ignore_index=True)
        before = d[d["ts"] < ts]
        last_h, last_d = before[before["ts"] >= ts - pd.Timedelta(hours=1)], before[before["ts"] >= ts - pd.Timedelta(hours=24)]
        sig = {"dev_1h": int((last_h["device_id"] == device_id).sum()),
               "dev_declines_24h": int(((last_d["device_id"] == device_id) & (last_d["status"] == "declined")).sum()),
               "net_1h": int((last_h["network_id"] == network_id).sum())}
        hit = [k for k, lim in VELOCITY.items() if sig[k] >= lim]
        msg = {"dev_1h": "many attempts from this device in the last hour",
               "dev_declines_24h": "this device had declined cards in the last 24 hours",
               "net_1h": "many attempts from this network in the last hour"}
        self.live_attempts.append({"ts": ts, "device_id": device_id, "network_id": network_id,
                                   "status": "challenged" if hit else "approved"})
        if not hit and case_id in self.submitted:          # demo: a donation to a new campaign adds to what it raised
            self.submitted[case_id]["raised_rm"] = round(self.submitted[case_id]["raised_rm"] + float(amount_rm), 2)
        return {"case_id": case_id, "amount_rm": amount_rm, "decision": "challenge" if hit else "allow",
                "signals": sig, "reasons": [msg[k] for k in hit],
                "note": "A challenged donation is not refused: the donor completes 3-D Secure or a CAPTCHA."}

    def request_payout_change(self, case_id: str, new_destination: str) -> dict:
        """The payout account is frozen while the campaign is live: a change pauses donations until verified."""
        c = self.tables["cases"].set_index("case_id")
        if case_id in self.submitted:
            live = True                                   # just created: live by definition
        elif case_id in c.index:
            live = c.at[case_id, "campaign_end_ts"] > self.now
        else:
            raise KeyError(case_id)
        verify_days = self.cfg["payment"].get("freeze", {}).get("verification_days", 2)
        if not live:
            res = {"case_id": case_id, "status": "applied", "message": "The campaign has ended; the change applies to future payouts."}
        else:
            res = {"case_id": case_id, "status": "paused_pending_verification", "new_destination": new_destination,
                   "message": f"Donations are paused for up to {verify_days} days while a moderator verifies the new "
                              "account (owner's name and a bank statement). Donors are told the account changed."}
        self.payout_requests[case_id] = res
        return res
