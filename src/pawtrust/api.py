"""PawTrust HTTP API (FastAPI). A thin layer over pawtrust.service.

Run locally:
    PYTHONPATH=src uvicorn pawtrust.api:app --port 8000
then open http://127.0.0.1:8000/docs for the interactive documentation.

The demo world is synthetic (no Kaggle data is served). Every answer is in English, the
language of the product screens.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Literal

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pawtrust.service import TREATMENT_NAMES, PawTrustService

STATE: dict[str, PawTrustService] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    seed = os.environ.get("PAWTRUST_SEED")
    STATE["svc"] = PawTrustService(os.environ.get("PAWTRUST_CONFIG", "config/config.yaml"),
                                   seed=int(seed) if seed else None)
    yield
    STATE.clear()


app = FastAPI(title="PawTrust API", version="0.6.0", lifespan=lifespan,
              description="Trust scores for animal-rescue medical fundraising. PawTrust never holds money.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])
WEB = Path(__file__).resolve().parent / "web"
app.mount("/app", StaticFiles(directory=WEB, html=True), name="app")


def svc() -> PawTrustService:
    return STATE["svc"]


Moment = Literal["day0", "day7"]


class NewCampaign(BaseModel):
    """What a rescuer submits before the campaign is published."""
    treatment: str = Field(..., examples=["fracture_plate_screws"])
    clinic_id: str = Field(..., examples=["C0001"])
    goal_rm: float = Field(..., gt=0, examples=[4200])
    species: Literal["dog", "cat"] = "dog"
    pet_name: str = "New pet"
    age_months: int = Field(12, ge=0)
    profile_health: Literal[1, 2, 3] = Field(1, description="1 healthy, 2 minor injury, 3 serious injury (from the pet profile)")
    rescuer_id: str | None = Field(None, description="Existing rescuer id, or empty for a new account")
    rescuer_type: Literal["individual", "shelter"] = "individual"
    rescuer_verified: bool = False
    account_age_days: int = Field(0, ge=0)
    display_name: str | None = None
    payout_initial: Literal["clinic", "rescuer_verified_account", "personal_account"] = "clinic"
    photo_id: str | None = Field(None, description="Id of an already uploaded photo, if any")
    has_photo: bool = True
    identity_match: bool = True
    vet_diagnosis: bool = True
    treatment_quote: bool = True
    severity_evidence: bool = Field(True, description="X-ray or vet notes for a severe treatment")
    testimony_text: str = ""
    commitment_days: int = Field(21, ge=1, le=120)


class DonationAttempt(BaseModel):
    case_id: str
    device_id: str
    network_id: str
    amount_rm: float = Field(..., gt=0)


class PayoutChange(BaseModel):
    new_destination: Literal["clinic", "rescuer_verified_account", "personal_account"]


class PhotoUpload(BaseModel):
    image_base64: str = Field(..., description="The photo as base64 (a data: URL is fine)")


class Decision(BaseModel):
    decision: Literal["approve", "request_info", "reject"]
    note: str = ""


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/app/")


@app.get("/health")
def health() -> dict:
    s = svc()
    return {"status": "ok", "campaigns": len(s.case_ids()), "demo_clock": str(s.now.date()), "synthetic": True}


@app.get("/reference")
def reference() -> dict:
    """Treatments and clinics, for the screens' dropdowns."""
    s = svc()
    clinics = s.tables["clinics"][["clinic_id", "clinic_name", "state"]].to_dict("records")
    return {"treatments": [{"id": k, "name": TREATMENT_NAMES.get(k, k), **{kk: float(v) for kk, v in r.items()}}
                           for k, r in s.treatment_ranges.items()],
            "clinics": clinics}


@app.get("/queue")
def queue(moment: Moment = "day7", limit: int = Query(20, ge=1, le=200)) -> list[dict]:
    """The moderator queue, riskiest campaigns first."""
    return svc().queue(moment, limit)


@app.get("/cases/{case_id}")
def case(case_id: str, moment: Moment = "day7") -> dict:
    """Trust score, reasons and triggered controls for one campaign."""
    s = svc()
    if case_id in s.submitted:
        return s.submitted[case_id]
    try:
        return s.assess_case(case_id, moment)
    except KeyError:
        raise HTTPException(404, f"Unknown campaign {case_id}")


@app.post("/cases")
def new_case(body: NewCampaign) -> dict:
    """Score a campaign file before it is published (day 0)."""
    try:
        return svc().assess_new_case(body.model_dump())
    except KeyError as e:
        raise HTTPException(422, f"Unknown {e.args[0]}")


@app.get("/goal-range")
def goal_range(treatment: str, clinic_id: str, species: Literal["dog", "cat"] = "dog") -> dict:
    """Usual cost range (P10, P50, P90) of a treatment at a clinic, learned from past invoices."""
    try:
        return svc().goal_range(treatment, clinic_id, species)
    except KeyError as e:
        raise HTTPException(404, f"Unknown {e.args[0]}")


@app.post("/donations/check")
def donation_check(body: DonationAttempt) -> dict:
    """Velocity rules on a donation attempt, before the card is charged."""
    return svc().check_donation(body.case_id, body.device_id, body.network_id, body.amount_rm)


@app.post("/cases/{case_id}/payout-change")
def payout_change(case_id: str, body: PayoutChange) -> dict:
    """The payout account is frozen while a campaign is live: a change pauses donations until verified."""
    try:
        return svc().request_payout_change(case_id, body.new_destination)
    except KeyError:
        raise HTTPException(404, f"Unknown campaign {case_id}")


@app.get("/campaigns")
def campaigns(limit: int = Query(12, ge=1, le=50)) -> list[dict]:
    """Campaigns a donor can see: the ones that passed the review before publishing."""
    return svc().public_campaigns(limit)


@app.post("/cases/{case_id}/decision")
def decision(case_id: str, body: Decision) -> dict:
    """The moderator's decision on a campaign in the queue."""
    try:
        return svc().decide(case_id, body.decision, body.note)
    except KeyError:
        raise HTTPException(404, f"Unknown campaign {case_id}")


@app.post("/photos/check")
def photo_check(body: PhotoUpload) -> dict:
    """Is this photo, or an edited copy of it, already used in another campaign? Returns a photo_id to attach to the campaign."""
    try:
        return svc().check_photo(body.image_base64)
    except Exception as e:
        raise HTTPException(422, f"Could not read the photo: {e}")
