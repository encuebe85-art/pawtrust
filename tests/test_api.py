"""The API answers every screen's question, on a small synthetic world."""
import os
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text())
    cfg["cases"]["n_cases"] = 1200
    path = tmp_path_factory.mktemp("cfg") / "config" / "config.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(cfg))
    os.environ["PAWTRUST_CONFIG"] = str(path)
    os.environ["PAWTRUST_SEED"] = "61"
    from pawtrust.api import app
    with TestClient(app) as c:
        yield c


def test_health_and_reference(client):
    assert client.get("/health").json()["status"] == "ok"
    ref = client.get("/reference").json()
    assert len(ref["treatments"]) == 8 and len(ref["clinics"]) > 5


def test_queue_and_case_detail(client):
    q = client.get("/queue", params={"moment": "day0", "limit": 5}).json()
    assert len(q) == 5 and q[0]["trust_score"] <= q[-1]["trust_score"] + 5
    detail = client.get(f"/cases/{q[0]['case_id']}", params={"moment": "day0"}).json()
    assert detail["status"] in ("hold", "review_before_publishing")
    assert detail["reasons_raising_risk"]
    assert client.get("/cases/NOPE").status_code == 404


def test_new_campaign_suspicious_versus_ordinary(client):
    clinic = client.get("/reference").json()["clinics"][0]["clinic_id"]
    bad = client.post("/cases", json={"treatment": "fracture_plate_screws", "clinic_id": clinic, "goal_rm": 20000,
                                      "payout_initial": "personal_account", "severity_evidence": False}).json()
    good = client.post("/cases", json={"treatment": "minor_wound_care", "clinic_id": clinic, "goal_rm": 200,
                                       "payout_initial": "clinic", "rescuer_verified": True, "account_age_days": 500,
                                       "testimony_text": "Small cut on the paw from a fence, cleaned at the clinic."}).json()
    assert bad["status"] == "hold" and {c["control"] for c in bad["controls"]} >= {"goal_above_range", "imaging_missing"}
    assert good["trust_score"] > bad["trust_score"] and good["status"] == "publish"
    assert client.get(f"/cases/{bad['case_id']}").json()["case_id"] == bad["case_id"]
    change = client.post(f"/cases/{bad['case_id']}/payout-change", json={"new_destination": "personal_account"}).json()
    assert change["status"] == "paused_pending_verification"
    assert client.post("/cases", json={"treatment": "nope", "clinic_id": clinic, "goal_rm": 10}).status_code == 422


def test_goal_range_and_donation_check(client):
    clinic = client.get("/reference").json()["clinics"][0]["clinic_id"]
    g = client.get("/goal-range", params={"treatment": "soft_tissue_surgery", "clinic_id": clinic}).json()
    assert g["p10"] < g["p50"] < g["p90"]
    d = client.post("/donations/check", json={"case_id": "K00001", "device_id": "DV999999",
                                              "network_id": "N99999", "amount_rm": 2}).json()
    assert d["decision"] == "allow"
