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


def test_screens_endpoints(client):
    # The web app is served, and the root sends people to it
    assert client.get("/app/").status_code == 200 and "PawTrust" in client.get("/app/").text
    assert client.get("/", follow_redirects=False).status_code in (302, 307)
    # Donor: published campaigns, each with what was verified
    camps = client.get("/campaigns", params={"limit": 5}).json()
    assert camps and all(c["trust_score"] >= 0 for c in camps)
    detail = client.get(f"/cases/{camps[0]['case_id']}", params={"moment": "day0"}).json()
    assert detail["status"] == "publish" and detail["checks"] and all({"label", "ok"} <= set(c) for c in detail["checks"])
    # Moderator: a decision is saved and shown in the queue
    q = client.get("/queue", params={"moment": "day7", "limit": 3}).json()
    client.post(f"/cases/{q[0]['case_id']}/decision", json={"decision": "request_info", "note": "send the X-ray"})
    assert client.get("/queue", params={"moment": "day7", "limit": 3}).json()[0]["decision"] == "request_info"
    # Donor: a script hammering from one device is challenged after a few attempts
    decisions = [client.post("/donations/check", json={"case_id": camps[0]["case_id"], "device_id": "DVBOT001",
                                                      "network_id": "NBOT1", "amount_rm": 1}).json()["decision"] for _ in range(6)]
    assert decisions[:3] == ["allow"] * 3 and "challenge" in decisions[3:]


def test_a_rescuers_campaign_reaches_donors(client):
    clinic = client.get("/reference").json()["clinics"][0]["clinic_id"]
    ok = client.post("/cases", json={"pet_name": "Mochi", "treatment": "minor_wound_care", "clinic_id": clinic, "goal_rm": 150,
                                     "payout_initial": "clinic", "rescuer_verified": True, "account_age_days": 500,
                                     "testimony_text": "Small cut on the paw from a fence, cleaned at the clinic."}).json()
    assert ok["status"] == "publish"
    first = client.get("/campaigns", params={"limit": 5}).json()[0]
    assert first["case_id"] == ok["case_id"] and first["pet_name"] == "Mochi"
    assert client.get(f"/cases/{ok['case_id']}").json()["checks"]
    # A held campaign stays hidden until a moderator approves it
    held = client.post("/cases", json={"pet_name": "Lucky", "treatment": "fracture_plate_screws", "clinic_id": clinic,
                                       "goal_rm": 20000, "severity_evidence": False}).json()
    assert held["case_id"] not in {c["case_id"] for c in client.get("/campaigns").json()}
    client.post(f"/cases/{held['case_id']}/decision", json={"decision": "approve"})
    assert held["case_id"] in {c["case_id"] for c in client.get("/campaigns").json()}


def test_moderator_suggestion_never_rejects(client):
    clinic = client.get("/reference").json()["clinics"][0]["clinic_id"]
    good = client.post("/cases", json={"treatment": "minor_wound_care", "clinic_id": clinic, "goal_rm": 150, "payout_initial": "clinic",
                                       "rescuer_verified": True, "account_age_days": 500,
                                       "testimony_text": "Small cut on the paw from a fence, cleaned at the clinic."}).json()
    bad = client.post("/cases", json={"treatment": "fracture_plate_screws", "clinic_id": clinic, "goal_rm": 20000,
                                      "severity_evidence": False}).json()
    assert good["suggestion"]["decision"] == "approve" and good["minor_points_only"]
    assert bad["suggestion"]["decision"] == "request_info" and bad["suggestion"]["ask_for"] and not bad["minor_points_only"]
    q = client.get("/queue", params={"moment": "day7", "limit": 30}).json()
    assert all(client.get(f"/cases/{c['case_id']}").json()["suggestion"]["decision"] != "reject" for c in q)


def _photo(seed: int, mirror: bool = False, tint: bool = False) -> str:
    import base64
    import io
    import numpy as np
    from PIL import Image, ImageDraw, ImageEnhance, ImageOps
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (480, 360), tuple(int(v) for v in rng.integers(60, 200, 3)))
    d = ImageDraw.Draw(img)
    for _ in range(25):
        x, y = rng.integers(0, 440, 2)
        d.ellipse([int(x), int(y), int(x + rng.integers(20, 160)), int(y + rng.integers(20, 160))],
                  fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    if mirror:
        img = ImageOps.mirror(img)
    if tint:
        img = ImageEnhance.Color(ImageEnhance.Brightness(img).enhance(1.15)).enhance(0.6)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def test_reused_photo_is_caught_across_rescuers(client):
    clinic = client.get("/reference").json()["clinics"][0]["clinic_id"]
    first = client.post("/photos/check", json={"image_base64": _photo(1)}).json()
    assert first["match"] is None
    a = client.post("/cases", json={"pet_name": "Mochi", "treatment": "minor_wound_care", "clinic_id": clinic, "goal_rm": 150,
                                    "photo_id": first["photo_id"]}).json()
    copy = client.post("/photos/check", json={"image_base64": _photo(1, mirror=True, tint=True)}).json()
    assert copy["match"] and copy["match"]["case_id"] == a["case_id"]
    b = client.post("/cases", json={"pet_name": "Lucky", "treatment": "minor_wound_care", "clinic_id": clinic, "goal_rm": 150,
                                    "photo_id": copy["photo_id"]}).json()
    assert "photo_reused" in {c["control"] for c in b["controls"]}
    assert not next(c for c in b["checks"] if c["label"].startswith("Photo"))["ok"]
    other = client.post("/photos/check", json={"image_base64": _photo(2)}).json()
    assert other["match"] is None
