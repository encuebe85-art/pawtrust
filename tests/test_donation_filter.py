"""Donation filter: signals use only earlier attempts; rules hold testers, not donors."""
from pathlib import Path

import numpy as np
import yaml

from pawtrust.models.donation_filter import evaluate, run_filters, velocity_features
from pawtrust.sim.simulate import simulate

ROOT = Path(__file__).resolve().parent.parent


def donations(n=1500, seed=41):
    c = yaml.safe_load((ROOT / "config" / "config.yaml").read_text())
    c["cases"]["n_cases"] = n
    c["seed"] = seed
    c["paths"]["adoption_csv"] = "does/not/exist.csv"
    return simulate(c, ROOT)["donations"]


def test_signals_ignore_the_attempt_itself_and_later_ones():
    d = velocity_features(donations(400))
    first = d.sort_values("ts").groupby("device_id").head(1)
    assert (first["dev_1h"] == 0).all() and (first["dev_declines_24h"] == 0).all()
    # Removing every later attempt must not change an attempt's signals
    cut = d["ts"].quantile(0.5)
    early = velocity_features(donations(400).query("ts < @cut"))
    a = d[d["ts"] < cut].sort_values("donation_id").set_index("donation_id")
    b = early.sort_values("donation_id").set_index("donation_id")
    cols = ["dev_1h", "dev_declines_24h", "net_1h", "case_10m"]
    assert np.allclose(a[cols].to_numpy(), b[cols].to_numpy())


def test_rules_hold_most_testers_and_almost_no_donors():
    d = velocity_features(donations())
    held = run_filters(d, seed=41)
    r = evaluate(d, held["both5"], held["test"])
    assert r["bot_held"] > 0.7
    assert r["honest_held"] < 0.005
