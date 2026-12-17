"""LagSweep (checks/lag_sweep.py): which lags of training load the morning markers follow, out of sample."""
import numpy as np
import pandas as pd

from goodpush.checks.lag_sweep import LagSweep
from goodpush.planning.readiness import LoadResponse


def rider(days=900, seed=4):
    """random training; HRV down the morning after a big day and up for three days after it, a slow stress response
    over two weeks, sleep unrelated to load"""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=days)
    tss = pd.Series(rng.choice([0.0, 40.0, 70.0, 160.0], days, p=[0.2, 0.4, 0.25, 0.15]), idx)
    d = pd.DataFrame({"tss": tss})
    X = LoadResponse.lags_of(d).fillna(0.0)
    d["hrv_z"] = -0.9 * X[1] + 0.5 * X[2] + 0.4 * X[3] + 0.3 * X[4] + rng.normal(0, 0.3, days)
    d["stress_z"] = 0.02 * LoadResponse.strain_at(d, 14).fillna(0.0) + rng.normal(0, 0.5, days)
    d["sleep_h_z"] = rng.normal(0, 1, days)
    return d


def test_the_sweep_finds_the_lags_a_marker_follows_and_that_several_beat_one():
    out = LagSweep(rider()).run()
    assert set(out) == {"hrv_z", "stress_z", "sleep_h_z"}                      # markers there, enough days
    h = out["hrv_z"]
    assert h["daily_above"] > h["yesterday"] + 0.1 and h["daily_above"] > h["best_single"]
    w = h["weights_per_100_tss"]
    assert w[1] < -0.5 and min(w[2], w[3], w[4]) > 0.15 and abs(w[7]) < 0.15
    s = out["stress_z"]
    assert set(s["picked"]) <= {"tau10", "tau14", "tau21"} and max(s["sweep"], key=s["sweep"].get) in (10, 14, 21)
    assert abs(out["sleep_h_z"]["daily_above"]) < 0.02 and out["sleep_h_z"]["best_single"] < 0.02   # nothing there
