"""FallReview on a made-up line: 12 climbs and falls, breaks inside some falls, resting HR up before the bad ones."""
import numpy as np
import pandas as pd
import pytest

from goodpush.models.climb_review import ClimbReview
from goodpush.models.fall_review import FallReview
from goodpush.models.load_trend import LoadTrend

N = 12
DAYS = pd.date_range("2030-01-01", periods=N * 70 + 60, freq="D")
SICK = [1, 3, 5, 7, 9, 11]                       # these falls hold an illness break; fall 4 a trip


def line() -> np.ndarray:
    pts = [(0, 40.0)]
    for k in range(N):
        pts += [(70 * k + 42, 52.0 + k), (70 * k + 70, 40.0)]
    pts.append((DAYS.size - 1, 40.0))
    d, v = zip(*pts)
    return np.interp(np.arange(DAYS.size), d, v)


def reviews(linked: bool = True) -> FallReview:
    t = LoadTrend(pd.Series(line(), index=DAYS))
    i = np.arange(DAYS.size)
    k, phase = i // 70, i % 70
    bad = np.isin(k, SICK) if linked else np.isin(k, [0, 2, 4, 6, 8, 10])
    daily = pd.DataFrame({"monotony": 1.0, "hrv_z": 0.0, "sleep_h_z": 0.0,
                          "rhr_z": np.where(bad & (phase >= 29) & (phase <= 42), 1.5, 0.0) + (k % 4) * 0.01,
                          "best300_42": 300.0, "best1200_42": 260.0}, index=DAYS)
    acts = pd.DataFrame({"date": DAYS, "moving_s": 3600.0, "tempo_s": 100.0 + k})
    cp = pd.DataFrame({"cp": 250 - np.where((phase > 42) & (phase < 60), 5.0, 0.0)}, index=DAYS)
    starts = [DAYS[70 * s + 44] for s in SICK] + [DAYS[70 * 4 + 44]]
    breaks = pd.DataFrame({"start": starts, "days": [6] * len(SICK) + [9],
                           "cause": ["illness"] * len(SICK) + ["travel"]})
    return FallReview(ClimbReview(t, daily, acts, cp), breaks)


def test_fall_table_has_its_breaks_cost_and_the_climb_before():
    R = reviews().table()
    assert len(R) == N and R.start.is_monotonic_increasing
    assert R.unplanned.tolist() == [float(k in SICK) for k in range(N)]
    assert R.causes[4] == "travel" and R.unplanned[4] == 0 and R.break_days[4] == 9 and R.breaks[0] == 0
    assert R.causes[1] == "illness" and R.break_days[1] == 6
    assert R.fall[0] == pytest.approx(12) and R.fall_pct[0] == pytest.approx(12 / 52 * 100)
    assert R.cp_lost[0] == pytest.approx(5 / 250 * 100)
    assert (R.back_days[:-1] > 0).all() and np.isnan(R.back_days.iloc[-1])   # the last top was never reached again
    C = reviews().climbs.table()
    assert R.rhr_last.tolist() == pytest.approx(C.rhr_last.tolist())          # each fall carries its climb


def test_fall_findings_link_what_came_before_to_unplanned_falls():
    f = reviews().findings()
    assert f[0] == f"{N} falls, {len(SICK)} with an illness or overreaching break."
    assert any(s.startswith("Falls after climbs with resting heart rate higher in the last 2 weeks more often had")
               for s in f)
    T = reviews().tests().set_index(["feature", "outcome"])
    assert T.loc[("rhr_last", "unplanned"), "q"] < ClimbReview.Q_FINDING
    g = reviews(linked=False).tests().set_index(["feature", "outcome"])
    assert g.loc[("rhr_last", "unplanned"), "rho"] < 0                         # resting HR up before the good ones
    assert any("less often had" in s for s in reviews(linked=False).findings())   # a negative link in words


def test_no_breaks_and_no_model_still_review():
    t = LoadTrend(pd.Series(line(), index=DAYS))
    daily = pd.DataFrame({"monotony": 1.0}, index=DAYS)
    r = FallReview(ClimbReview(t, daily, pd.DataFrame({"date": DAYS, "moving_s": 3600.0})), None)
    R = r.table()
    assert len(R) == N and (R.unplanned == 0).all() and R.cp_lost.isna().all()
    assert r.findings()[0] == f"{N} falls, 0 with an illness or overreaching break."
