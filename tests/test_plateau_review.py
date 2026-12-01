"""PlateauReview on a made-up line: three holds, fitness rising / holding / sliding through them, the last still on."""
import numpy as np
import pandas as pd
import pytest

from goodpush.models.climb_review import ClimbReview
from goodpush.models.fall_review import FallReview
from goodpush.models.load_trend import LoadTrend
from goodpush.models.plateau_review import PlateauReview

# climb 50 d, hold 60 d, fall 40 d; twice; then a climb and a hold to the end
PTS = [(0, 30.0), (50, 55.0), (110, 55.0), (150, 30.0), (200, 55.0), (260, 55.0), (300, 30.0), (350, 55.0),
       (409, 55.0)]
DAYS = pd.date_range("2030-01-01", periods=410, freq="D")
PACE = [0.5, 0.0, -0.5]                  # fitness % a week through each hold


def review(model: bool = True) -> PlateauReview:
    d, v = zip(*PTS)
    t = LoadTrend(pd.Series(np.interp(np.arange(DAYS.size), d, v), index=DAYS))
    i = np.arange(DAYS.size)
    rate = np.select([(i > 50) & (i <= 110), (i > 200) & (i <= 260), i > 350], PACE, 0.0)
    fit = 250 * np.exp(np.cumsum(np.log1p(rate / 100) / 7))
    states = pd.DataFrame({"cp": fit, "lt1": 0.8 * fit, "map": 1.2 * fit}, index=DAYS) if model else None
    daily = pd.DataFrame({"monotony": 1.1, "hrv_z": np.where(i > 350, -0.8, 0.0), "rhr_z": 0.0, "sleep_h_z": 0.0},
                         index=DAYS)
    climbs = ClimbReview(t, daily, pd.DataFrame({"date": DAYS, "moving_s": 3600.0, "tempo_s": 360.0}), states)
    return PlateauReview(climbs, FallReview(climbs, None))


def test_each_hold_gets_fitness_trend_and_verdict():
    R = review().table()
    assert len(R) == 3 and list(R.verdict) == ["rising", "holding", "sliding"]
    assert R.fit_per_week.tolist() == pytest.approx(PACE, abs=0.05)
    assert list(R.ongoing) == [False, False, True]
    assert R.next_fall_pct[0] == pytest.approx(25 / 55 * 100, abs=2) and R.next_unplanned[0] == 0
    assert np.isnan(R.next_fall_pct[2])                                       # nothing after the one under way
    assert R.hrv[2] == pytest.approx(-0.8) and R.tempo[0] == pytest.approx(10.0) and R.monotony[1] == pytest.approx(1.1)
    assert (R.ctl_min > 50).all() and (R.ctl_max <= 55.01).all()


def test_findings_count_verdicts_and_read_the_hold_under_way():
    f = review().findings()
    assert f[0] == "3 holds of your load: 1 fitness still rising, 1 fitness holding, 1 fitness sliding."
    assert f[-1].startswith("You're holding now, since ") and f[-1].endswith("fitness sliding: a stall (-0.5 % a week).")
    g = review(model=False)
    assert set(g.table().verdict) == {"unknown"} and "no model fitness" in g.findings()[0]
