"""ClimbReview and PermutationTests on made-up lines and tables."""
import numpy as np
import pandas as pd
import pytest

from goodpush.models.climb_review import ClimbReview, PermutationTests
from goodpush.models.load_trend import LoadTrend

CLIMBS = 12
DAYS = pd.date_range("2030-01-01", periods=CLIMBS * 70 + 60, freq="D")


def sawtooth() -> np.ndarray:
    """CLIMBS climbs of 42 days (+12 to +23 CTL), each followed by a 28-day fall back to 40, then 60 flat days."""
    pts = [(0, 40.0)]
    for k in range(CLIMBS):
        pts += [(70 * k + 42, 52.0 + k), (70 * k + 70, 40.0)]
    pts.append((DAYS.size - 1, 40.0))
    d, v = zip(*pts)
    return np.interp(np.arange(DAYS.size), d, v)


def test_permutation_tests_find_a_real_link_and_not_noise():
    rng = np.random.default_rng(5)
    x = np.arange(30.0)
    T = PermutationTests(pd.DataFrame({"f": x, "g": rng.normal(size=30), "y": x + rng.normal(0, 3, 30)}),
                         ["f", "g"], ["y"]).run()
    f, g = T.set_index("feature").loc["f"], T.set_index("feature").loc["g"]
    assert f.rho > 0.8 and f.p < 0.001 and f.q < 0.01 and f.p_family < 0.01
    assert g.p > 0.05 and g.p_family >= g.p
    assert list(T.feature) == ["f", "g"]                                  # strongest first


def test_fdr_is_benjamini_hochberg():
    q = PermutationTests.fdr(np.array([0.01, 0.04, 0.03, 0.5]))
    assert q == pytest.approx([0.04, 0.16 / 3, 0.16 / 3, 0.5])           # sorted p x 4 / rank, then running min


def review(link: bool) -> ClimbReview:
    """12 climbs; intermittent seconds on each climb's days rise with the climb's number; CP gains follow them when
    `link` (else they don't), and so do best efforts."""
    y = sawtooth()
    t = LoadTrend(pd.Series(y, index=DAYS))
    k = np.arange(DAYS.size) // 70                                        # the climb a day belongs to
    order = np.random.default_rng(1).permutation(CLIMBS)
    inter = (order[np.minimum(k, CLIMBS - 1)] + 1) * 60.0
    acts = pd.DataFrame({"date": DAYS, "moving_s": 3600.0, "intermittent_s": inter, "tempo_s": 300.0})
    gain = np.where(link, order, np.random.default_rng(2).permutation(CLIMBS)).astype(float)
    cp = 250 + np.cumsum(np.where(np.arange(DAYS.size) % 70 == 50, gain[np.minimum(k, CLIMBS - 1)], 0.0))
    best = pd.Series(cp * 1.2, index=DAYS).rolling(42, min_periods=1).max()
    daily = pd.DataFrame({"monotony": 1.2, "hrv_z": np.where(np.arange(DAYS.size) % 70 > 28, 1.0, 0.0),
                          "rhr_z": 0.0, "sleep_h_z": np.nan, "best300_42": best, "best1200_42": best * 0.85},
                         index=DAYS)
    return ClimbReview(t, daily, acts, pd.DataFrame({"cp": cp}, index=DAYS))


def test_climb_table_measures_mix_recovery_and_outcomes():
    R = review(True).table()
    assert len(R) == CLIMBS
    r = R.iloc[0]
    assert r.tempo == pytest.approx(300 / 3600 * 100)
    a, b = DAYS.get_loc(r.start), DAYS.get_loc(r.end)
    assert r.hrv == pytest.approx((np.arange(a, b + 1) % 70 > 28).mean())
    assert r.hrv_last == pytest.approx(1.0) and r.monotony == pytest.approx(1.2) and np.isnan(r.sleep)
    assert np.isfinite(R.cp_per_ctl.iloc[:-1]).all() and np.isfinite(R.best5.iloc[:-1]).all()
    step = np.random.default_rng(1).permutation(CLIMBS)[0]               # CP's step after the first climb (W)
    assert R.cp_per_ctl.iloc[0] == pytest.approx(step / 250 * 100 / r.climb)


def test_findings_report_a_clear_link_and_say_so_when_there_is_none():
    linked = review(True)
    T = linked.tests().set_index(["feature", "outcome"])
    assert T.loc[("intermittent", "cp_per_ctl"), "q"] < ClimbReview.Q_FINDING
    lines = [s for s in linked.findings() if s.startswith("Climbs with more intermittent work")]
    model = [s for s in lines if "the model's CP" in s]
    assert model and "partly its own assumption" in model[0]               # the model's outcome echoes its gains
    assert all("partly" not in s for s in lines if s not in model)         # best efforts don't
    assert review(False).findings()[0].startswith("No clear pattern yet over")


def test_a_climb_that_jumps_at_its_end():
    """8 weeks at +1 CTL a week, then +5 in the last week with a 200-TSS day among 50-TSS days: end_jump 5 (the last
    week against the pace), end_day 4 (the biggest day against a typical one); too short to have a pace: empty."""
    days = pd.date_range("2030-01-01", periods=80, freq="D")
    y = np.interp(np.arange(80), [0, 56, 63, 79], [40, 48, 53, 45])
    tss = np.full(80, 50.0)
    tss[61] = 200.0
    t = LoadTrend(pd.Series(y, index=days))
    r = ClimbReview(t, pd.DataFrame({"tss": tss}, index=days), pd.DataFrame({"date": days, "moving_s": 3600.0}))
    jump, day = r.ending(np.array([0, 50]), np.array([63, 63]))
    assert jump[0] == pytest.approx(5.0) and day[0] == pytest.approx(4.0)
    assert np.isnan(jump[1]) and np.isnan(day[1])                         # 6 days before its last week: no pace
    flat = ClimbReview(LoadTrend(pd.Series(np.r_[np.full(57, 40.0), np.linspace(40, 45, 23)], index=days)),
                       pd.DataFrame(index=days), pd.DataFrame({"date": days, "moving_s": 3600.0}))
    j, d = flat.ending(np.array([0]), np.array([63]))
    assert np.isnan(j[0]) and np.isnan(d[0])                              # no pace before (flat), no TSS column
