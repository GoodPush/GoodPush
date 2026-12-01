"""LoadTrend: l1 trend filtering of CTL and its peaks over a sweep of scales (made-up lines only)."""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from goodpush.models.load_trend import LoadTrend, TrendFilter

DAYS = pd.date_range("2030-01-01", periods=420, freq="D")


def bends(points: list[tuple[int, float]], n: int = DAYS.size) -> np.ndarray:
    """a piecewise-linear line through (day, value) points."""
    d, v = zip(*points)
    return np.interp(np.arange(n), d, v)


def test_trend_filter_matches_an_independent_solver():
    """the interior-point fit equals L-BFGS-B on the same dual (box-constrained), on a small noisy line."""
    rng = np.random.default_rng(3)
    y = bends([(0, 0), (30, 15), (60, 5)], 61) + rng.normal(0, 0.5, 61)
    tf = TrendFilter(y)
    lam = 0.05 * tf.lam_max()
    x = tf.fit(lam)
    ref = minimize(lambda v: (0.5 * v @ tf.ddt_times(v) - v @ tf.dy, tf.ddt_times(v) - tf.dy),
                   np.zeros(59), jac=True, bounds=[(-lam, lam)] * 59, method="L-BFGS-B",
                   options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 50000})
    assert np.abs(x - (y - tf.diff2_t(ref.x))).max() < 1e-3


def test_trend_filter_finds_the_bends_and_lam_max_is_a_straight_line():
    rng = np.random.default_rng(1)
    y = bends([(0, 10), (150, 50), (250, 50), (419, 20)]) + rng.normal(0, 0.3, DAYS.size)
    tf = TrendFilter(y)
    lam = 0.01 * tf.lam_max()
    x = tf.fit(lam)
    k = tf.knots(lam)
    assert np.abs(x - bends([(0, 10), (150, 50), (250, 50), (419, 20)])).max() < 2
    assert np.abs(k[:, None] - np.array([150, 250])).min(axis=0).max() <= 5    # each bend has a knot near it
    line = tf.fit(1.01 * tf.lam_max())
    assert np.abs(TrendFilter.diff2(line)).max() < 1e-6
    with pytest.raises(ValueError):
        TrendFilter(np.array([1.0, np.nan, 2.0]))


def test_peaks_persist_by_size_and_swings_measure_on_the_raw_line():
    """two big peaks and a small wobble between them: the big ones hold over far more scales; swings start at the
    raw lows, end at the raw low after each peak and measure climbs and falls on the raw line."""
    y = bends([(0, 20), (100, 60), (160, 35), (175, 38), (190, 35), (300, 70), (419, 30)])
    y = y + 0.2 * np.sin(np.arange(DAYS.size) / 3)
    t = LoadTrend(pd.Series(y, index=DAYS))
    P = t.peaks()
    assert np.abs((P.date - DAYS[[100, 175, 300]]).dt.days).max() <= 2       # one peak each, near its top
    assert P.persistence[0] == P.persistence[2] == 1 and P.persistence[1] < 0.8
    S = t.swings(0.9)                                                          # the wobble is left out
    assert len(S) == 2
    assert S.low[0] == DAYS[0] and abs((S.end[0] - DAYS[160]).days) <= 2 and S.low[1] == S.end[0]
    s = S.iloc[1]
    assert s.end == DAYS[-1] and s.climb_days == (s.peak - s.low).days
    assert s.fall == pytest.approx(s.ctl_peak - y[-1])
    assert s.fall_pct == pytest.approx(s.fall / s.ctl_peak * 100)
    assert len(t.swings()) == 3                                                # at MIN_PERSISTENCE it counts


def test_gaps_are_filled_and_a_flat_line_has_no_peaks():
    c = pd.Series(np.full(DAYS.size, 40.0), index=DAYS).drop(DAYS[50:60])
    t = LoadTrend(c)
    assert len(t.ctl) == DAYS.size and t.peaks().empty and t.swings().empty


def test_plateaus_are_held_load_near_the_top_not_lows():
    """a climb, 60 days held near the top (a 1 % wobble), a fall, 60 days held low: only the high hold is a
    plateau (the low one is far under the last 90 days' high); its numbers are the raw line's. A low hold longer than
    90 days does become one: a new, lower level held."""
    n = 260
    y = bends([(0, 20), (100, 60), (160, 60), (200, 25), (n - 1, 25)], n) + 0.3 * np.sin(np.arange(n) / 4)
    P = LoadTrend(pd.Series(y, index=DAYS[:n])).plateaus()
    assert len(P) == 1
    p = P.iloc[0]
    assert abs((p.start - DAYS[100]).days) <= 10 and abs((p.end - DAYS[160]).days) <= 10 and p.days >= 45
    i, j = DAYS.get_loc(p.start), DAYS.get_loc(p.end)
    assert p.ctl_min == pytest.approx(y[i:j + 1].min()) and p.ctl_max == pytest.approx(y[i:j + 1].max())
    assert abs(p.per_week) < 0.5


def test_stretches_do_not_overlap_and_a_plateau_takes_a_small_peak_in_it():
    """climb, a long hold with a small bump in it, fall: shown as climb -> plateau -> fall, each day in one stretch
    only (the bump's own peak is still in swings())."""
    n = 300
    y = bends([(0, 20), (80, 60), (120, 60), (130, 61.5), (140, 60), (200, 60), (260, 30), (n - 1, 30)], n)
    t = LoadTrend(pd.Series(y, index=DAYS[:n]))
    T = t.stretches()
    assert list(T.kind) == ["climb", "plateau", "fall"]
    assert (T.start.iloc[1:].to_numpy() >= T.end.iloc[:-1].to_numpy()).all()   # a fall starts where the hold ends
    assert any(abs((pk - DAYS[130]).days) <= 2 for pk in t.peaks().date)      # the bump's peak itself is kept
    c, p, f = T.iloc[0], T.iloc[1], T.iloc[2]
    assert c.start == DAYS[0] and c.end == p.start - pd.Timedelta(days=1) and f.start == p.end
    assert p.ctl_max == pytest.approx(y[DAYS.get_loc(p.start):DAYS.get_loc(p.end) + 1].max())
    assert f.ctl_end == pytest.approx(30) and f.days == (f.end - f.start).days


def test_a_climb_that_tops_out_early_turns_into_a_fall_at_its_high():
    """a stretch labelled climb that rises, peaks and comes back down (what is left when a plateau cuts a swing, or a
    peak too small to count) is a climb to its high and a fall after it; a fall dipping early mirrors it."""
    y = np.array([50, 48, 50, 53, 54, 52, 50, 49, 49.0, 52, 47, 45, 46, 48])
    lab = np.array([0, 1, 1, 1, 1, 1, 1, 1, 0, -1, -1, -1, -1, -1], np.int8)
    LoadTrend.turn_at_extremes(y, lab)
    assert lab.tolist() == [0, -1, 1, 1, 1, -1, -1, -1, 0, 1, -1, -1, 1, 1]


def test_every_climb_ends_at_its_high_and_every_fall_at_its_low():
    n = 300
    y = bends([(0, 20), (80, 60), (120, 60), (130, 61.5), (140, 60), (200, 60), (215, 52), (225, 56), (260, 30),
               (n - 1, 30)], n) + 0.3 * np.sin(np.arange(n) / 4)
    T = LoadTrend(pd.Series(y, index=DAYS[:n])).stretches()
    c, f = T[T.kind == "climb"], T[T.kind == "fall"]
    assert (c.ctl_end == c.ctl_max).all() and (c.ctl_start == c.ctl_min).all()
    assert (f.ctl_end == f.ctl_min).all() and (f.ctl_start == f.ctl_max).all()


def test_a_plateau_starts_at_the_climbs_top_and_ends_at_the_last_high_before_the_fall():
    """the smoothed fits call a hold from before the climb's top (they flatten the last rise) to after the last high:
    the climb runs to its top, the fall starts at the last high, the hold is what lies between; the other way round
    (a fall into the hold, a climb out of it) the turns are the lows."""
    t = LoadTrend(pd.Series(np.zeros(DAYS.size), index=DAYS))
    y = bends([(0, 20), (40, 50), (55, 56), (65, 52), (80, 55), (95, 55.8), (100, 50), (150, 30)], 151)
    sw = np.r_[np.zeros(1), np.ones(55), -np.ones(95)]                  # the swing: up to day 55, then down
    assert t.hold_between_turns(y, sw, 45, 99) == (55, 95)
    assert t.hold_between_turns(-y, -sw, 45, 99) == (55, 95)
    assert t.hold_between_turns(y, np.zeros(151), 45, 99) == (44, 99)   # no swing next to it: left as found


def test_ramps_measure_each_climb_and_the_fall_after_it():
    """a climb of 4 weeks at 1 a week with 2 weeks at 5 a week in it, a hold, a fall to 40; then a climb still going:
    its fall is empty."""
    n = 260
    y = bends([(0, 40), (28, 44), (42, 54), (70, 58), (130, 58), (170, 40), (200, 40), (n - 1, 60)], n)
    R = LoadTrend(pd.Series(y, index=DAYS[:n])).ramps()
    assert len(R) == 2
    r = R.iloc[0]
    assert r.start == DAYS[0] and r.end == DAYS[70] and r.climb == pytest.approx(18)
    assert r.per_week == pytest.approx(18 / 10) and 1 < r.slope < 3
    assert r.steep_1w == pytest.approx(5) and r.steep_2w == pytest.approx(5)
    assert r.steep_4w == pytest.approx((54 - 44) / 4 + 1, abs=0.6)         # 2 weeks at 5, then about 2 at 1
    assert r.hold_days >= 50 and r.fall == pytest.approx(18) and r.fall_pct == pytest.approx(18 / 58 * 100)
    assert r.fall_days == pytest.approx(40, abs=1)
    q = R.iloc[1]
    assert np.isnan(q.fall) and np.isnan(q.fall_days) and q.hold_days == 0
