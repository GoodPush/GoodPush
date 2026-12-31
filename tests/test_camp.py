"""Trips (planning.camp): a stretch of days ridden as the rider set them, and the plan around it."""
import numpy as np
import pandas as pd
import pytest

from goodpush.planning import DEFAULT_PLAN, LoadModel, Phase, PlanState, Scheduler, Season
from goodpush.planning.camp import CAMP_ZONES, Camp
from goodpush.planning.load import VolumeRamp
from goodpush.planning.optimizer import HARDNESS
from test_planning import AVAIL, NO_RIDES, build_season, daily_until, run_plan

TODAY = pd.Timestamp("2026-11-09")                     # a Monday
TRIP = pd.date_range("2026-11-28", periods=14)         # Saturday to Friday, over a recovery week


def plan_with(days=TRIP, zone="z2_high", hours=4.0, span=42):
    st = PlanState({})
    if len(days):
        st.plan_days(days, "ride", zone, hours, "trip")
    out = run_plan(st, TODAY, days=span, cfg={"availability": AVAIL}, season=build_season("2026-11-09"))
    return st, out, {s.date: s for s in out["sessions"]}


def test_every_zone_makes_a_ride_of_its_length_and_band():
    d = pd.Timestamp("2026-11-28")
    for zone, (_, band) in CAMP_ZONES.items():
        w = Camp({"2026-11-28": Camp.entry(zone, 4, "trip")}).ride(d)
        assert w.total_minutes() == w.minutes == 240 and w.z2_band() == band and w.locked and w.note == "trip"
    rates = [z["tss_h"] for z in Camp.zones().values()]
    assert rates == sorted(rates)
    for zone, hours in (("z9", 3), ("z2", 0), ("z2", 9), ("z2", float("nan"))):
        with pytest.raises(ValueError):
            Camp.entry(zone, hours)


def test_a_trip_is_ridden_as_set_and_the_plan_eases_off_after_it():
    _, out, by = plan_with()
    assert all(by[d].type == "long" and by[d].minutes == 240 for d in TRIP)
    assert not [c for c in out["proposal"] if pd.Timestamp(c["date"]) in TRIP]           # your choice: nothing to ask
    after = [by[d] for d in pd.date_range(TRIP[-1] + pd.Timedelta(days=1), periods=Camp.EARLY_DAYS)]
    assert all(HARDNESS[s.type] < 2 for s in after) and sum(s.minutes for s in after) <= 8 * 60 * Camp.EARLY_SHARE
    weeks = {w["week"]: w for w in out["weeks"]}
    assert weeks["2026-11-30"]["hours_planned"] == 28 and weeks["2026-11-30"]["camp"]
    assert not any(w["capped"] or w["hours_limited"] for w in out["weeks"] if w["camp"])


def test_the_days_before_a_trip_are_trained_as_usual():
    """the trip's fatigue is the rider's choice: it must not empty the weeks before it."""
    _, out, _ = plan_with()
    _, plain, _ = plan_with(days=[])
    for week in ("2026-11-09", "2026-11-16"):
        a, b = (next(w["tss_planned"] for w in o["weeks"] if w["week"] == week) for o in (out, plain))
        assert a > 0.85 * b
    before = [s for s in out["sessions"] if pd.Timestamp("2026-11-23") <= s.date < TRIP[0]]
    assert sum(s.minutes for s in before) > 2 * 60 and any(HARDNESS[s.type] == 2 for s in before)


def test_a_race_in_a_trip_stays_and_a_resized_day_too():
    race = {"date": "2026-12-05", "name": "Fondo", "priority": "C", "kind": "fondo"}
    season = build_season("2026-11-09", events=[race])
    st = PlanState({})
    st.plan_days(TRIP, "ride", "z2", 4)
    kw = dict(days=42, cfg={"availability": AVAIL}, season=season)
    run_plan(st, TODAY, **kw)
    st.edit("2026-12-01", 120)
    st.delete("2026-12-02", TODAY)
    by = {str(s.date.date()): s for s in run_plan(st, TODAY, **kw)["sessions"]}
    assert by["2026-12-05"].type == "race" and by["2026-12-04"].minutes == 240       # no openers: you ride
    assert by["2026-12-01"].minutes == 120 and by["2026-12-02"].type == "rest" and by["2026-12-03"].minutes == 240


def test_days_change_between_trip_away_and_the_plan():
    st = PlanState({})
    st.plan_days(["2026-12-01", "2026-12-02"], "ride", "z2", 3)
    st.setdefault("manual_plan", {})["2026-12-01"] = {"type": "long", "minutes": 200}
    st.plan_days(["2026-12-01"], "away", note="work")
    assert st["away"] == {"2026-12-01": "work"} and list(st["camp"]) == ["2026-12-02"] and not st["manual_plan"]
    st.plan_days(["2026-12-01"], "ride", "z1", 2)
    assert not st["away"] and st["camp"]["2026-12-01"]["zone"] == "z1"
    st.plan_days(["2026-12-01", "2026-12-02"], "plan")
    assert not st["away"] and not st["camp"]
    for bad in (([], "plan"), (["2026-12-01"], "sleep")):
        with pytest.raises(ValueError):
            st.plan_days(*bad)


def test_a_trip_outside_the_season_is_on_the_calendar_too():
    st = PlanState({})
    st.plan_days(pd.date_range("2027-03-01", periods=3), "ride", "z2_high", 4)
    out = run_plan(st, TODAY, days=None, season=Season([Phase("build", "2026-11-09", 4)]))
    late = [s for s in out["sessions"] if s.date >= pd.Timestamp("2027-03-01")]
    assert [s.minutes for s in late] == [240] * 3 and "2027-03-01" in st["planned"]
    assert st.workout("2027-03-01").z2_band() == CAMP_ZONES["z2_high"][1]
    ctl = {str(d.date()): c for d, c, _, _ in out["projection"]}
    assert ctl["2027-03-01"] < 0.3 * ctl["2026-12-06"]                # the weeks without a plan count


def test_a_trip_moves_no_interval_level():
    ridden = {"type": "tempo", "minutes": 240, "level": None, "compliance": {"result": "hit"}}
    st = PlanState({"levels": {"tempo": 2}, "ladders": 2,
                    "planned": {"2026-11-02": dict(ridden), "2026-11-03": dict(ridden)}})
    st["camp"] = {"2026-11-02": Camp.entry("z3", 4)}
    st.update_progress(NO_RIDES, TODAY)
    assert st["levels"]["tempo"] == 3                     # the other day's session counts, the trip's doesn't


def test_the_build_up_goes_on_from_the_weeks_before_a_trip():
    daily = daily_until(TODAY - pd.Timedelta(days=1))
    usual, hours = VolumeRamp(daily, TODAY), VolumeRamp.usual_hours(daily, TODAY)
    trip = pd.date_range("2026-10-26", periods=14)
    daily.loc[trip, "hours"] = 6.0
    trips = Camp({str(d.date()): Camp.entry("z2", 6) for d in trip}).weeks()
    assert VolumeRamp(daily, TODAY).week_h > 1.5 * usual.week_h
    r = VolumeRamp(daily, TODAY, trips=trips)
    assert (r.week_h, r.ride_h) == (usual.week_h, usual.ride_h)
    assert VolumeRamp.usual_hours(daily, TODAY, trips) == hours


def test_the_recovery_is_as_deep_as_the_trip():
    """two weeks at 4 h a day end near -80: four days off, two weeks without anything hard, and the season's next
    recovery week isn't added on top; a lighter trip needs less, a weekend no recovery week."""
    _, out, by = plan_with(span=56)
    form = {d: f for d, _, _, f in out["projection"]}
    end = TRIP[-1]
    assert form[end] < -70
    days = pd.date_range(end + pd.Timedelta(days=1), periods=14)
    assert all(by[d].type == "rest" for d in days[:4]) and by[days[0]].note == Scheduler.CAMP_REST
    assert all(HARDNESS[by[d].type] < 2 for d in days)
    hard = [s.date for s in out["sessions"] if s.date > end and HARDNESS[s.type] == 2]
    assert hard and form[min(hard) - pd.Timedelta(days=1)] > 0
    rec = {w["week"]: w["recovery"] for w in out["weeks"]}
    assert rec["2026-12-14"] and rec["2026-12-21"] and not rec["2026-12-28"]
    daily = daily_until(TODAY - pd.Timedelta(days=1))
    deep = [Camp.of({"camp": {str(d.date()): Camp.entry(z, h) for d in pd.date_range("2026-11-16", periods=n)}}, daily, TODAY)
            .after("2026-11-16") for z, h, n in (("z2", 3, 2), ("z2", 3, 7), ("z2_high", 4, 14))]
    total = [a["rest"] + a["easy"] for a in deep]
    assert total == sorted(total) and total[0] < Camp.LONG_RECOVERY <= total[-1] and deep[1]["rest"] >= 1


def test_the_recovery_follows_what_was_ridden():
    days = pd.date_range("2026-10-26", periods=14)                  # to the day before TODAY
    state = {"camp": {str(d.date()): Camp.entry("z2", 3) for d in days}}
    plans = {}
    for tss in (0.0, 100.0, 250.0):
        d = daily_until(TODAY - pd.Timedelta(days=1))
        d.loc[days, "tss"] = tss
        d.loc[days, ["ctl", "atl"]] = np.column_stack(LoadModel().project(d.loc[days, "tss"], 45.0, 45.0))
        plans[tss] = Camp.of(state, d, TODAY)
    rest, easy = ([int(getattr(c, k)[0]) for c in plans.values()] for k in ("rest", "easy"))
    assert rest[0] == easy[0] == 0                                  # not ridden: nothing to recover from
    assert 0 < rest[1] < rest[2] == Camp.REST_MAX and easy[1] < easy[2] == Camp.EASY_MAX


def test_a_day_left_out_is_a_rest_day_and_makes_the_trip_lighter():
    out_days = pd.to_datetime(["2026-12-03", "2026-12-08"])
    _, out, by = plan_with(days=TRIP.difference(out_days))
    _, full, _ = plan_with()
    assert all(by[d].type == "rest" for d in out_days)
    low, lowest = (min(p[3] for p in o["projection"]) for o in (out, full))
    assert low > lowest + 5


def test_mornings_not_back_to_normal_keep_a_trips_recovery_going(tmp_path):
    from types import SimpleNamespace
    from goodpush.planning import Planner, readiness as rd
    days = pd.date_range("2026-10-26", periods=14)
    daily = daily_until(TODAY)
    st = PlanState({"camp": {str(d.date()): Camp.entry("z2", 3) for d in days}})
    seen = []
    planner = Planner(SimpleNamespace(cfg={}, processed=tmp_path, reports=tmp_path, root=tmp_path))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("goodpush.planning.planner.sustained",
                   lambda *a, recovery_week=False, **k: seen.append(recovery_week) or rd.readiness(daily, TODAY))
        for state in (st, PlanState({})):
            planner.readiness(daily, NO_RIDES, state, TODAY)
    assert seen == [True, False]


def test_stretches_join_over_a_rest_day_and_hard_sessions_wait_after():
    days = ["2026-12-01", "2026-12-02", "2026-12-04", "2026-12-05", "2026-12-20"]
    c = Camp({d: Camp.entry("z2", 3) for d in days})
    assert list(c.start) == list(pd.to_datetime(["2026-12-01", "2026-12-20"]))
    assert list(c.end) == list(pd.to_datetime(["2026-12-05", "2026-12-20"]))
    c.rest, c.easy = np.array([1, 0]), np.array([4, 1])
    month = pd.date_range("2026-12-01", "2026-12-31")
    assert [d.day for d in month if c.settling(d)] == [3, 6, 7, 8, 9, 21]             # the 3rd: left out in the middle
    assert [d.day for d in month if c.resting(d)] == [3, 6]
    assert [c.share(month[k - 1]) for k in (2, 3, 6, 7, 10)] == [0, 0, 0, Camp.EARLY_SHARE, 1]
    assert not Camp().settling(TODAY) and np.isnat(Camp().form_from(pd.DatetimeIndex([TODAY]))).all()


def test_the_weekly_targets_hold_a_trip_above_every_limit():
    week = {"days": 7, "kind": "load", "ramp": (1.5, 2.5), "cap": 400.0, "races": []}
    trip = {**week, "camp": 1300.0, "camp_days": 7, "camp_week": True, "cap": 1300.0}
    r = LoadModel().week_targets([week, trip, week], 45.0, 45.0, 45.0)
    assert r["ok"] and r["tss"][1] == pytest.approx(1300) and r["tss"][0] > 300 and r["tss"][2] <= 400
    left = {**week, "days": 2, "camp_week": True, "cap": 100.0}          # ridden Monday to Friday: CTL is up already
    assert LoadModel().week_targets([left, week], 70.0, 130.0, 45.0)["ok"]


def test_the_physio_model_plans_around_a_trip():
    from goodpush.physio.model import PhysioModel
    from goodpush.planning.physio_load import PhysioLoad
    from goodpush.planning.readiness import readiness
    from test_physio import synthetic
    m = PhysioModel(synthetic())
    today = pd.Timestamp(m.data.days[-1]) + pd.Timedelta(days=1)
    monday = today + pd.Timedelta(days=7 - today.weekday())
    trip = pd.date_range(monday, periods=9)
    st = PlanState({})
    st.plan_days(trip, "ride", "z2_high", 4)
    daily = daily_until(today - pd.Timedelta(days=1))
    sch = Scheduler({"hours_per_week": 8.0, "availability": AVAIL}, build_season(str(monday.date()), weeks=8),
                    physio=PhysioLoad(m, m.spec.mean, 250.0))
    out = sch.plan(st, daily, NO_RIDES, 250.0, today, readiness(daily, today), pd.date_range(monday, periods=28))
    by, weeks = {s.date: s for s in out["sessions"]}, out["weeks"]
    assert not sch.physio_error and "error" not in (out["session_mix"] or {})
    assert all(by[d].minutes == 240 for d in trip) and weeks[0]["hours_planned"] == 28
    after = pd.date_range(trip[-1] + pd.Timedelta(days=1), periods=7)
    assert all(HARDNESS[by[d].type] < 2 for d in after)
    assert weeks[2]["hours_planned"] <= 9                                 # the usual hours again, not the trip's


def test_a_trip_under_way_counts_what_was_ridden():
    sch = Scheduler({**DEFAULT_PLAN, "availability": AVAIL}, build_season("2026-11-09"))
    sch.camp = Camp({str(d.date()): Camp.entry("z2", 4) for d in pd.date_range("2026-11-09", periods=5)})
    sch.camp.easy = np.array([0])
    today = pd.Timestamp("2026-11-11")
    daily = pd.DataFrame({"hours": [5.0, 3.0]}, index=pd.date_range("2026-11-09", periods=2))
    w = sch.camp_week(TODAY, [sch.camp.ride(d) for d in pd.date_range(today, periods=3)], daily, today)
    assert (w["days"], w["left"], w["hours"], w["ahead"]) == (5, 3, 20.0, 12.0) and w["share"] == pytest.approx(2 / 7)


def test_the_dialog_shows_a_trips_recovery_and_saves_nothing(tmp_path):
    from types import SimpleNamespace
    from goodpush.planning import Planner
    path = tmp_path / "plan_state.json"
    path.write_text("{}", encoding="utf-8")
    planner = Planner(SimpleNamespace(cfg={}, processed=tmp_path, reports=tmp_path, root=tmp_path))
    days = [str(d.date()) for d in TRIP]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("goodpush.planning.planner.load_tables",
                   lambda _: {"daily": daily_until(TODAY - pd.Timedelta(days=1))})
        deep, light = (planner.trip(days, z, h, TODAY) for z, h in (("z2_high", 4), ("z1", 1)))
    assert deep["form"] < -70 and deep["rest"] == Camp.REST_MAX
    assert light["form"] > deep["form"] and light["easy"] < deep["easy"]
    assert path.read_text(encoding="utf-8") == "{}"
