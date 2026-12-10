"""The rider's clock (clock.RiderClock): rides, sleep, HRV and today on one time zone, which follows the rider's
travels by the rides' own offsets."""
import numpy as np
import pandas as pd

from goodpush.clock import RiderClock
from goodpush.io import store
from goodpush.io.garmin import WellnessDays
from goodpush.sync import incyclist

HOME = "America/Los_Angeles"         # winter -8 h, summer (from 2026-03-08) -7 h
RIDES = pd.to_datetime(["2026-03-01T16:00Z",            # at home (-480)
                        "2026-03-10T21:00Z", "2026-03-12T21:00Z",   # Sydney (+660)
                        "2026-03-20T16:00Z"], utc=True)  # home again, summer time (-420)
OFFSETS = [-480, 660, 660, -420]


def at(*times):
    return pd.to_datetime(list(times), utc=True)


def test_between_rides_the_rider_is_where_the_last_ride_was():
    c = RiderClock(HOME, RIDES, OFFSETS)
    local = c.local(at("2026-03-05T15:00Z", "2026-03-09T15:00Z", "2026-03-11T20:00Z", "2026-03-18T20:00Z",
                       "2026-03-21T15:00Z"))
    assert [str(x) for x in local] == [
        "2026-03-05 07:00:00",     # at home, winter
        "2026-03-09 08:00:00",     # at home: the zone's summer time, no ride needed
        "2026-03-12 07:00:00",     # a Sydney morning: Sydney's day, not LA's 11th
        "2026-03-19 07:00:00",     # flown home, no ride yet: still on the last ride's (Sydney) clock
        "2026-03-21 08:00:00"]     # a ride at home again: the zone


def test_after_away_days_without_a_ride_the_zone_again():
    c = RiderClock(HOME, RIDES[1:3], OFFSETS[1:3])
    late = RIDES[2] + pd.Timedelta(days=RiderClock.AWAY_DAYS, hours=1)
    assert c.offset(at(RIDES[2] + pd.Timedelta(days=13)))[0] == 660
    assert c.offset(at(late))[0] == -420
    assert c.offset(at("2026-03-01T00:00Z"))[0] == -480            # before any ride: the zone


def test_no_rides_or_a_name_is_the_zone_and_missing_times_stay_missing():
    assert RiderClock.of("Asia/Tokyo").day(pd.Timestamp("2026-01-02T20:00Z")) == "2026-01-03"
    assert RiderClock.of(None).zone == "UTC"
    c = RiderClock(HOME, RIDES, OFFSETS)
    assert RiderClock.of(c) is c
    assert c.local(at("2026-03-11T20:00Z", None)).isna().tolist() == [False, True]


def test_today_and_a_days_midnight_follow_the_clock():
    c = RiderClock(HOME, RIDES, OFFSETS)
    assert str(c.today(pd.Timestamp("2026-03-11T20:00Z")).date()) == "2026-03-12"
    assert str(c.today(pd.Timestamp("2026-03-05T20:00Z")).date()) == "2026-03-05"
    assert c.midnight("2026-03-12") == pd.Timestamp("2026-03-11T13:00Z")
    assert c.midnight("2026-03-05") == pd.Timestamp("2026-03-05T08:00Z")
    assert incyclist.entries({"sessions": [], "today": pd.Timestamp("2026-03-12")}, c) == []


def test_the_stored_analysis_gives_the_clock(tmp_path):
    proj = type("P", (), {"processed": tmp_path, "tz": HOME})()
    assert RiderClock.load(proj).zone == HOME and not len(RiderClock.load(proj).t)
    acts = pd.DataFrame({"start_utc": RIDES.tz_localize(None), "utc_offset_min": OFFSETS})   # as analyze saves it
    store.save(acts, tmp_path, RiderClock.TABLE)
    c = RiderClock.load(proj)
    assert c.day(pd.Timestamp("2026-03-11T20:00Z")) == "2026-03-12" and RiderClock.load(proj) is c


def test_watch_rows_get_their_days_and_bedtimes_from_the_clock():
    c = RiderClock(HOME, RIDES, OFFSETS)
    s = lambda t: pd.Timestamp(t).timestamp()                                      # noqa: E731
    rows = pd.DataFrame([
        {"at": s("2026-03-11T20:00Z"), "rhr": 50},                                  # Sydney morning
        {"date": "2026-03-12", "sleep_h": 7.5, "bed_at": s("2026-03-12T11:30Z")},   # Sydney 22:30
        {"at": s("2026-03-11T18:00Z"), "hrv_reading": 60},                          # 5-min readings of a night
        {"at": s("2026-03-11T19:00Z"), "hrv_reading": 70},
        {"at": s("2026-03-05T15:00Z"), "hrv": 55}])                                 # at home
    d = WellnessDays.dated(rows, c).groupby("date").last()
    assert d.loc["2026-03-12", "rhr"] == 50 and d.loc["2026-03-12", "hrv"] == 65
    assert d.loc["2026-03-12", "bedtime_h"] == 22.5
    assert d.loc["2026-03-05", "hrv"] == 55
    assert not {"at", "bed_at", "hrv_reading"} & set(d.columns)
    assert np.isnan(WellnessDays.dated(pd.DataFrame([{"date": "2026-01-01", "rhr": 1}]), c)
                    .get("bedtime_h", pd.Series([np.nan]))).all()
