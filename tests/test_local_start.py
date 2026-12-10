"""Each activity goes on its own local day (io.strava.LocalStart): the source's local start, else the ride file's
time zone, else [athlete] timezone."""
import numpy as np
import pandas as pd

from goodpush.clock import RiderClock
from goodpush.io.fit import FIT_EPOCH_OFFSET, read_activity
from goodpush.io.fit_workout import _Writer
from goodpush.io.strava import API_COLUMNS, LocalStart, load_api_table_file
from goodpush.sync.garmin import export_summary, garmin_activity_row
from goodpush.sync.intervals_icu import IcuPull
from goodpush.sync.strava import activity_row


def test_offset_from_each_source_format():
    assert LocalStart.offset_min("2026-01-02T18:44:58", "2026-01-03T02:44:58Z") == -480      # intervals.icu
    assert LocalStart.offset_min("2026-01-03T13:44:58Z", "2026-01-03T02:44:58Z") == 660      # Strava: "Z" on local
    assert LocalStart.offset_min("2026-01-03 08:14:58", "2026-01-03T02:44:58Z") == 330       # Garmin, half hours
    assert LocalStart.offset_min("", "2026-01-03T02:44:58Z") is None
    assert LocalStart.offset_min("2026-01-03T02:51:58", "2026-01-03T02:44:58Z") is None      # 7 min: no zone
    assert LocalStart.offset_min("2026-01-05T02:44:58", "2026-01-03T02:44:58Z") is None      # 2 days: no zone


def test_rides_in_different_zones_keep_their_own_days():
    """rides at the same moment in three time zones, [athlete] timezone left at UTC: each on its own local day"""
    acts = pd.DataFrame({
        "start_utc": pd.to_datetime(["2026-01-03T02:00:00Z", "2026-01-02T23:30:00Z", "2026-01-02T23:30:00Z",
                                     "2026-03-02T23:30:00Z"], utc=True),
        "utc_offset_min": [-480, 600, np.nan, 9999],               # LA evening, Sydney morning, from the file, none
        "fit_utc_offset_min": [np.nan, np.nan, 120, np.nan]})
    own = LocalStart.known(acts)
    assert list(own.fillna(0)) == [-480, 600, 120, 0]
    local = RiderClock("UTC", acts["start_utc"], own).local(acts["start_utc"], own=own)
    assert [str(d.date()) for d in local.normalize()] == ["2026-01-02", "2026-01-03", "2026-01-03", "2026-03-02"]
    assert str(local[0]) == "2026-01-02 18:00:00"


def test_source_rows_carry_the_offset():
    icu = {"id": "a", "type": "Ride", "start_date": "2026-01-03T02:44:58Z", "start_date_local": "2026-01-02T18:44:58"}
    assert IcuPull.row(icu)[LocalStart.COLUMN] == -480
    strava = {"id": 1, "start_date": "2026-01-03T02:44:58Z", "start_date_local": "2026-01-03T13:44:58Z"}
    assert activity_row(strava)[LocalStart.COLUMN] == 660
    garmin = {"activityId": 1, "startTimeGMT": "2026-01-03 02:44:58", "startTimeLocal": "2026-01-03 03:44:58"}
    assert garmin_activity_row(garmin)[LocalStart.COLUMN] == 60
    ms = pd.Timestamp("2026-01-03 02:44:58").value // 10**6
    export = export_summary({"activityId": 1, "startTimeGmt": ms, "startTimeLocal": ms - 5 * 3600 * 1000})
    assert garmin_activity_row(export)[LocalStart.COLUMN] == -300


def test_a_table_written_before_the_column_falls_back(tmp_path):
    p = tmp_path / "t.csv"
    pd.DataFrame([{"id": "x", "start_utc": "2026-01-03T02:44:58Z"}]).to_csv(p, index=False)
    df = load_api_table_file(p)
    assert list(df.columns[:len(API_COLUMNS)]) == API_COLUMNS and df[LocalStart.COLUMN].isna().all()
    assert str(RiderClock("America/Los_Angeles").days(df["start_utc"])[0].date()) == "2026-01-02"


def test_fit_activity_local_timestamp(tmp_path):
    t = int(pd.Timestamp("2026-01-03T02:44:58Z").timestamp()) - FIT_EPOCH_OFFSET
    w = _Writer()
    w.message(20, [(253, "uint32", t, None), (7, "uint16", 200, None)])
    w.message(34, [(253, "uint32", t + 3600, None), (5, "uint32", t + 3600 - 7 * 3600, None)])
    p = tmp_path / "ride.fit"
    p.write_bytes(w.bytes())
    assert read_activity(p)["utc_offset_min"] == -420
    w = _Writer()
    w.message(20, [(253, "uint32", t, None), (7, "uint16", 200, None)])
    p.write_bytes(w.bytes())
    assert read_activity(p)["utc_offset_min"] is None
