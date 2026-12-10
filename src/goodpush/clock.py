"""The rider's clock: the local time of any moment, so every kind of data (rides, sleep, HRV, resting HR, the plan's
today) is on one time zone, and that zone follows the rider when they travel.

Each ride knows its own local time where the source or the ride file says it (io.strava.LocalStart). A ride whose
offset is [athlete] timezone's at that moment was ridden at home: the clock is that zone, summer time included.
A ride with another offset was ridden away: the rider is where their last ride was until a later ride says
otherwise, for at most AWAY_DAYS; after that without a ride, the zone again. A night after flying home, before
the first ride there, still counts on the zone of the last ride.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class RiderClock:
    """[athlete] timezone and the rides' own offsets (minutes, local - UTC; NaN where a ride has none)."""
    AWAY_DAYS = 14
    TABLE = "activities"          # the processed activities: start_utc, utc_offset_min (analyze.build_activities)
    OFFSET = "utc_offset_min"
    _loaded: dict = {}            # processed folder -> (the table's stamp, RiderClock)

    def __init__(self, zone: str | None = "UTC", starts=(), offsets=()):
        self.zone = zone or "UTC"
        t = self.utc(starts)
        off = np.asarray(offsets, dtype=float) if len(t) else np.zeros(0)
        ok = ~t.isna() & np.isfinite(off)
        t, off = t[ok], off[ok]
        order = np.argsort(t.asi8, kind="stable")
        self.t, self.off = t.asi8[order], off[order]
        self.away = self.off != self.home(t[order])          # rides with another offset than the zone's then

    @classmethod
    def of(cls, clock: RiderClock | str | None) -> RiderClock:
        """a clock as it is; a time zone's name (or None: UTC) as a clock without rides"""
        return clock if isinstance(clock, RiderClock) else cls(clock)

    @classmethod
    def from_activities(cls, acts: pd.DataFrame | None, zone: str | None) -> RiderClock:
        if acts is None or not len(acts) or cls.OFFSET not in acts or "start_utc" not in acts:
            return cls(zone)
        return cls(zone, acts["start_utc"], pd.to_numeric(acts[cls.OFFSET], errors="coerce"))

    @classmethod
    def load(cls, proj) -> RiderClock:
        """the clock of the stored analysis (re-read only when it changes); the zone alone before the first one"""
        from .io import store
        folder = Path(proj.processed)
        files = [p for p in (folder / f"{cls.TABLE}.parquet", folder / f"{cls.TABLE}.csv.gz") if p.exists()]
        stamp = (proj.tz, *(p.stat().st_mtime_ns for p in files))
        hit = cls._loaded.get(folder)
        if hit and hit[0] == stamp:
            return hit[1]
        acts = store.load(folder, cls.TABLE) if files else None
        if acts is not None and "start_utc" in acts:
            acts["start_utc"] = pd.to_datetime(acts["start_utc"], utc=True, errors="coerce")   # stored without a zone
        clock = cls.from_activities(acts, proj.tz)
        cls._loaded[folder] = (stamp, clock)
        return clock

    # --- moments ---------------------------------------------------------------------------------
    @staticmethod
    def utc(times) -> pd.DatetimeIndex:
        """times (with a zone, or without one: UTC) as a UTC index; NaT where there is none"""
        s = times if isinstance(times, (pd.Series, pd.DatetimeIndex)) else pd.Series(list(times), dtype=object)
        return pd.DatetimeIndex(pd.to_datetime(s, utc=True, errors="coerce")).as_unit("ns")   # (asi8 in ns)

    @staticmethod
    def from_unix(seconds) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(pd.to_datetime(np.asarray(seconds, dtype=float), unit="s", utc=True)).as_unit("ns")

    def home(self, t: pd.DatetimeIndex) -> np.ndarray:
        """the zone's offset (minutes) at each moment"""
        return np.asarray((t.tz_convert(self.zone).tz_localize(None) - t.tz_localize(None))
                          / pd.Timedelta(minutes=1), dtype=float)

    def offset(self, times) -> np.ndarray:
        """the rider's offset from UTC (minutes) at each moment; NaN where there is no time"""
        t = self.utc(times)
        home = self.home(t)
        if not len(self.t):
            return home
        i = np.searchsorted(self.t, t.asi8, side="right") - 1          # the last ride at or before
        j = np.clip(i, 0, None)
        recent = (i >= 0) & (t.asi8 - self.t[j] <= self.AWAY_DAYS * 86400 * 10**9)
        return np.where(recent & self.away[j] & ~t.isna(), self.off[j], home)

    def local(self, times, own=None) -> pd.DatetimeIndex:
        """the local times, without a zone; `own`: offsets (minutes) that know better where they are given (a ride's
        own), NaN for the clock's"""
        t = self.utc(times)
        off = self.offset(t)
        if own is not None:
            own = np.asarray(own, dtype=float)
            off = np.where(np.isfinite(own), own, off)
        return t.tz_localize(None) + pd.to_timedelta(off, unit="min")

    def days(self, times) -> pd.DatetimeIndex:
        return self.local(times).normalize()

    def day(self, when) -> str:
        """one moment's local day, YYYY-MM-DD"""
        return str(self.days([when])[0].date())

    def today(self, now: pd.Timestamp | None = None) -> pd.Timestamp:
        return self.days([now if now is not None else pd.Timestamp.now(tz="UTC")])[0]

    def midnight(self, day) -> pd.Timestamp:
        """the start of a local day, in UTC"""
        t = pd.Timestamp(day).tz_localize("UTC")
        guess = t - pd.Timedelta(minutes=float(self.offset([t])[0]))
        return t - pd.Timedelta(minutes=float(self.offset([guess])[0]))
