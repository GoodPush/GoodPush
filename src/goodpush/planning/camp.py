"""Days you ride somewhere else for a while (a cycling holiday, a training camp): you say how long and in which zone,
the plan keeps those rides and works around them.

PlanState "camp" {day: {"zone", "minutes", "note"}}. A camp day's ride is fixed, like a race: no intervals, no rest
day of the plan's. The rest of the plan follows it:
* a week with camp days has the camp's hours, plus the week's usual hours for the days that are left of it
* what the camp does to your form is your choice: the days before it aren't emptied to make up for it
* the days after it are recovery, as deep as the camp went (`recover`): the form you come home with sets the full rest
  days and how long riding stays easy (nothing hard, no tests), at EARLY_SHARE and then LATE_SHARE of your usual
  hours. Overreaching pays off only with the rest after it, and takes about one to two weeks to clear. A camp to come
  is projected from its rides; one ridden counts as it was ridden, so a harder one gets more rest. The mornings
  (readiness.sustained) can make it longer, never shorter
* a day or two left out in the middle of a camp are rest days
* camp weeks don't count as what you usually ride (VolumeRamp): the build-up goes on from the weeks before
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .load import LoadModel
from .workouts import EASY, Workout, WorkoutLibrary

# zone: (what the app calls it, band as a fraction of FTP). "z2_high" ends at LT1 (0.75)
CAMP_ZONES = {
    "z1": ("Z1 – very easy", EASY["recovery"]),
    "z2": ("Z2 – endurance", EASY["endurance"]),
    "z2_high": ("Upper Z2 – hills, brisk groups", (.65, .75)),
    "z3": ("Z3 – tempo", (.76, .85)),
}
CAMP_TITLES = {"z1": "Easy ride", "z2": "Endurance", "z2_high": "Upper Z2 ride", "z3": "Tempo ride"}
LONG_FROM = 150              # minutes from which an endurance ride is a long one


class Camp:
    """Your camp days and what the planner asks about them."""
    MINUTES = (30.0, 480.0)  # a day's riding, least and most
    GAP_DAYS = 2             # days between two stretches that still make one camp (a rest day in the middle)
    REST_FORM, REST_MAX = 20.0, 4      # a full rest day per this much form (TSB) below 0, at most so many
    REST_DAYS_EVERY, REST_BY_LENGTH = 5, 2       # ... at least one per 5 days ridden (travel, sleep), at most 2 so
    EASY_FORM, EASY_MAX = 6.0, 14      # a day of recovery (rest days among them) per this much form below 0
    EASY_BY_LENGTH = 7       # ... at least as many as you rode, up to this
    LONG_RECOVERY = 7        # days from which a recovery makes its weeks recovery weeks
    EARLY_DAYS = 7           # of the recovery: the first days at EARLY_SHARE of your usual hours, then LATE_SHARE
    EARLY_SHARE, LATE_SHARE = 0.5, 0.7
    FORM_DAYS = 14           # for this long after a camp, form isn't blamed on the days before it

    def __init__(self, days: dict | None = None):
        self.days = dict(days or {})
        self.start, self.end = self.stretches()
        self.form = np.zeros(len(self.end))                # form (TSB) you come home with, per camp (`recover`)
        self.rest = self.easy = np.zeros(len(self.end), int)     # full rest days / days of recovery after each

    @classmethod
    def of(cls, state: dict, daily: pd.DataFrame, today: pd.Timestamp, load: LoadModel | None = None) -> Camp:
        """the plan state's camps with the recovery each one needs."""
        camp = cls(state.get("camp"))
        if camp.days:
            camp.recover(daily, today, load or LoadModel(), state.get("manual_plan") or {})
        return camp

    def recover(self, daily: pd.DataFrame, today: pd.Timestamp, load: LoadModel, mine: dict) -> None:
        """Sets `form`, `rest` and `easy` per camp. Days before `today` as ridden (`daily`); from today on the camp's
        rides (`mine`: as you changed them) and, between camps, a steady load."""
        past = daily.loc[:today - pd.Timedelta(days=1), ["tss", "ctl", "atl"]].fillna(0.0)
        ctl, atl = (float(past[c].iloc[-1]) if len(past) else 0.0 for c in ("ctl", "atl"))
        ahead = pd.date_range(today, max(self.end[-1], today))
        rides = {d: self.planned_tss(d, mine) for d in ahead if d in self}          # (a camp's days)
        tss = pd.Series(ctl, ahead)
        tss.update(pd.Series(rides, dtype=float))
        c, a = load.project(tss, ctl, atl)
        form = pd.concat([past["ctl"] - past["atl"], pd.Series(c - a, ahead)])
        days = pd.DatetimeIndex(sorted(self.days))
        rode = pd.concat([past["tss"], pd.Series(rides, dtype=float)]).reindex(days).fillna(0.0).to_numpy() > 0
        ridden = np.bincount(self.end.searchsorted(days), rode, minlength=len(self.end)).astype(int)
        self.form = np.where(ridden > 0, form.reindex(self.end).fillna(0.0), 0.0)
        deep = np.maximum(-self.form, 0.0)
        self.rest = np.clip(np.maximum(np.rint(deep / self.REST_FORM),
                                       np.minimum(ridden // self.REST_DAYS_EVERY, self.REST_BY_LENGTH)),
                            0, self.REST_MAX).astype(int)
        self.easy = np.clip(np.maximum(np.ceil(deep / self.EASY_FORM), np.minimum(ridden, self.EASY_BY_LENGTH)),
                            self.rest, self.EASY_MAX).astype(int)

    def planned_tss(self, d: pd.Timestamp, mine: dict) -> float:
        own = mine.get(str(d.date()))
        return (Workout.from_dict(str(d.date()), own) if own else self.ride(d)).tss()

    def __contains__(self, d) -> bool:
        return str(pd.Timestamp(d).date()) in self.days

    def stretches(self) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
        """first and last day of each camp (days at most GAP_DAYS apart belong together)."""
        days = pd.DatetimeIndex(sorted(self.days))
        new = np.r_[True, np.diff(days) > pd.Timedelta(days=self.GAP_DAYS + 1)][:len(days)]
        return days[new], days[np.r_[new[1:], True][:len(days)]]

    @classmethod
    def entry(cls, zone: str, hours: float, note: str = "") -> dict:
        """a camp day as it is saved."""
        if zone not in CAMP_ZONES:
            raise ValueError(f"no zone '{zone}'")
        lo, hi = cls.MINUTES
        minutes = float(hours) * 60
        if not lo <= minutes <= hi:
            raise ValueError(f"hours a day: {lo / 60:g} to {hi / 60:g}")
        return {"zone": zone, "minutes": int(round(minutes / 5) * 5), "note": str(note)[:80]}

    def minutes(self, d) -> float:
        return float(self.days[str(pd.Timestamp(d).date())]["minutes"])

    def ride(self, d: pd.Timestamp) -> Workout:
        """the camp ride on `d`, locked: the plan never changes it."""
        c = self.days[str(pd.Timestamp(d).date())]
        return replace(self.session(d, c["zone"], c["minutes"]), note=c.get("note", ""), locked=True)

    @staticmethod
    def session(d: pd.Timestamp, zone: str, minutes: float) -> Workout:
        kind = "recovery" if zone == "z1" else "tempo" if zone == "z3" else \
            "long" if minutes >= LONG_FROM else "endurance"
        w = WorkoutLibrary.easy(d, kind if kind in EASY else "endurance", minutes, CAMP_ZONES[zone][1])
        steps = [replace(s, name="Tempo") if zone == "z3" and s.kind == "active" else s for s in w.steps]
        return replace(w, type=kind, title=f"{CAMP_TITLES[zone]} {WorkoutLibrary.duration(w.minutes)}", steps=steps)

    @classmethod
    def zones(cls) -> dict:
        """{zone: its name and TSS an hour} for the app's choice."""
        day = pd.Timestamp("2000-01-01")
        return {k: {"label": label, "tss_h": round(cls.session(day, k, 240).tss() / 4, 1)}
                for k, (label, _) in CAMP_ZONES.items()}

    def weeks(self) -> pd.DatetimeIndex:
        """the Mondays of the weeks with camp days."""
        d = pd.DatetimeIndex(sorted(self.days))
        return (d - pd.to_timedelta(d.day_of_week, unit="D")).unique()

    def settling(self, d: pd.Timestamp) -> bool:
        """`d` is in the recovery after a camp (or a day left out in one): nothing hard, no tests."""
        after = (pd.Timestamp(d) - self.end).days
        return self.between(d) or bool(((after > 0) & (after <= self.easy)).any()) and d not in self

    def resting(self, d: pd.Timestamp) -> bool:
        """`d` is a full rest day: the first ones after a camp, or one left out in it."""
        after = (pd.Timestamp(d) - self.end).days
        return self.between(d) or bool(((after > 0) & (after <= self.rest)).any()) and d not in self

    def between(self, d: pd.Timestamp) -> bool:
        return d not in self and bool(((self.start < d) & (d < self.end)).any())

    def share(self, d: pd.Timestamp) -> float:
        """how much of a usual day's riding `d` gets from the plan: none on camp and rest days, less in a recovery."""
        if d in self or self.resting(d):
            return 0.0
        if not self.settling(d):
            return 1.0
        after = (pd.Timestamp(d) - self.end).days
        return self.EARLY_SHARE if after[after > 0].min() <= self.EARLY_DAYS else self.LATE_SHARE

    def recovery_weeks(self, dt: pd.DataFrame) -> None:
        """The season's day table (Season.day_table) with the camps' recoveries in it, in place: a week with most of its
        days in a recovery of LONG_RECOVERY days or more is a recovery week (a shorter one only eases its days). The
        count of loading weeks starts again after it: one the season has in the two weeks after isn't needed."""
        if not self.days or not len(dt):
            return
        monday = dt.index - pd.to_timedelta(dt.index.day_of_week, unit="D")
        long = self.easy >= self.LONG_RECOVERY
        end = self.end[long]
        over = end + pd.to_timedelta(self.easy[long], unit="D")
        soon = (monday.to_numpy()[:, None] > over.to_numpy()) & \
            (monday.to_numpy()[:, None] <= (over + pd.Timedelta(days=14)).to_numpy())
        inside = (dt.index.to_numpy()[:, None] > end.to_numpy()) & (dt.index.to_numpy()[:, None] <= over.to_numpy())
        dt.loc[soon.any(1), "recovery"] = False
        days = pd.Series(inside.any(1), dt.index)
        dt.loc[(days.groupby(monday).sum() >= 4).reindex(monday).to_numpy(), "recovery"] = True

    def after(self, d) -> dict:
        """the camp `d` is in, for the app: the form you come home with, rest days and easy days after it."""
        i = int(self.end.searchsorted(pd.Timestamp(d)))
        return {"form": round(float(self.form[i])), "rest": int(self.rest[i]), "easy": int(self.easy[i] - self.rest[i])}

    def form_from(self, dates: pd.DatetimeIndex) -> np.ndarray:
        """per morning in `dates`: the first day whose riding the plan may change for that morning's form, as a
        datetime64 (NaT: any day) - on a camp's mornings and for FORM_DAYS after it, the camp's first day."""
        out = np.full(len(dates), np.datetime64("NaT", "ns"))
        if not len(self.start):
            return out
        k = self.start.searchsorted(dates, side="left") - 1          # the last camp that began before that day
        on = (k >= 0) & ((dates - self.end[np.maximum(k, 0)]).days <= self.FORM_DAYS)
        out[on] = self.start.to_numpy("datetime64[ns]")[k[on]]
        return out
