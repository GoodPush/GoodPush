"""Why fitness rose or fell over a stretch: your training, or something it doesn't explain.

Fitness is the physiological model's: the mean of log CP, LT1 and MAP, in %. Each day the model moves it by three
things that add up exactly (physio.model PhysioModel.step):

* training: the gains your riding brought less detraining. Fewer hours show up here;
* unexplained: the weekly change the model needs beyond training to match what you rode (sleep, stress, illness,
  overreaching, a measurement that is off - and whatever the model gets wrong about training);
* drift: the slow change of the detrained floors over the years (age, health).

So load and hours are taken out of the unexplained part by the model, not by a correlation between lines that all move
together. What the unexplained part *is* the model can't say: only signs beside it (HRV, resting heart rate, days
marked sick, breaks) can, and those are hints. `possible overreaching` therefore needs a held load, fitness short of
what the training should have given, and a body sign.

How sure: the unexplained change's own size in the model (its prior sd) over the stretch. One stretch's data narrow
it little, so it is used as it is, on the careful side; an unexplained change within it isn't read as anything.
n = 1, observational: a reading, not a diagnosis, and the plan doesn't use it.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .dips import KnownFacts


class FitnessChange:
    """What moved fitness over any stretch (`of`). `states`: the model's daily states with COLUMNS (`parts`, saved by
    PhysioRun); `daily`: the daily table (hours, hrv_z, rhr_z); `breaks`: the training breaks (dips.json: start, end,
    days, cause); `ill`: the days you were ill."""
    TRAINING, UNEXPLAINED, DRIFT, VARIANCE = "fit_training", "fit_unexplained", "fit_drift", "fit_unexplained_var"
    COLUMNS = (TRAINING, UNEXPLAINED, DRIFT, VARIANCE)   # % a day (from its morning to the next); the last one %^2
    FITNESS = ("cp", "lt1", "map")
    MIN_DAYS = 14                     # a shorter stretch isn't read: the unexplained change comes by the week
    STEADY_PER_WEEK = 0.2             # %: fitness moving less than this a week is steady (PlateauReview.STALL_PER_WEEK)
    USUAL_DAYS, MIN_USUAL_DAYS = 84, 56   # your usual hours: the weeks before the stretch
    LESS_SHARE = 0.85                 # riding under this share of them is riding less
    BODY_OFF = 0.5                    # HRV / resting HR this many SDs off (Slump.LIFT_OFF)
    BODY_DAYS, BODY_MIN = 28, 7       # ... on average over the stretch's last days, with this many readings
    BREAK_SHARE = 0.25                # breaks on this share of the days: time off
    MAIN_SHARE = 0.5                  # a part is the reason when it is at least this share of the whole change
    TITLES = {"rose_training": "Your training lifted it", "rose_unexplained": "Up more than your training explains",
              "steady": "Steady", "rode_less": "You rode less", "less_stimulus": "Your training didn't hold it",
              "time_off": "Time off the bike", "illness": "Illness", "overreaching": "Possible overreaching",
              "not_responding": "Not responding to your training", "drift": "A slow change over the years",
              "unclear": "No clear single reason"}

    def __init__(self, states: pd.DataFrame, daily: pd.DataFrame, breaks: list[dict] | None = None, ill=()):
        self.states, self.daily = states, daily
        self.breaks = [b for b in breaks or [] if b.get("start") and b.get("end")]
        self.ill = pd.DatetimeIndex(sorted(set(pd.to_datetime(list(ill)))))

    @classmethod
    def load(cls, proj) -> FitnessChange | None:
        """from the athlete folder's files; None before a fit with the parts (made by the next update)."""
        from .physio import PhysioRun
        try:
            states = pd.read_parquet(proj.processed / PhysioRun.STATES)
            daily = pd.read_parquet(proj.processed / "daily.parquet")
        except (OSError, ValueError):
            return None
        if not set(cls.COLUMNS) <= set(states):
            return None
        breaks = cls.read(proj.processed / "dips.json").get("dips")
        episodes = (cls.read(proj.reports / "results.json").get("illness") or {}).get("episodes") or []
        ill = [d for e in episodes if e.get("onset")
               for d in pd.date_range(e["onset"], max(e.get("comeback_note") or e["onset"], e["onset"]))]
        return cls(states, daily, breaks, [*ill, *KnownFacts.of(proj.root, proj.processed).sick])

    @staticmethod
    def read(path) -> dict:
        try:
            return json.loads(path.read_text(encoding="utf-8")) or {}
        except (OSError, ValueError):
            return {}

    @classmethod
    def log_fitness(cls, x):
        """the mean log of FITNESS for one day's states x (jax)."""
        import jax.numpy as jnp
        from ..physio.model import PhysioModel
        c = PhysioModel.capacity(x)
        return sum(jnp.log(c[k]) for k in cls.FITNESS) / len(cls.FITNESS)

    @classmethod
    def parts(cls, model, z) -> pd.DataFrame:
        """each data day's change in fitness by part (COLUMNS), for one parameter vector: the states' changes through
        fitness' slope that day. A week's unexplained change comes in equal parts on its days, so a day's variance is
        its share of the week's: whole weeks add up to the model's own."""
        import jax
        import jax.numpy as jnp
        from ..physio.model import NOISE_SD, NOISE_WEEKS, TRAINED, PhysioModel
        z = jnp.asarray(z)
        p, a, n = model.spec.unpack(z), model.arrays, model.T
        X, _, end = model.simulate(z)
        slope = 100 * np.asarray(jax.vmap(jax.grad(cls.log_fitness))(X))
        change = np.diff(np.asarray(X), axis=0, append=np.asarray(end[0])[None])
        drift = np.asarray(TRAINED * jnp.exp(-p["log_tau"]) * PhysioModel.drift(p, a))[:n]
        noise = np.asarray(PhysioModel.noise(p, a))[:n]
        size = np.asarray(a["noise_size"])[:n] * NOISE_SD * np.sqrt(NOISE_WEEKS)
        return pd.DataFrame({cls.TRAINING: (slope * (change - noise)).sum(axis=1),
                             cls.UNEXPLAINED: (slope * (noise - drift)).sum(axis=1),
                             cls.DRIFT: (slope * drift).sum(axis=1),
                             cls.VARIANCE: 7 * NOISE_WEEKS * ((slope * size) ** 2).sum(axis=1)},
                            index=pd.DatetimeIndex(model.data.days, name="date"))

    def of(self, start, end) -> dict:
        """the days start..end (cut to the model's): {start, end, days, change, training, unexplained, drift, give (the
        unexplained part's give or take), hours, usual_hours, reading, title, why}; reading None when it's too short."""
        s = self.states.loc[pd.Timestamp(start):pd.Timestamp(end), list(self.COLUMNS)].dropna()
        if len(s) < self.MIN_DAYS:
            return {"reading": None, "days": len(s), "min_days": self.MIN_DAYS}
        a, b = s.index[0], s.index[-1]
        training, unexplained, drift, var = (float(v) for v in s.sum())
        hours, usual = self.hours(a, b)
        out = {"start": str(a.date()), "end": str(b.date()), "days": len(s), "change": training + unexplained + drift,
               "training": training, "unexplained": unexplained, "drift": drift, "give": float(np.sqrt(var)),
               "hours": hours, "usual_hours": usual}
        reading = self.reading(out, self.off_days(a, b), self.ill_in(a, b), self.body(b, a))
        why = self.why(reading, out, a, b)
        return {**{k: round(v, 2) if isinstance(v, float) else v for k, v in out.items()},
                "reading": reading, "title": self.TITLES[reading], "why": why}

    def reading(self, r: dict, off: float, ill: bool, body: list[str]) -> str:
        """which of TITLES. off: the share of the days in training breaks; ill: ill in it; body: the body's signs."""
        steady = self.STEADY_PER_WEEK * r["days"] / 7
        change, training, extra = r["change"], r["training"], r["unexplained"]
        if change > steady:
            return "rose_unexplained" if extra > max(r["give"], training) else "rose_training"
        if extra < -r["give"] and extra <= min(training, r["drift"]):    # short of what the training should have given
            if ill:
                return "illness"
            return "overreaching" if body and not self.less(r) and off < self.BREAK_SHARE else "not_responding"
        if change >= -steady:
            return "steady"
        if training <= self.MAIN_SHARE * change and training <= r["drift"]:
            if off >= self.BREAK_SHARE:
                return "illness" if ill else "time_off"
            return "rode_less" if self.less(r) else "less_stimulus"
        return "drift" if r["drift"] <= min(self.MAIN_SHARE * change, extra) else "unclear"

    def why(self, reading: str, r: dict, a: pd.Timestamp, b: pd.Timestamp) -> list[str]:
        """the reading's reasons, in plain words."""
        lines = []
        if r["usual_hours"]:
            lines.append(f"{r['hours']:.1f} h a week, against {r['usual_hours']:.1f} h in the 12 weeks before")
        if reading in ("overreaching", "not_responding"):
            lines.append("Fitness came out lower than this training usually gives you")
        if reading == "not_responding":
            lines.append("Could be poor sleep, stress, fatigue or a power meter that reads low: the model can't tell which")
        if reading == "less_stimulus":
            lines.append("Too little hard riding, or hours below what your fitness needs, to make up for detraining")
        if reading == "unclear":
            lines.append("What training doesn't explain is within its usual ups and downs, or several parts add up")
        if self.ill_in(a, b):
            lines.append("You were ill during it")
        elif self.off_days(a, b) >= self.BREAK_SHARE:
            lines.append("Training breaks on a good part of its days")
        return lines + self.body(b, a)

    def less(self, r: dict) -> bool:
        """riding less than usual (False without a usual)."""
        return bool(r["usual_hours"]) and r["hours"] < self.LESS_SHARE * r["usual_hours"]

    def hours(self, a: pd.Timestamp, b: pd.Timestamp) -> tuple[float | None, float | None]:
        """hours a week over a..b, and over the USUAL_DAYS before (None without MIN_USUAL_DAYS of them)."""
        if "hours" not in self.daily:
            return None, None
        h = self.daily["hours"].fillna(0.0)
        day = pd.Timedelta(days=1)
        before = h.loc[a - self.USUAL_DAYS * day:a - day]
        now = h.loc[a:b]
        return (7 * float(now.mean()) if len(now) else None,
                7 * float(before.mean()) if len(now) and len(before) >= self.MIN_USUAL_DAYS else None)

    def ill_in(self, a: pd.Timestamp, b: pd.Timestamp) -> bool:
        return bool(((self.ill >= a) & (self.ill <= b)).any()) or any(
            q.get("cause") == "illness" and pd.Timestamp(q["start"]) <= b and pd.Timestamp(q["end"]) >= a
            for q in self.breaks)

    def off_days(self, a: pd.Timestamp, b: pd.Timestamp) -> float:
        """the share of the days a..b inside a training break."""
        days = [(min(pd.Timestamp(q["end"]), b) - max(pd.Timestamp(q["start"]), a)).days + 1 for q in self.breaks]
        return sum(max(d, 0) for d in days) / ((b - a).days + 1)

    def body(self, end: pd.Timestamp, start: pd.Timestamp) -> list[str]:
        """the body's signs over the stretch's last BODY_DAYS, in words: HRV low, resting HR high for you."""
        d = self.daily.loc[max(start, end - pd.Timedelta(days=self.BODY_DAYS - 1)):end]
        out = []
        for col, sign, words in (("hrv_z", -1, "HRV below your normal"), ("rhr_z", 1, "Resting heart rate above your normal")):
            x = d[col].dropna() if col in d else pd.Series(dtype=float)
            if len(x) >= self.BODY_MIN and sign * float(x.mean()) >= self.BODY_OFF:
                out.append(words)
        return out
