"""Daily wellness rows from intervals.icu's wellness records (saved by sync.intervals_icu.IcuPull).

Columns as the Garmin ones: rhr, hrv (night rMSSD), sleep_h, sleep_score, weight, plus spo2 and respiration where
the rider's device sends them. intervals.icu holds what the rider's watch or app sent it (Garmin, Oura, Whoop,
HRV4Training, ...), a day's value each, no sleep stages.

Merging with Garmin: Garmin wins wherever it has a value. HRV is never mixed (each device measures it its own way,
with its own normal range): intervals.icu's fills `hrv` only when there is no Garmin HRV at all.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .google_health import GoogleHealthDays


class IcuWellness:
    """The saved wellness/<year>.json files -> one row per day."""
    FIELDS = {"restingHR": "rhr", "hrv": "hrv", "sleepScore": "sleep_score", "weight": "weight",
              "spO2": "spo2", "respiration": "respiration"}
    RANGES = (("sleep_h", 1, 16), ("rhr", 25, 120), ("hrv", 5, 300), ("sleep_score", 0, 100),
              ("weight", 30, 200), ("spo2", 70, 100), ("respiration", 5, 40))

    @classmethod
    def load(cls, folder: str | Path) -> pd.DataFrame:
        """daily rows (index date) from folder/wellness/*.json; empty when nothing is synced."""
        d = Path(folder) / "wellness"
        recs = [r for f in (sorted(d.glob("????.json")) if d.exists() else [])
                for r in json.loads(f.read_text(encoding="utf-8"))]
        cols = [*cls.FIELDS.values(), "sleep_h"]
        if not recs:
            return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], name="date"), dtype=float)
        df = pd.DataFrame(recs)
        out = pd.DataFrame({c: pd.to_numeric(df[k], errors="coerce") if k in df else np.nan
                            for k, c in cls.FIELDS.items()})
        out["sleep_h"] = pd.to_numeric(df["sleepSecs"], errors="coerce") / 3600 if "sleepSecs" in df else np.nan
        out.index = pd.DatetimeIndex(pd.to_datetime(df["id"], errors="coerce"), name="date")
        out = out[out.index.notna()]
        for c, lo, hi in cls.RANGES:
            out[c] = out[c].where(out[c].between(lo, hi))
        out = out.groupby(level=0).last().dropna(how="all").sort_index()   # (a day saved twice: the newer)
        return out[cols]

    @staticmethod
    def merge(garmin: pd.DataFrame, icu: pd.DataFrame) -> pd.DataFrame:
        """Garmin wins per value; intervals.icu fills the gaps (HRV only without any Garmin HRV)."""
        return GoogleHealthDays.merge(garmin, icu)
