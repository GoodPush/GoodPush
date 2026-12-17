"""Which lags of training load do the morning markers follow? A sweep over lags, then several lags together.

Readiness takes out of each morning marker what the training of the days before explains (planning.readiness.
LoadResponse). This check is how its lags were chosen, and re-checks them on any rider's days. For each marker, out of
sample on the same mornings:
* the sweep: its R² on the strain at each lag in TAUS alone (exponential: a day's weight 1 / e that many days later);
* yesterday's lag alone (TAU 1 day: LoadResponse until 2026-12-15), the best single lag (picked on each fold's training
  days only, so the pick is tested too), the exponential lags in SET together;
* day by day: each of the last LoadResponse.LAGS days its own weight, the load signed (above and below usual) and above
  usual only (what LoadResponse uses: a linear fit of signed load reads days off the bike as the reason a marker is
  low), with the weights of the latter per 100 TSS.
Several lags at once are fitted as ridge on standardised columns (neighbouring lags are near copies of each other, so
their weights can't be read one by one). Blocked time folds with a purge. n = 1 and observational: which lags explain
the markers on this rider's days, not a law.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..planning.readiness import LoadResponse


class LagSweep:
    """`daily`: the analysis' daily table (tss and the markers' z-scores)."""
    TAUS = (0.5, 1, 2, 3, 5, 7, 10, 14, 21, 28, 42, 56)
    SET = (1, 3, 7, 28)
    MARKERS = ("hrv_z", "rhr_z", "body_battery_max_z", "sleep_score_z", "sleep_h_z", "stress_z")
    FOLDS, PURGE = 8, 28
    MIN_DAYS = 120

    def __init__(self, daily: pd.DataFrame):
        self.d = daily
        exp = pd.DataFrame({f"tau{t}": LoadResponse.strain_at(daily, t) for t in sorted(set(self.TAUS) | set(self.SET))})
        usual = daily["tss"].fillna(0.0).rolling(LoadResponse.USUAL_DAYS, min_periods=LoadResponse.USUAL_DAYS // 3) \
            .mean().shift(1)
        signed = pd.DataFrame({f"signed{k}": (daily["tss"].fillna(0.0).shift(k) - usual) / 100
                               for k in range(1, LoadResponse.LAGS + 1)})
        above = LoadResponse.lags_of(daily)
        above.columns = [f"above{k}" for k in above.columns]
        self.S = pd.concat([exp, signed, above], axis=1)

    def days(self, col: str) -> pd.Index:
        """the mornings with the marker and every lag"""
        if col not in self.d:
            return self.d.index[:0]
        ok = self.d[col].notna() & self.S.notna().all(axis=1)
        return self.d.index[ok.to_numpy()]

    def best(self, X: pd.DataFrame, y: np.ndarray) -> str:
        """the single exponential lag that fits these days best"""
        cols = [f"tau{t}" for t in self.TAUS]
        sse = [np.sum((y - LoadResponse.predict(LoadResponse.fit(X[[c]].to_numpy(), y), X[[c]].to_numpy())) ** 2)
               for c in cols]
        return cols[int(np.argmin(sse))]

    def oos(self, col: str, cols: list | None) -> tuple[float, list]:
        """out-of-sample R² of the marker on the columns `cols` (None: the best single lag, picked on each fold's
        training days), and the columns each fold used"""
        days = self.days(col)
        if len(days) < self.MIN_DAYS:
            return float("nan"), []
        y, X = self.d.loc[days, col].to_numpy(float), self.S.loc[days]
        pred, picks = np.full(len(days), np.nan), []
        for train, test in LoadResponse.folds(len(days), self.FOLDS, self.PURGE):
            if train.sum() < self.MIN_DAYS // 2:
                continue
            use = cols if cols is not None else [self.best(X[train], y[train])]
            picks.append(use[0])
            pred[test] = LoadResponse.predict(LoadResponse.fit(X[use].to_numpy()[train], y[train]),
                                              X[use].to_numpy()[test])
        ok = np.isfinite(pred)
        sst = np.sum((y[ok] - y[ok].mean()) ** 2)
        return (float(1 - np.sum((y[ok] - pred[ok]) ** 2) / sst) if ok.any() and sst > 0 else float("nan")), picks

    def weights(self, col: str) -> dict:
        """the day-by-day fit (above usual) on every day: the marker's change per 100 TSS on each day before"""
        days = self.days(col)
        if len(days) < self.MIN_DAYS:
            return {}
        cols = [f"above{k}" for k in range(1, LoadResponse.LAGS + 1)]
        _, sd, _, b = LoadResponse.fit(self.S.loc[days, cols].to_numpy(), self.d.loc[days, col].to_numpy(float))
        return {k: round(float(w), 3) for k, w in zip(range(1, LoadResponse.LAGS + 1), b / sd)}

    def marker(self, col: str) -> dict:
        best, picks = self.oos(col, None)
        day = range(1, LoadResponse.LAGS + 1)
        return {"days": int(len(self.days(col))),
                "sweep": {t: round(self.oos(col, [f"tau{t}"])[0], 4) for t in self.TAUS},
                "yesterday": round(self.oos(col, ["tau1"])[0], 4),
                "best_single": round(best, 4), "picked": picks,
                "exp_set": round(self.oos(col, [f"tau{t}" for t in self.SET])[0], 4),
                "daily_signed": round(self.oos(col, [f"signed{k}" for k in day])[0], 4),
                "daily_above": round(self.oos(col, [f"above{k}" for k in day])[0], 4),
                "weights_per_100_tss": self.weights(col)}

    def run(self) -> dict:
        return {col: self.marker(col) for col in self.MARKERS if len(self.days(col)) >= self.MIN_DAYS}
