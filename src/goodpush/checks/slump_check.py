"""Does the slump rule (planning.readiness.Slump) see trouble coming, and would a regression on many windows do better?

Two outcomes, each a day's question:
* fall: the physiological model's fitness (geometric mean of CP, LT1, MAP) is FALL_PCT lower FALL_DAYS later;
* break: an unplanned training break (models.dips: illness or overreaching) starts BREAK_FROM..BREAK_TO days later.
  The gap of a few days keeps the readings at the break's start, which helped name its cause, out of the features.
Two predictors, the same days:
* the rule: Slump's mornings, from the wellness signs alone (recovery, sleep). The model's fitness is left out on
  both sides: its daily states are smoothed with the days after them, so their past trend would know the outcome.
  Its watch (near signs on most mornings of a week) is read beside it, at its own rate;
* the windows (2026-12-15: a multi-lag sweep of every time-based metric): the rule's recovery sign as a score
  (HRV's or resting HR's mean over each of RECOVERY_WINDOWS days against the BASE_DAYS before, the further off of
  the two) and sleep's mean over each of SLEEP_WINDOWS, each read by AUC (no fit, so no folds needed: but the best
  of many is optimistic) and at TOP_SHARE of days, beside a null: the AUC's 95th-percentile distance from 0.5 with
  the score shifted in time by NULL_SHIFTS random offsets of at least NULL_MIN_SHIFT days (wrapping round). Outcomes
  last weeks and window means are smooth, so chance alone moves an AUC far (a 14-day mean of noise reached 0.64 on a
  synthetic rider); a window beyond its null sees something. The watch as k of n mornings for each of WATCH_RULES;
* a regression: L2 logistic on every metric's mean over WINDOWS days against the BASE_DAYS before them (in SDs of
  those), plus the load's trend; standardised, fixed C (few episodes: no tuning loop).
Out of sample by blocked time folds (FOLDS contiguous stretches, PURGE days dropped from training on each side of the
test stretch). The regression is read at the rule's own alert rate, day by day and by episode (a run of outcome
days with an alert in it). n = 1 and observational: a check of the rule, not a model for the plan.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..planning.readiness import Slump, bedtime_hours


class SlumpCheck:
    """`daily`: the analysis' daily table; `fitness`: the model's fitness each day (Slump.fitness_of), the fall
    outcome's; `breaks`: the training breaks (dicts with start, cause: models.dips)."""
    METRICS = ("hrv", "rhr", "sleep_h", "bedtime_h", "stress", "body_battery_max")
    WINDOWS = (7, 14, 28)
    BASE_DAYS, BASE_MIN = Slump.BASE_DAYS, Slump.BASE_MIN
    FALL_DAYS, FALL_PCT = 28, 2.0
    BREAK_FROM, BREAK_TO = 3, 14
    BREAK_CAUSES = ("illness", "overreaching")
    FOLDS, PURGE = 8, 28
    C = 0.1
    MIN_POSITIVE = 5            # outcome days a fold's training needs, else the fold is skipped
    RECOVERY_WINDOWS = (1, 3, 7, 14, 28, 56)
    SLEEP_WINDOWS = (3, 7, 14, 28, 56)
    WATCH_RULES = ((3, 3), (4, 5), (5, 7), (7, 10), (7, 14))      # (k, n): near signs on k of the last n mornings
    TOP_SHARE = 0.10
    NULL_SHIFTS, NULL_MIN_SHIFT, NULL_SEED = 200, 60, 0
    TOP = 8                     # weights shown

    def __init__(self, daily: pd.DataFrame, fitness: pd.Series | None = None, breaks=()):
        self.d = daily
        self.fitness = fitness
        self.breaks = [b for b in breaks if b.get("cause") in self.BREAK_CAUSES]
        self.X = self.features()
        slump = Slump(daily)
        self.rule = slump.on.reindex(daily.index).fillna(False)
        self.watch = slump.watch.reindex(daily.index).fillna(False)
        self.held = slump.held.reindex(daily.index).fillna(False)

    # --- inputs -----------------------------------------------------------------------------------------------
    def column(self, col: str) -> pd.Series:
        x = self.d[col].astype(float) if col in self.d else pd.Series(np.nan, self.d.index)
        return bedtime_hours(x) if col == "bedtime_h" else x

    def features(self) -> pd.DataFrame:
        """each metric's mean over each window against the BASE_DAYS before it (SDs), the load's trend"""
        out = {}
        for m in self.METRICS:
            x = self.column(m)
            for w in self.WINDOWS:
                before = x.shift(w).rolling(self.BASE_DAYS, min_periods=self.BASE_MIN)
                out[f"{m}_{w}d"] = (x.rolling(w, min_periods=w // 2 + 1).mean() - before.median()) \
                    / before.std().replace(0, np.nan)
        ctl = self.column("ctl")
        out["ctl_change_28d"] = (ctl / ctl.shift(28).replace(0, np.nan) - 1) * 100
        out["tsb"] = self.column("tsb")
        out["monotony"] = self.column("monotony")
        return pd.DataFrame(out, index=self.d.index)

    def outcomes(self) -> pd.DataFrame:
        """fall and break each day (NaN where it can't be known: no fitness, or past the end)"""
        idx = self.d.index
        fall = pd.Series(np.nan, idx)
        if self.fitness is not None:
            f = self.fitness.reindex(idx)
            change = (f.shift(-self.FALL_DAYS) / f - 1) * 100
            fall = (change <= -self.FALL_PCT).astype(float).where(change.notna())
        starts = pd.Series(0.0, idx)
        on = pd.DatetimeIndex([pd.Timestamp(b["start"]) for b in self.breaks]).intersection(idx)
        starts.loc[on] = 1.0
        ahead = starts[::-1].rolling(self.BREAK_TO - self.BREAK_FROM + 1, min_periods=1).max()[::-1] \
            .shift(-self.BREAK_FROM)
        brk = (ahead > 0).astype(float).where(ahead.notna())
        return pd.DataFrame({"fall": fall, "break": brk})

    def sample(self, y: pd.Series) -> pd.Index:
        """the days that count: the outcome known and this week's HRV or resting HR there"""
        well = self.X[["hrv_7d", "rhr_7d"]].notna().any(axis=1)
        return y.index[y.notna() & well]

    # --- out of sample ----------------------------------------------------------------------------------------
    def folds(self, days: pd.Index) -> list[tuple[np.ndarray, np.ndarray]]:
        """(train, test) boolean masks over `days`: contiguous test stretches, PURGE days dropped either side"""
        if not len(days):
            return []
        t = np.asarray((days - days[0]).days)                  # (whatever unit the index keeps)
        edges = np.linspace(0, len(days), self.FOLDS + 1).astype(int)
        out = []
        for a, b in zip(edges[:-1], edges[1:]):
            if b <= a:
                continue
            test = np.zeros(len(days), bool)
            test[a:b] = True
            near = (t >= t[a] - self.PURGE) & (t <= t[b - 1] + self.PURGE)
            out.append((~near, test))
        return out

    def model(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000))

    def design(self, days: pd.Index) -> np.ndarray:
        """the features on `days`, a missing one as your usual (0 SD; the load's at its median)"""
        X = self.X.loc[days]
        return X.fillna(X.median()).fillna(0.0).to_numpy(float)

    def scores(self, name: str) -> pd.DataFrame:
        """out-of-sample regression score, the rule, the outcome on the sample days (score NaN in skipped folds)"""
        y = self.outcomes()[name]
        days = self.sample(y)
        yy, X = y.loc[days].to_numpy(bool), self.design(days)
        score = np.full(len(days), np.nan)
        for train, test in self.folds(days):
            if yy[train].sum() < self.MIN_POSITIVE or yy[train].all():
                continue
            score[test] = self.model().fit(X[train], yy[train]).predict_proba(X[test])[:, 1]
        return pd.DataFrame({"score": score, "rule": self.rule.loc[days].to_numpy(bool), "y": yy}, index=days)

    # --- results ----------------------------------------------------------------------------------------------
    @staticmethod
    def episodes(y: pd.Series) -> pd.Series:
        """an id per run of outcome days (consecutive in the sample), NaN elsewhere"""
        start = y & ~y.shift(fill_value=False)
        return start.cumsum().where(y)

    def read(self, alert: pd.Series, y: pd.Series, ep: pd.Series) -> dict:
        n = int(alert.sum())
        hit = int((alert & y).sum())
        caught = ep[alert & y].nunique()
        base = float(y.mean())
        prec = hit / n if n else float("nan")
        return {"alert_share": round(float(alert.mean()), 3), "precision": round(prec, 3),
                "lift": round(prec / base, 2) if base and n else None,
                "recall_days": round(hit / y.sum(), 3) if y.sum() else None,
                "episodes_caught": int(caught), "episodes": int(ep.nunique())}

    def summary(self, name: str) -> dict:
        """the outcome's base rate; the rule and the regression (at the rule's alert rate) on the same days; AUC"""
        from sklearn.metrics import roc_auc_score
        S = self.scores(name)
        S = S[S.score.notna()]
        if S.empty or S.y.all() or not S.y.any():
            return {"days": int(len(S)), "note": "too few outcome days to check"}
        y, ep = S.y, self.episodes(S.y)
        share = max(float(S.rule.mean()), 1.0 / len(S))
        reg = S.score >= S.score.quantile(1 - share)
        return {"days": int(len(S)), "base_rate": round(float(y.mean()), 3),
                "auc_regression": round(float(roc_auc_score(y, S.score)), 3),
                "auc_rule": round(float(roc_auc_score(y, S.rule)), 3),
                "rule": self.read(S.rule, y, ep), "regression_at_rule_rate": self.read(reg, y, ep),
                "watch": self.read(self.watch.loc[S.index], y, ep)}

    def weights(self, name: str) -> list[tuple[str, float]]:
        """the regression fitted on every sample day: its TOP standardised weights (+ raises the odds)"""
        y = self.outcomes()[name]
        days = self.sample(y)
        yy = y.loc[days].to_numpy(bool)
        if yy.sum() < self.MIN_POSITIVE or yy.all():
            return []
        coef = self.model().fit(self.design(days), yy)[-1].coef_[0]
        order = np.argsort(-np.abs(coef))[:self.TOP]
        return [(str(self.X.columns[k]), round(float(coef[k]), 3)) for k in order]

    def window_scores(self) -> pd.DataFrame:
        """each window's score, higher = further off: recovery (HRV down or resting HR up, the further) and sleep"""
        hrv, rhr, sleep = self.column("hrv"), self.column("rhr"), self.column("sleep_h")
        rec = {f"recovery_{w}d": np.fmax(-Slump.week_off(hrv, w), Slump.week_off(rhr, w)) for w in self.RECOVERY_WINDOWS}
        slp = {f"sleep_{w}d": -sleep.rolling(w, min_periods=w // 2 + 1).mean() for w in self.SLEEP_WINDOWS}
        return pd.DataFrame({**rec, **slp}, index=self.d.index)

    def windows(self, name: str) -> dict:
        """each window's AUC and its read at TOP_SHARE of days; the watch's read for each (k, n) of WATCH_RULES"""
        from sklearn.metrics import roc_auc_score
        y = self.outcomes()[name]
        days = self.sample(y)
        yy = y.loc[days].astype(bool)
        if yy.all() or not yy.any():
            return {"note": "too few outcome days to check"}
        ep, S, out = self.episodes(yy), self.window_scores().loc[days], {}
        for col in S:
            s = S[col]
            ok = s.notna()
            if ok.sum() < self.BASE_MIN or yy[ok].all() or not yy[ok].any():
                continue
            top = (s >= s.quantile(1 - self.TOP_SHARE)).fillna(False)
            out[col] = {"auc": round(float(roc_auc_score(yy[ok], s[ok])), 3),
                        "null_95": round(self.null_band(s[ok].to_numpy(float), yy[ok].to_numpy(bool)), 3),
                        **self.read(top, yy, ep)}
        near = self.held.astype(int)
        watch = {f"{k} of {n}": self.read((near.rolling(n, min_periods=1).sum() >= k).loc[days], yy, ep)
                 for k, n in self.WATCH_RULES}
        return {"scores": out, "watch": watch}

    def null_band(self, s: np.ndarray, y: np.ndarray) -> float:
        """the 95th percentile of |AUC - 0.5| with the score shifted in time against the outcome (see the module)"""
        from sklearn.metrics import roc_auc_score
        if len(s) <= 2 * self.NULL_MIN_SHIFT:
            return float("nan")
        rng = np.random.default_rng(self.NULL_SEED)
        shifts = rng.integers(self.NULL_MIN_SHIFT, len(s) - self.NULL_MIN_SHIFT, self.NULL_SHIFTS)
        return float(np.quantile([abs(roc_auc_score(y, np.roll(s, k)) - 0.5) for k in shifts], 0.95))

    def run(self) -> dict:
        return {name: {**self.summary(name), "weights": self.weights(name), "windows": self.windows(name)}
                for name in ("fall", "break")}
