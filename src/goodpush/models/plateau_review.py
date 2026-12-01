"""What fitness did while the training load was held: the stall marker.

A plateau is a stretch where CTL held near its recent top (LoadTrend.stretches). Holding load is meant to let the
gains of the climb before it land; if fitness instead slides while load stays up, the load has stopped working
(a stall: often the first sign of overreaching, or of training that's all one kind).

Fitness here is the physiological model's: the geometric mean of CP, LT1 and MAP. Over each hold its trend is the
least-squares line through its log, in % a week: rising (above STALL_PER_WEEK), holding, or sliding (below
-STALL_PER_WEEK). Beside it: recovery through the hold (HRV, resting heart rate, sleep against baseline), its mix and
monotony, and how the fall after it went (FallReview). Holds are few, so each is read on its own; no pattern tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .climb_review import ClimbReview
from .fall_review import FallReview


class PlateauReview:
    """Each hold of the CTL line and what fitness did through it. `falls`: the FallReview of the same line (for the
    fall after each hold), or None."""
    STALL_PER_WEEK = 0.2              # %: fitness moving less than this a week is holding; below -this, sliding
    FITNESS = ("cp", "lt1", "map")
    VERDICT_WORDS = {"rising": "fitness still rising", "holding": "fitness holding",
                     "sliding": "fitness sliding: a stall", "unknown": "no model fitness for it"}

    def __init__(self, climbs: ClimbReview, falls: FallReview | None = None):
        self.climbs, self.trend, self.falls = climbs, climbs.trend, falls
        self.rows: pd.DataFrame | None = None

    def fitness(self) -> np.ndarray | None:
        """the model's fitness each day (geometric mean of CP, LT1, MAP), or None without the model."""
        st = self.climbs.states
        if st is None or not all(c in st for c in self.FITNESS):
            return None
        return np.exp(np.log(st[list(self.FITNESS)].to_numpy(float)).mean(axis=1))

    def verdict(self, per_week: float) -> str:
        if not np.isfinite(per_week):
            return "unknown"
        return "rising" if per_week > self.STALL_PER_WEEK else "sliding" if per_week < -self.STALL_PER_WEEK \
            else "holding"

    def table(self) -> pd.DataFrame:
        """one row per hold: its days and CTL, fitness' change and trend (% a week) and the verdict, recovery and mix
        through it, whether it's still going, and the fall after it (depth, unplanned) when there was one."""
        if self.rows is not None:
            return self.rows
        T = self.trend.stretches()
        P = T[T.kind == "plateau"].reset_index(drop=True)
        days = self.trend.ctl.index
        a, b = days.get_indexer(P.start), days.get_indexer(P.end)
        y = self.trend.ctl.to_numpy()
        out = pd.DataFrame({"start": P.start, "end": P.end, "days": P.days, "ctl_min": P.ctl_min,
                            "ctl_max": P.ctl_max, "ctl_mean": [y[i:j + 1].mean() for i, j in zip(a, b)]})
        fit = self.fitness()
        change, slope = np.full(len(P), np.nan), np.full(len(P), np.nan)
        if fit is not None:
            for k, (i, j) in enumerate(zip(a, b)):            # a few holds: loop over them, not the days
                f = fit[i:j + 1]
                ok = np.isfinite(f) & (f > 0)
                if ok.sum() >= 7:
                    t = np.arange(f.size)[ok]
                    slope[k] = (np.exp(np.polyfit(t, np.log(f[ok]), 1)[0] * 7) - 1) * 100
                    change[k] = (f[ok][-1] / f[ok][0] - 1) * 100
        out["fit_change"], out["fit_per_week"] = change, slope
        out["verdict"] = [self.verdict(s) for s in slope]
        for k, c in ClimbReview.RECOVERY.items():
            out[k] = self.climbs.span_mean(c, a, b)
        out["monotony"] = self.climbs.span_mean("monotony", a, b)
        mix = self.climbs.mix
        moving, _ = self.climbs.span_sum(mix["moving_s"].to_numpy(float), a, b)
        for k in ("tempo", "intermittent"):
            c = ClimbReview.MIX[k]
            s = self.climbs.span_sum(mix[c].to_numpy(float), a, b)[0] if c in mix else np.full(a.size, np.nan)
            out[k] = s / np.where(moving > 0, moving, np.nan) * 100
        out["ongoing"] = b == y.size - 1
        F = self.falls.table() if self.falls is not None else pd.DataFrame()
        if len(F):
            f = F[["start", "fall_pct", "unplanned"]].rename(columns={"start": "fall_start", "fall_pct": "next_fall_pct",
                                                                       "unplanned": "next_unplanned"})
            out = pd.merge_asof(out.sort_values("end"), f.sort_values("fall_start"), left_on="end",
                                right_on="fall_start", direction="forward", tolerance=pd.Timedelta(days=3))
            out = out.drop(columns="fall_start").sort_values("start")
        else:
            out["next_fall_pct"], out["next_unplanned"] = np.nan, np.nan
        self.rows = out.reset_index(drop=True)
        return self.rows

    def findings(self) -> list[str]:
        """the holds by verdict, then the one under way (if the line ends in a hold): what fitness is doing now."""
        R = self.table()
        if R.empty:
            return ["No holds yet: your load hasn't stayed near its top for 3 weeks or more."]
        n = R.verdict.value_counts()
        parts = [f"{n[v]} {self.VERDICT_WORDS[v].split(':')[0]}" for v in ("rising", "holding", "sliding", "unknown")
                 if v in n]
        lines = [f"{len(R)} holds of your load: " + ", ".join(parts) + "."]
        slid = R[R.verdict == "sliding"]
        if len(slid) and slid.next_unplanned.notna().any():
            k = int(slid.next_unplanned.fillna(0).sum())
            lines.append(f"Of the falls after the {len(slid)} hold{'s' if len(slid) != 1 else ''} that slid, {k} held "
                         "an illness or overreaching break.")
        now = R[R.ongoing]
        if len(now):
            r = now.iloc[-1]
            pace = "" if not np.isfinite(r.fit_per_week) else f" ({r.fit_per_week:+.1f} % a week)"
            lines.append(f"You're holding now, since {pd.Timestamp(r.start).date()} ({r.days} days at CTL "
                         f"{r.ctl_min:.0f}–{r.ctl_max:.0f}): {self.VERDICT_WORDS[r.verdict]}{pace}.")
        return lines
