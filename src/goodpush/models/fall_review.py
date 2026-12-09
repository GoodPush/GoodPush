"""What each fall of the training load cost, and what came before it.

A fall is a stretch where CTL went down (LoadTrend.stretches: a top to the next low). Some are chosen (a recovery
week, a taper, the off-season), some aren't. A fall is *unplanned* when a training break inside it (models.dips:
days with next to no riding) has illness or overreaching as its cause - from what the app knows (a day marked sick)
else from the body's evidence (resting HR, HRV, breathing rate), never from labels.

For each fall the review gives its depth and length, the breaks inside it, the model's CP lost from the top to its
lowest in the fall, and the days until CTL was back at the top; and the climb that led into it (ClimbReview's row:
its ramp, intensity mix, monotony, HRV / resting HR / sleep). PermutationTests ranks what came before against
whether the fall was unplanned, how deep it went and how much fitness it cost. n = 1, observational: hypotheses.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .climb_review import ClimbReview, PermutationTests


class FallReview:
    """Each fall of the CTL line, the breaks in it, what it cost and the climb before it. `breaks`: TrainingBreaks'
    table (start, end, days, cause); `climbs`: the ClimbReview of the same line (its rows and words)."""
    MIN_FALL = 5.0                    # CTL points: a fall worth reviewing
    BREAK_BEFORE = 3                  # a break starting this many days before the top still belongs to the fall
    UNPLANNED = {"illness", "overreaching"}
    FEATURES = ["per_week", "steep_4w", "end_jump", "end_day", "tempo", "sweetspot", "threshold", "vo2", "intermittent", "monotony",
                "hrv", "rhr", "sleep", "hrv_last", "rhr_last", "sleep_last"]
    OUTCOMES = ["unplanned", "fall_pct", "cp_lost"]
    CLIMB_GAP_DAYS = 120              # the climb before a fall ended at most this long before its top
    SAYS = {"unplanned": ("more often had an illness or overreaching break", "less often had an illness or "
                                                                              "overreaching break"),
            "fall_pct": ("went deeper", "stayed shallower"),
            "cp_lost": ("cost more fitness (the model's CP)", "cost less fitness (the model's CP)")}

    def __init__(self, climbs: ClimbReview, breaks: pd.DataFrame | None):
        self.climbs, self.trend = climbs, climbs.trend
        self.breaks = breaks if breaks is not None and len(breaks) else pd.DataFrame(columns=["start", "days", "cause"])
        self.rows: pd.DataFrame | None = None
        self.results: pd.DataFrame | None = None

    def table(self) -> pd.DataFrame:
        """one row per fall of MIN_FALL CTL points or more: its numbers, its breaks, what it cost, the climb before."""
        if self.rows is not None:
            return self.rows
        T = self.trend.stretches()
        F = T[(T.kind == "fall") & (T.ctl_start - T.ctl_end >= self.MIN_FALL)].reset_index(drop=True)
        y, days = self.trend.ctl.to_numpy(), self.trend.ctl.index
        a, b = days.get_indexer(F.start), days.get_indexer(F.end)
        out = pd.DataFrame({"start": F.start, "end": F.end, "days": F.days, "ctl_top": F.ctl_start,
                            "ctl_low": F.ctl_end, "fall": F.ctl_start - F.ctl_end,
                            "fall_pct": (F.ctl_start - F.ctl_end) / F.ctl_start.where(F.ctl_start > 0) * 100})
        bs = pd.to_datetime(self.breaks["start"]).to_numpy() if len(self.breaks) else np.array([], "datetime64[ns]")
        lead = pd.Timedelta(days=self.BREAK_BEFORE)
        inside = [np.flatnonzero((bs >= s - lead) & (bs <= e)) for s, e in zip(F.start, F.end)]
        cause = self.breaks["cause"].to_numpy() if len(self.breaks) else np.array([])
        out["breaks"] = [len(i) for i in inside]
        out["break_days"] = [int(self.breaks["days"].to_numpy()[i].sum()) if len(i) else 0 for i in inside]
        out["causes"] = [", ".join(sorted(set(cause[i]))) for i in inside]
        out["unplanned"] = [float(any(c in self.UNPLANNED for c in cause[i])) for i in inside]
        st = self.climbs.states
        if st is not None and "cp" in st and st["cp"].notna().any():
            cp = st["cp"].to_numpy(float)
            low = np.array([np.nanmin(cp[i:j + 1]) if np.isfinite(cp[i:j + 1]).any() else np.nan for i, j in zip(a, b)])
            out["cp_lost"] = (1 - low / np.where(cp[a] > 0, cp[a], np.nan)) * 100
        else:
            out["cp_lost"] = np.nan
        above = np.flatnonzero(np.isfinite(y))
        back = []
        for i, j in zip(a, b):                         # the first day after the low with CTL at the top again
            k = above[(above > j) & (y[above] >= y[i])]
            back.append(float(k[0] - j) if k.size else np.nan)
        out["back_days"] = back
        C = self.climbs.table()
        if len(C):                                     # the climb that led into it: the last one ending by its top
            c = C[["end", *[f for f in self.FEATURES if f in C]]].sort_values("end").rename(columns={"end": "climb_end"})
            out = pd.merge_asof(out.sort_values("start"), c, left_on="start", right_on="climb_end", direction="backward",
                                tolerance=pd.Timedelta(days=self.CLIMB_GAP_DAYS))
        else:
            for f in self.FEATURES:
                out[f] = np.nan
        self.rows = out.reset_index(drop=True)
        return self.rows

    def tests(self) -> pd.DataFrame:
        if self.results is None:
            self.results = PermutationTests(self.table(), self.FEATURES, self.OUTCOMES).run()
        return self.results

    def findings(self) -> list[str]:
        """plain-language lines: each pattern with q below ClimbReview.Q_FINDING; else the strongest lead."""
        T, R = self.tests(), self.table()
        n, unplanned = len(R), int(R["unplanned"].sum()) if len(R) else 0
        head = f"{n} falls, {unplanned} with an illness or overreaching break."
        if T.empty:
            return [head, "Too few falls to look for patterns yet."]
        words = ClimbReview.WORDS
        lines = [f"Falls after climbs with {words[r.feature]} {self.SAYS[r.outcome][int(r.rho < 0)]} "
                 f"(rank correlation {r.rho:+.2f}, {r.n} falls). A hypothesis, not proof."
                 for r in T[T.q < ClimbReview.Q_FINDING].itertuples()]
        if lines:
            return [head, *lines]
        r = T.iloc[0]
        return [head, f"No clear pattern yet ({len(T)} comparisons). Strongest lead: falls after climbs with "
                      f"{words[r.feature]} {self.SAYS[r.outcome][int(r.rho < 0)]} (rank correlation {r.rho:+.2f}, "
                      f"{r.n} falls), but a lead this strong turns up by chance {r.p_family:.0%} of the time."]
