"""What each climb of the training load brought, and what went with it.

A climb is a stretch where CTL rose (LoadTrend.ramps: its low to its top). For each one the review puts side by side
- how it rose: CTL points a week overall and its steepest 4 weeks; how it ended: the last END_DAYS' CTL gain against
  the climb's pace before them (end_jump: 1 = the same pace, 3 = three times it) and the biggest day's TSS in them
  against the climb's typical riding day (end_day) - a build that jumps at its end before a hold or a fall;
- what went into it: the share of riding time at tempo, sweet spot, threshold, VO2 and in intermittent work
  (over-unders and the like), and training monotony (Foster: the week's mean daily load over its spread);
- how recovery went: HRV, resting heart rate and sleep against the rider's own baseline (z), over the climb and in
  its last LAST_DAYS;
and two outcomes:
- the physiological model's CP gain per CTL point added: from the climb's start to CP's highest within AFTER_DAYS of
  the top (gains show late: dose fills a pool that turns into capacity over 1-6 weeks, faster once rested);
- best 5- and 20-minute power: the best of the BEST_DAYS after the top against the best of those before the start,
  in %. Independent of the model, but noisy when hard efforts are rare.

PermutationTests ranks every feature against every outcome. Results are n = 1 and observational: a pattern is a
hypothesis, reported only when its false-discovery rate is low; the model's outcome partly echoes its own gains
(work above threshold counts more), the best efforts don't.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .load_trend import LoadTrend


class PermutationTests:
    """Rank correlations (Spearman) of features with outcomes in one table, each with a permutation p (two-sided),
    the false-discovery rate q (Benjamini-Hochberg) and a family-wise p (Westfall-Young min-p: the chance that any
    of the tests looks this strong by chance). Each pair uses the rows where both are known; its permutations shuffle
    its own outcome. Rows are treated as exchangeable: for climbs in a row over the years, slightly optimistic."""
    PERMUTATIONS = 20000
    BATCH = 2000                      # permutations per batch (memory)
    MIN_N = 10                        # a pair with fewer rows isn't tested
    SEED = 0

    def __init__(self, table: pd.DataFrame, features: list[str], outcomes: list[str]):
        self.table, self.features, self.outcomes = table, features, outcomes

    @staticmethod
    def standard_ranks(v: np.ndarray) -> np.ndarray:
        r = rankdata(v)
        s = r.std()
        return (r - r.mean()) / (s if s > 0 else 1.0)

    @staticmethod
    def fdr(p: np.ndarray) -> np.ndarray:
        """Benjamini-Hochberg q for each p."""
        o = np.argsort(p)
        q = p[o] * p.size / np.arange(1, p.size + 1)
        q = np.minimum(np.minimum.accumulate(q[::-1])[::-1], 1.0)
        out = np.empty_like(q)
        out[o] = q
        return out

    def null(self, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """|rho| under PERMUTATIONS shuffles of y, in batches."""
        out = np.empty(self.PERMUTATIONS)
        for i in range(0, self.PERMUTATIONS, self.BATCH):
            k = min(self.BATCH, self.PERMUTATIONS - i)
            out[i:i + k] = np.abs(rng.permuted(np.broadcast_to(y, (k, y.size)), axis=1) @ x) / x.size
        return out

    def run(self) -> pd.DataFrame:
        cols = ["feature", "outcome", "n", "rho", "p", "q", "p_family"]
        rng = np.random.default_rng(self.SEED)
        rows, nulls = [], []
        for o in self.outcomes:
            for f in self.features:
                m = self.table[[f, o]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(m) < self.MIN_N or m[f].nunique() < 2 or m[o].nunique() < 2:
                    continue
                x, y = self.standard_ranks(m[f].to_numpy()), self.standard_ranks(m[o].to_numpy())
                rho = float(x @ y / x.size)
                null = self.null(x, y, rng)
                rows.append([f, o, len(m), rho, (np.sum(null >= abs(rho) - 1e-12) + 1) / (self.PERMUTATIONS + 1)])
                nulls.append(null)
        if not rows:
            return pd.DataFrame(columns=cols)
        T = pd.DataFrame(rows, columns=cols[:5])
        N = np.vstack(nulls)                                           # tests x permutations
        own = 1.0 - np.argsort(np.argsort(N, axis=1), axis=1) / self.PERMUTATIONS   # each shuffle's own p
        least = own.min(axis=0)
        T["q"] = self.fdr(T.p.to_numpy())
        T["p_family"] = (np.sum(least[None, :] <= T.p.to_numpy()[:, None], axis=1) + 1) / (self.PERMUTATIONS + 1)
        return T[cols].sort_values("p").reset_index(drop=True)


class ClimbReview:
    """Each climb of the CTL line, what went into it and what came of it (see the module's docstring). `daily`: the
    daily table (CTL, monotony, recovery z, best*_42); `acts`: activities (date, moving_s, interval seconds by
    kind); `states`: the physiological model's daily capacities (cp), or None (then no model outcome)."""
    AFTER_DAYS = 42                   # the model's CP: its highest within this many days after the top
    BEST_DAYS = 42                    # best efforts: this many days after the top vs before the start
    LAST_DAYS = 14                    # recovery at the end of a climb
    END_DAYS = 7                      # a climb's end: its last week, against the pace before it ...
    PACE_DAYS = 14                    # ... measured over at least this many days ...
    PACE_MIN = 0.3                    # ... and at least this fast (CTL points a week): slower, no ratio
    MIN_CLIMB = 5.0                   # CTL points: a climb worth reviewing
    Q_FINDING = 0.1                   # a pattern is reported when its false-discovery rate is below this
    MIX = {"tempo": "tempo_s", "sweetspot": "ss_s", "threshold": "thr_s", "vo2": "vo2_s",
           "intermittent": "intermittent_s"}
    ECHO = {"sweetspot", "threshold", "vo2", "intermittent"}    # the model's gains weigh these: its outcome echoes them
    RECOVERY = {"hrv": "hrv_z", "rhr": "rhr_z", "sleep": "sleep_h_z"}
    FEATURES = ["per_week", "steep_4w", "end_jump", "end_day", *MIX, "monotony", "hrv", "rhr", "sleep", "hrv_last",
                "rhr_last", "sleep_last"]
    OUTCOMES = ["cp_per_ctl", "best5", "best20"]
    WORDS = {"per_week": "a faster climb", "steep_4w": "a steeper 4 weeks",
             "end_jump": "a sharper last week (its CTL gain against the climb's pace)",
             "end_day": "a bigger last ride (against a typical day of the climb)", "tempo": "more tempo",
             "sweetspot": "more sweet spot", "threshold": "more threshold work", "vo2": "more VO2 work",
             "intermittent": "more intermittent work (over-unders and the like)", "monotony": "more monotony",
             "hrv": "HRV higher through the climb", "rhr": "resting heart rate higher through the climb",
             "sleep": "more sleep through the climb", "hrv_last": "HRV higher in the last 2 weeks",
             "rhr_last": "resting heart rate higher in the last 2 weeks",
             "sleep_last": "more sleep in the last 2 weeks",
             "cp_per_ctl": "fitness (the model's CP) per CTL point", "best5": "best 5-min power",
             "best20": "best 20-min power"}

    def __init__(self, trend: LoadTrend, daily: pd.DataFrame, acts: pd.DataFrame, states: pd.DataFrame | None = None):
        self.trend = trend
        self.days = trend.ctl.index
        self.daily = daily.reindex(self.days)
        a = acts.assign(day=pd.to_datetime(acts["date"]).dt.normalize())
        cols = ["moving_s", *[c for c in self.MIX.values() if c in a]]
        self.mix = a.groupby("day")[cols].sum().reindex(self.days).fillna(0.0)
        self.states = None if states is None else states.reindex(self.days)
        self.rows: pd.DataFrame | None = None
        self.results: pd.DataFrame | None = None

    @staticmethod
    def span_sum(v: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """the sum and the count of the known values of v over days a..b (prefix sums, no loop over days)."""
        known = np.isfinite(v)
        s = np.r_[0.0, np.cumsum(np.where(known, v, 0.0))]
        n = np.r_[0, np.cumsum(known)]
        return s[b + 1] - s[a], n[b + 1] - n[a]

    def span_mean(self, col: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if col not in self.daily:
            return np.full(a.size, np.nan)
        s, n = self.span_sum(self.daily[col].to_numpy(float), a, b)
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)

    def at(self, col: str, i: np.ndarray, frame: pd.DataFrame | None = None) -> np.ndarray:
        """frame's col on days i (empty past the last day or where the column is missing)."""
        f = self.daily if frame is None else frame
        if f is None or col not in f:
            return np.full(i.size, np.nan)
        v = f[col].to_numpy(float)
        return np.where(i < v.size, v[np.minimum(i, v.size - 1)], np.nan)

    def table(self) -> pd.DataFrame:
        """one row per climb of MIN_CLIMB CTL points or more: its ramp (LoadTrend.ramps), the features, the outcomes."""
        if self.rows is not None:
            return self.rows
        R = self.trend.ramps()
        R = R[R.climb >= self.MIN_CLIMB].reset_index(drop=True)
        a, b = self.days.get_indexer(R.start), self.days.get_indexer(R.end)
        out = R[["start", "end", "days", "ctl_start", "ctl_end", "climb", "per_week", "steep_4w"]].copy()
        moving, _ = self.span_sum(self.mix["moving_s"].to_numpy(float), a, b)
        for k, c in self.MIX.items():
            s, _ = self.span_sum(self.mix[c].to_numpy(float), a, b) if c in self.mix else (np.full(a.size, np.nan), 0)
            out[k] = s / np.where(moving > 0, moving, np.nan) * 100
        out["end_jump"], out["end_day"] = self.ending(a, b)
        out["monotony"] = self.span_mean("monotony", a, b)
        last = np.maximum(b - self.LAST_DAYS + 1, a)
        for k, c in self.RECOVERY.items():
            out[k], out[f"{k}_last"] = self.span_mean(c, a, b), self.span_mean(c, last, b)
        cp = None if self.states is None or "cp" not in self.states else self.states["cp"]
        if cp is not None:
            ahead = cp[::-1].rolling(self.AFTER_DAYS + 1, min_periods=1).max()[::-1].to_numpy()
            known_to = int(np.flatnonzero(cp.notna().to_numpy())[-1]) if cp.notna().any() else -1
            gain = (ahead[b] / cp.to_numpy()[a] - 1) * 100
            out["cp_per_ctl"] = np.where(b + self.AFTER_DAYS <= known_to, gain / out["climb"].to_numpy(), np.nan)
        else:
            out["cp_per_ctl"] = np.nan
        for k, d in (("best5", 300), ("best20", 1200)):
            before, after = self.at(f"best{d}_42", a), self.at(f"best{d}_42", b + self.BEST_DAYS)
            out[k] = (after / np.where(before > 0, before, np.nan) - 1) * 100
        self.rows = out
        return out

    def ending(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """how each climb a..b ended: its last END_DAYS' CTL gain over its pace before them (per END_DAYS; empty
        when that's under PACE_DAYS long or slower than PACE_MIN a week), and the biggest day's TSS in them over the
        climb's median riding day before them."""
        y = self.trend.ctl.to_numpy()
        e = b - self.END_DAYS
        span = e - a
        ok = span >= self.PACE_DAYS
        e0 = np.where(ok, e, a)
        pace = (y[e0] - y[a]) / np.maximum(span, 1) * self.END_DAYS
        jump = np.where(ok & (pace >= self.PACE_MIN * self.END_DAYS / 7), (y[b] - y[e0]) / np.where(ok, pace, 1),
                        np.nan)
        if "tss" not in self.daily:
            return jump, np.full(a.size, np.nan)
        tss = self.daily["tss"].fillna(0.0).to_numpy(float)
        big = pd.Series(tss).rolling(self.END_DAYS, min_periods=1).max().to_numpy()[b]
        typical = np.array([np.median(t[t > 0]) if (t := tss[i:j + 1]).any() and k else np.nan
                            for i, j, k in zip(a, e, ok)])                   # a few climbs: loop over them
        return jump, np.where(typical > 0, big / np.where(typical > 0, typical, 1), np.nan)

    def tests(self) -> pd.DataFrame:
        if self.results is None:
            self.results = PermutationTests(self.table(), self.FEATURES, self.OUTCOMES).run()
        return self.results

    def findings(self) -> list[str]:
        """plain-language lines: each pattern with q below Q_FINDING; else the strongest lead, marked as maybe chance."""
        T, n = self.tests(), len(self.table())
        if T.empty:
            return [f"Too few climbs to look for patterns yet ({n})."]
        lines = [f"Climbs with {self.WORDS[r.feature]} {'gave more' if r.rho > 0 else 'gave less'} "
                 f"{self.WORDS[r.outcome]} (rank correlation {r.rho:+.2f}, {r.n} climbs). A hypothesis, not proof"
                 + (": the model counts hard work as more training, so partly its own assumption." if
                    r.outcome == "cp_per_ctl" and r.feature in self.ECHO else ".")
                 for r in T[T.q < self.Q_FINDING].itertuples()]
        if lines:
            return lines
        r = T.iloc[0]
        return [f"No clear pattern yet over {n} climbs ({len(T)} comparisons). Strongest lead: {self.WORDS[r.feature]} "
                f"went with {'more' if r.rho > 0 else 'less'} {self.WORDS[r.outcome]} (rank correlation {r.rho:+.2f}, "
                f"{r.n} climbs), but a lead this strong turns up by chance {r.p_family:.0%} of the time."]
