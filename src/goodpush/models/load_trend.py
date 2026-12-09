"""Climbs, peaks, falls and flat stretches of the fitness line (CTL), found with l1 trend filtering over a sweep
of scales.

l1 trend filtering (Kim, Koh, Boyd & Gorinevsky 2009, SIAM Review 51:339) fits a line made of straight pieces:
it minimises 1/2 ||y - x||^2 + lam ||D x||_1, D the second difference, so the slope changes at a few days only
(the knots) and stays constant between them. Each piece's slope is its ramp (CTL points a week), measured on the
raw line - no smoothing window to choose.

lam sets the scale: small keeps every wobble, large leaves a few long pieces. Rather than pick one, the fit runs
over LEVELS penalties (scale space: Chaudhuri & Marron 1999, J Am Stat Assoc 94:807; Du, Kibbe & Lin 2006,
Bioinformatics 22:2059 keep the peaks whose ridge crosses many scales). A peak's persistence is the share of the
scales that have a peak within MATCH_DAYS of it: a real peak holds over many scales, a wobble only at the fine
ones. lam is scaled to the line's own lam_max (above it the fit is one straight line), so the scales mean the same
for every rider.

TrendFilter solves the problem's dual with a log-barrier interior-point method: one banded solve per Newton step.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import solveh_banded


class TrendFilter:
    """l1 trend filter of one evenly spaced series y (no gaps), solved on its dual (Kim et al. 2009, section 5):
    minimise 1/2 v'DD'v - v'Dy over |v| <= lam, then x = y - D'v. A log-barrier interior-point method; each Newton
    step is one banded (pentadiagonal) solve, so a fit costs O(n) per step and a few dozen steps."""
    GAP = 1e-9            # stop when the duality gap is this share of the objective
    GROWTH = 10           # the barrier's weight grows this much per round
    NEWTON = 60           # Newton steps per round, at most
    ALPHA, BETA = 0.01, 0.5   # backtracking line search
    KNOT = 1e-3           # a knot: |v| within this share of lam (the constraint is active)

    def __init__(self, y: np.ndarray):
        self.y = np.asarray(y, float)
        if self.y.size < 3 or not np.isfinite(self.y).all():
            raise ValueError("TrendFilter needs at least 3 finite values")
        m = self.y.size - 2
        self.ddt = np.zeros((3, m))           # DD' in upper banded form: [2nd superdiagonal, 1st, diagonal]
        self.ddt[0, 2:], self.ddt[1, 1:], self.ddt[2] = 1.0, -4.0, 6.0
        self.dy = self.diff2(self.y)
        self.v = np.zeros(m)                  # the last fit's dual

    @staticmethod
    def diff2(x: np.ndarray) -> np.ndarray:
        return x[2:] - 2 * x[1:-1] + x[:-2]

    @staticmethod
    def diff2_t(v: np.ndarray) -> np.ndarray:
        """D' v."""
        out = np.zeros(v.size + 2)
        out[:-2] += v
        out[1:-1] -= 2 * v
        out[2:] += v
        return out

    def ddt_times(self, v: np.ndarray) -> np.ndarray:
        return self.diff2(self.diff2_t(v))

    def lam_max(self) -> float:
        """the smallest lam whose fit is one straight line: ||(D D')^-1 D y||_inf."""
        return float(np.abs(solveh_banded(self.ddt, self.dy)).max())

    def barrier(self, v: np.ndarray, lam: float, t: float) -> float:
        return t * (0.5 * v @ self.ddt_times(v) - v @ self.dy) - np.log(lam - v).sum() - np.log(lam + v).sum()

    def fit(self, lam: float) -> np.ndarray:
        """the piecewise-linear fit x for this lam."""
        v = np.zeros_like(self.dy)
        if lam <= 0:                          # no penalty (or y is already a straight line): y itself
            self.v = v
            return self.y.copy()
        m, t = v.size, 1.0 / lam
        while True:
            for _ in range(self.NEWTON):
                a, b = lam - v, lam + v
                g = t * (self.ddt_times(v) - self.dy) + 1 / a - 1 / b
                h = self.ddt * t
                h[2] += 1 / a ** 2 + 1 / b ** 2
                dv = -solveh_banded(h, g)
                dec = -g @ dv
                if dec / 2 <= 1e-12:
                    break
                up, dn = dv > 0, dv < 0             # the longest step that stays inside |v| < lam
                s = min(1.0, 0.99 * np.min(a[up] / dv[up], initial=np.inf),
                        0.99 * np.min(-b[dn] / dv[dn], initial=np.inf))
                f0 = self.barrier(v, lam, t)
                while self.barrier(v + s * dv, lam, t) > f0 - self.ALPHA * s * dec and s > 1e-12:
                    s *= self.BETA
                v = v + s * dv
            obj = 0.5 * v @ self.ddt_times(v) - v @ self.dy
            if 2 * m / t <= self.GAP * max(abs(obj), 1e-12):
                break
            t *= self.GROWTH
        self.v = v
        return self.y - self.diff2_t(v)

    def knots(self, lam: float) -> np.ndarray:
        """the days where the last fit's slope changes: where its dual sits on the bound."""
        return np.flatnonzero(np.abs(self.v) >= lam * (1 - self.KNOT)) + 1


class LoadTrend:
    """Climbs, falls, flat stretches and peaks of daily CTL (a Series on a daily DatetimeIndex)."""
    LEVELS = 24                       # scales in the sweep
    SPAN = (1e-7, 1e-2)              # lam from / to these shares of lam_max (fine -> coarse)
    FLAT_PER_WEEK = 0.5               # a piece moving less than this (CTL points a week) is flat
    MATCH_DAYS = 14                   # a peak at another scale this close is the same peak
    MIN_PERSISTENCE = 0.4             # a peak counts when it holds over this share of the scales
    LEVEL_PER_WEEK = 0.02             # a plateau: the fit moves less than this share of CTL a week ...
    NEAR_HIGH = 0.85                  # ... at this share of the last HIGH_DAYS' highest CTL or above ...
    HIGH_DAYS = 90
    PLATEAU_DAYS = 21                 # ... for this many days or more

    def __init__(self, ctl: pd.Series):
        c = ctl.dropna()
        c = c[~c.index.duplicated()].sort_index()
        days = pd.date_range(c.index[0], c.index[-1], freq="D")
        self.ctl = c.reindex(days).interpolate()            # a missing day: in between its neighbours
        self.filter = TrendFilter(self.ctl.to_numpy())
        self.lams = self.filter.lam_max() * np.geomspace(*self.SPAN, self.LEVELS)
        self.fits: np.ndarray | None = None                 # LEVELS x days, fine -> coarse

    def sweep(self) -> np.ndarray:
        """the fits at every scale (computed once)."""
        if self.fits is None:
            self.fits = np.array([self.filter.fit(lam) for lam in self.lams])
        return self.fits

    def kind(self, x: np.ndarray) -> np.ndarray:
        """per day (from the day before): +1 climb, 0 flat, -1 fall, from the fit's slope."""
        d = np.diff(x) * 7
        return np.r_[0, np.where(d > self.FLAT_PER_WEEK, 1, np.where(d < -self.FLAT_PER_WEEK, -1, 0))]

    def peak_days(self, x: np.ndarray) -> np.ndarray:
        """the peaks of one fit: where a climb gives way to a fall (a flat between them belongs to the peak), each
        at the raw line's highest day from the climb's last day to the fall's first."""
        k = self.kind(x)
        nz = np.flatnonzero(k)
        turn = np.flatnonzero((k[nz[:-1]] == 1) & (k[nz[1:]] == -1))
        y = self.ctl.to_numpy()
        lo, hi = nz[turn] - 1, nz[turn + 1]
        return np.array([a + int(np.argmax(y[a:b + 1])) for a, b in zip(lo, hi)], int)

    def peaks(self) -> pd.DataFrame:
        """every peak, followed as a ridge from the coarsest scale to the finest (a peak at the next finer scale
        within MATCH_DAYS is the same one; a peak with none there starts a new ridge). persistence: the share of the
        scales the ridge spans, so a peak the coarsest fits still show scores near 1 and a wobble near 0. Each
        ridge's day is the raw line's highest within MATCH_DAYS of where it ends at the finest scale."""
        fits = self.sweep()
        pos, top = np.array([], int), np.array([], int)
        for level in range(self.LEVELS - 1, -1, -1):
            p = self.peak_days(fits[level])
            if not p.size:
                continue
            if pos.size:
                i = np.clip(np.searchsorted(p, pos), 1, p.size) - 1      # nearest of p[i] / p[i + 1] per ridge
                j = np.minimum(i + 1, p.size - 1)
                near = np.where(np.abs(p[j] - pos) < np.abs(p[i] - pos), j, i)
                ok = np.abs(p[near] - pos) <= self.MATCH_DAYS
                d = np.abs(p[near] - pos)                                 # one ridge per peak: the closest
                order = np.lexsort((d, near))
                first = order[np.r_[True, near[order][1:] != near[order][:-1]]]
                take = np.zeros(pos.size, bool)
                take[first] = ok[first]
                pos = np.where(take, p[near], pos)
                new = np.setdiff1d(np.arange(p.size), near[take])
            else:
                new = np.arange(p.size)
            pos, top = np.r_[pos, p[new]], np.r_[top, np.full(new.size, level)]
        if not pos.size:
            return pd.DataFrame(columns=["date", "ctl", "persistence"])
        y = self.ctl.to_numpy()
        lo = np.maximum(pos - self.MATCH_DAYS, 0)
        at = np.array([a + int(np.argmax(y[a:b + 1])) for a, b in zip(lo, pos + self.MATCH_DAYS)], int)
        o = np.lexsort((-top, at))
        at, top = at[o], top[o]
        group = np.cumsum(np.r_[True, np.diff(at) > self.MATCH_DAYS])     # ridges that met on one top: one peak
        o = np.lexsort((-top, group))
        keep = o[np.r_[True, group[o][1:] != group[o][:-1]]]
        return pd.DataFrame({"date": self.ctl.index[at[keep]], "ctl": y[at[keep]],
                             "persistence": (top[keep] + 1) / self.LEVELS})

    def swings(self, min_persistence: float | None = None) -> pd.DataFrame:
        """the climb to each peak that holds over at least min_persistence of the scales (default MIN_PERSISTENCE)
        and the fall after it, on the raw line: low = the lowest day since the previous peak, end = the lowest day
        before the next one. CTL at each, the climb's and the fall's days and size."""
        P = self.peaks()
        P = P[P.persistence >= (self.MIN_PERSISTENCE if min_persistence is None else min_persistence)]
        cols = ["low", "peak", "end", "persistence", "ctl_low", "ctl_peak", "ctl_end", "climb_days", "fall_days",
                "climb", "fall", "fall_pct"]
        if P.empty:
            return pd.DataFrame(columns=cols)
        y, idx = self.ctl.to_numpy(), self.ctl.index
        pk = idx.get_indexer(P.date)
        prev, nxt = np.r_[0, pk[:-1]], np.r_[pk[1:], y.size - 1]
        low = np.array([a + int(np.argmin(y[a:b + 1])) for a, b in zip(prev, pk)], int)
        end = np.array([a + int(np.argmin(y[a:b + 1])) for a, b in zip(pk, nxt)], int)
        return pd.DataFrame({"low": idx[low], "peak": idx[pk], "end": idx[end],
                             "persistence": P.persistence.to_numpy(),
                             "ctl_low": y[low], "ctl_peak": y[pk], "ctl_end": y[end],
                             "climb_days": pk - low, "fall_days": end - pk,
                             "climb": y[pk] - y[low], "fall": y[pk] - y[end],
                             "fall_pct": (y[pk] - y[end]) / np.where(y[pk] > 0, y[pk], np.nan) * 100})[cols]

    def plateaus(self) -> pd.DataFrame:
        """stretches where load held: on each day the fit moves less than LEVEL_PER_WEEK of CTL a week at
        MIN_PERSISTENCE of the scales or more, CTL is NEAR_HIGH of its last HIGH_DAYS' highest or above (held near
        the top, not low in a break), for PLATEAU_DAYS or more. Checked on the raw line too: over the stretch it
        moves less than LEVEL_PER_WEEK a week (of its mean) and its lowest is NEAR_HIGH of its highest or above, so a
        slow climb or a real peak inside is not called a hold. Raw CTL at both ends, its lowest and highest, and the
        raw change a week over the stretch."""
        fits = self.sweep()
        y = self.ctl.to_numpy()
        step = np.abs(np.diff(fits, axis=1)) * 7 / np.maximum(fits[:, 1:], 1e-9)
        level = np.r_[False, (step <= self.LEVEL_PER_WEEK).mean(axis=0) >= self.MIN_PERSISTENCE]
        high = y >= self.NEAR_HIGH * self.ctl.rolling(self.HIGH_DAYS, min_periods=1).max().to_numpy()
        edge = np.diff(np.r_[0, (level & high).astype(np.int8), 0])
        a, b = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1) - 1
        keep = b - a + 1 >= self.PLATEAU_DAYS
        a, b = a[keep], b[keep]
        cols = ["start", "end", "days", "ctl_start", "ctl_end", "ctl_min", "ctl_max", "per_week"]
        if not a.size:
            return pd.DataFrame(columns=cols)
        lo = np.array([y[i:j + 1].min() for i, j in zip(a, b)])
        hi = np.array([y[i:j + 1].max() for i, j in zip(a, b)])
        mean = np.array([y[i:j + 1].mean() for i, j in zip(a, b)])
        held = (np.abs(y[b] - y[a]) / (b - a) * 7 <= self.LEVEL_PER_WEEK * mean) & (lo >= self.NEAR_HIGH * hi)
        a, b, lo, hi = a[held], b[held], lo[held], hi[held]
        if not a.size:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame({"start": self.ctl.index[a], "end": self.ctl.index[b], "days": b - a + 1,
                             "ctl_start": y[a], "ctl_end": y[b], "ctl_min": lo, "ctl_max": hi,
                             "per_week": (y[b] - y[a]) / np.maximum(b - a, 1) * 7})[cols]

    @staticmethod
    def turn_at_extremes(y: np.ndarray, lab: np.ndarray) -> None:
        """make every climb end at its raw high and every fall at its raw low (in place). A plateau cutting into a
        swing, or a peak too small to be a swing of its own, can leave a 'climb' that tops out halfway and comes back
        down: its days after the high become a fall, and days before its low (still falling into it) a fall too;
        the same mirrored for falls. One pass over the stretches, not the days."""
        cut = np.flatnonzero(np.diff(lab)) + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, y.size] - 1):
            k = int(lab[a])
            if k not in (1, -1):
                continue
            s = max(a - 1, 0)                                # a stretch starts the day before its first step
            seg = y[s:b + 1] * k                             # a fall is a climb of -y
            m = b - int(np.argmax(seg[::-1]))                # the last day at the high (ties: no flat 'fall')
            i = s + int(np.argmin(seg[:m - s + 1]))
            lab[m + 1:b + 1] = -k
            lab[a:i + 1] = -k

    def hold_between_turns(self, y: np.ndarray, sw: np.ndarray, a: int, b: int) -> tuple[int, int]:
        """a plateau's days a..b (found on the smoothed fits) moved to the turns of the raw line next to it: entered
        from a climb it starts at the highest day of its first half (the climb runs to its top), left by a fall it
        ends at the highest day of its second half (the fall starts at the last high); the lowest day where the
        neighbour is the other way round. sw: the swings' labels (1 climb, -1 fall). Returns the turn days s, e: the
        hold is s + 1..e."""
        w = max((b - a + 1) // 2, 1)
        before = int(sw[a - 1]) if a > 0 else 0
        after = int(sw[b + 1]) if b + 1 < y.size else 0
        s = a + int(np.argmax(y[a:a + w] * before)) if before in (1, -1) else a - 1
        e = b - int(np.argmax(y[b - w + 1:b + 1][::-1] * -after)) if after in (1, -1) else b    # its last day
        return s, e

    def stretches(self) -> pd.DataFrame:
        """the line cut into stretches that don't overlap, for showing: every day is in a climb (a swing's low to
        its peak), a fall (peak to the next low) or a plateau, a plateau winning where they meet (a small peak inside
        a held stretch is part of the hold). kind, start, end, days, CTL at both ends (raw), lowest and highest."""
        y = self.ctl.to_numpy()
        lab = np.full(y.size, -2, np.int8)                  # -2 none, 1 climb, -1 fall, 0 plateau
        idx = self.ctl.index
        S, P = self.swings(), self.plateaus()
        pos = {k: idx.get_indexer(S[k]) for k in ("low", "peak", "end")} if len(S) else {}
        if len(S):
            cover = np.zeros(y.size + 1, int)               # climbs then falls, by difference arrays (no day loop)
            np.add.at(cover, pos["low"] + 1, 1)
            np.add.at(cover, pos["peak"] + 1, -1)
            lab[np.cumsum(cover)[:-1] > 0] = 1
            cover[:] = 0
            np.add.at(cover, pos["peak"] + 1, 1)
            np.add.at(cover, pos["end"] + 1, -1)
            lab[np.cumsum(cover)[:-1] > 0] = -1
            first, last = pos["low"][0], pos["end"][-1]     # into the first low, on from the last (the climb under
            if y[0] - y[first] > self.FLAT_PER_WEEK:        # way) where the line moved: turn_at_extremes sets the
                lab[:first + 1] = -1                        # direction
            if y[-1] - y[last] > self.FLAT_PER_WEEK:
                lab[last + 1:] = 1
        sw = lab.copy()
        for a, b in zip(idx.get_indexer(P.start), idx.get_indexer(P.end)):    # a few holds: loop over them
            s, e = self.hold_between_turns(y, sw, a, b)
            if e - s >= self.PLATEAU_DAYS:
                lab[s + 1:e + 1] = 0
        self.turn_at_extremes(y, lab)
        cut = np.flatnonzero(np.diff(lab)) + 1
        a, b = np.r_[0, cut], np.r_[cut, y.size] - 1
        keep = lab[a] != -2
        a, b, k = a[keep], b[keep], lab[a[keep]]
        a = np.where(k != 0, np.maximum(a - 1, 0), a)       # a climb / fall starts on the day before its first step
        cols = ["kind", "start", "end", "days", "ctl_start", "ctl_end", "ctl_min", "ctl_max"]
        if not a.size:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame({"kind": np.array(["plateau", "climb", "fall"])[k], "start": idx[a], "end": idx[b],
                             "days": b - a + (k == 0), "ctl_start": y[a], "ctl_end": y[b],
                             "ctl_min": [y[i:j + 1].min() for i, j in zip(a, b)],
                             "ctl_max": [y[i:j + 1].max() for i, j in zip(a, b)]})[cols]

    def ramps(self) -> pd.DataFrame:
        """each climb of stretches() and what followed it. Rates in CTL points a week: per_week from its low to its
        top, slope the least-squares line through it, steep_1w / 2w / 4w its steepest rise over that many weeks
        (empty where the climb is shorter). Then the hold after it (hold_days, 0 without one) and the fall after
        that: fall_days, fall (CTL points from the climb's top to the fall's low), fall_pct (of the top) - empty for
        a climb no fall has followed yet."""
        T = self.stretches()
        cols = ["start", "end", "days", "ctl_start", "ctl_end", "climb", "per_week", "slope", "steep_1w", "steep_2w",
                "steep_4w", "hold_days", "fall_days", "fall", "fall_pct"]
        c = np.flatnonzero(T.kind.to_numpy() == "climb")
        if not c.size:
            return pd.DataFrame(columns=cols)
        y, idx = self.ctl.to_numpy(), self.ctl.index
        a, b = idx.get_indexer(T.start.iloc[c]), idx.get_indexer(T.end.iloc[c])
        steep = {}
        for w in (1, 2, 4):
            d = y[7 * w:] - y[:-7 * w]                      # rise over w weeks from each day
            steep[f"steep_{w}w"] = [d[i:j - 7 * w + 1].max() / w if j - i >= 7 * w else np.nan for i, j in zip(a, b)]
        slope = [np.polyfit(np.arange(j - i + 1), y[i:j + 1], 1)[0] * 7 for i, j in zip(a, b)]
        kind = np.concatenate([T.kind.to_numpy().astype(str), ["", ""]])
        held = kind[c + 1] == "plateau"
        f = np.where(held, c + 2, c + 1)
        has = kind[f] == "fall"
        fi = np.minimum(f, len(T) - 1)
        top = y[b]
        fall = np.where(has, top - T.ctl_end.to_numpy()[fi], np.nan)
        return pd.DataFrame({"start": T.start.iloc[c].to_numpy(), "end": T.end.iloc[c].to_numpy(), "days": b - a,
                             "ctl_start": y[a], "ctl_end": top, "climb": top - y[a],
                             "per_week": (top - y[a]) / np.maximum(b - a, 1) * 7, "slope": slope, **steep,
                             "hold_days": np.where(held, T.days.to_numpy()[np.minimum(c + 1, len(T) - 1)], 0),
                             "fall_days": np.where(has, T.days.to_numpy()[fi], np.nan), "fall": fall,
                             "fall_pct": fall / np.where(top > 0, top, np.nan) * 100})[cols]
