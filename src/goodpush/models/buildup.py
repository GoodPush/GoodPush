"""What did the build-up to your best performance look like, and which session types went with gains?

Uses the weekly table (with n_<workout type> counts from models.workouts).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .workouts import TYPES

GROUPS = {  # coarse groups for charts / tables
    "easy": ["recovery", "endurance"],
    "long": ["long_endurance"],
    "tempo/sweet spot": ["tempo", "sweetspot"],
    "threshold": ["threshold"],
    "vo2max/anaerobic": ["vo2max", "anaerobic"],
    "race/test": ["race", "test"],
}


def _n(W, t):
    c = f"n_{t}"
    return W[c] if c in W else pd.Series(0.0, index=W.index)


def peak_week(W: pd.DataFrame) -> pd.Timestamp | None:
    t = W["perf_test"].dropna()
    return t.idxmax() if len(t) else None


def block_table(W: pd.DataFrame, end: pd.Timestamp, weeks=52, block=4) -> pd.DataFrame:
    """The `weeks` before `end`, summarised in `block`-week chunks."""
    seg = W.loc[end - pd.Timedelta(weeks=weeks - 1): end]
    g = np.arange(len(seg)) // block
    hz = seg[[f"hz{i}_s" for i in range(1, 8)]]
    rows = []
    for k, part in seg.groupby(g):
        h = hz.loc[part.index].sum()
        r = {"start": part.index[0].date(), "hours_wk": part["hours"].mean(),
             "tss_wk": part["tss"].mean(), "ctl_end": part["ctl"].iloc[-1],
             "ramp_wk": (part["ctl"].iloc[-1] - W["ctl"].shift(1).loc[part.index[0]]) / len(part),
             "best_test": part["perf_test"].max(), "ef": part["ef"].mean(),
             "hr_z12": (h["hz1_s"] + h["hz2_s"]) / max(h.sum(), 1),
             "rest_days_wk": part["rest_days"].mean(), "sleep_h": part["sleep_h"].mean(),
             "rhr": part["rhr"].mean()}
        for t in TYPES:
            r[t] = _n(part, t).sum() / len(part)
        rows.append(r)
    return pd.DataFrame(rows)


def build_summary(W: pd.DataFrame, end: pd.Timestamp, weeks=16) -> dict:
    s = W.loc[end - pd.Timedelta(weeks=weeks - 1): end]
    hz = s[[f"hz{i}_s" for i in range(1, 8)]].sum()
    out = {"end": end.date(), "hours_wk": s["hours"].mean(), "ctl_end": s["ctl"].iloc[-1],
           "ctl_gain": s["ctl"].iloc[-1] - s["ctl"].iloc[0],
           "max_ramp_4wk": ((s["ctl"] - s["ctl"].shift(4)) / 4).max(),
           "hr_z12": (hz["hz1_s"] + hz["hz2_s"]) / max(hz.sum(), 1),
           "rest_days_wk": s["rest_days"].mean(), "sleep_h": s["sleep_h"].mean(),
           "long_wk": s["long"].mean(), "best_test": s["perf_test"].max()}
    for t in TYPES:
        out[t] = _n(s, t).mean()
    out["quality_wk"] = sum(out[t] for t in ("tempo", "sweetspot", "threshold", "vo2max",
                                             "anaerobic"))
    return out


def type_drivers(W: pd.DataFrame, n=8) -> pd.DataFrame:
    """Rank correlation of sessions/week of each type (n-week windows) with the change in
    tested power and aerobic efficiency over the same window."""
    y_p = (W["perf"] / W["perf"].shift(n) - 1) * 100
    ef = W["ef"].rolling(3, min_periods=1).mean()
    y_e = (ef / ef.shift(n) - 1) * 100
    feats = {f"{t}": _n(W, t).rolling(n).mean() for t in TYPES}
    feats["quality (tempo..vo2)"] = sum(_n(W, t) for t in ("tempo", "sweetspot", "threshold",
                                                           "vo2max", "anaerobic")).rolling(n).mean()
    feats["hours"] = W["hours"].rolling(n).mean()
    rows = []
    for k, x in feats.items():
        for name, y in (("power", y_p), ("efficiency", y_e)):
            m = x.notna() & y.notna() & (W["hours"] > 1)
            if m.sum() < 30 or x[m].nunique() < 3:
                continue
            rho, _ = spearmanr(x[m], y[m])
            n_eff = m.sum() / n
            rows.append({"feature": k, "target": name, "rho": float(rho), "weeks": int(m.sum()),
                         "notable": bool(abs(rho) * np.sqrt(max(n_eff - 2, 1)) > 2)})
    return pd.DataFrame(rows)


def buildup_analysis(W: pd.DataFrame) -> dict:
    """the year before your best tested power, and which session types went with gains. (The builds before each gain
    period and the ramp bands against illness were retired 2026-12-01: the climb / fall reviews and the ramp range
    (planning.load.RampRange) answer them from your load's own climbs.)"""
    pk = peak_week(W)
    return {"peak_week": pk, "peak_value": float(W["perf_test"].max()) if pk is not None else np.nan,
            "peak_blocks": block_table(W, pk) if pk is not None else pd.DataFrame(), "type_drivers": type_drivers(W)}
