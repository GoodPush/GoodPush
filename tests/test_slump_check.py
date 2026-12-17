"""SlumpCheck (checks/slump_check.py): the rule and a regression on many windows, out of sample."""
import numpy as np
import pandas as pd

from goodpush.checks.slump_check import SlumpCheck


def rider(days=1100, seed=5):
    """steady mornings with a 3-week HRV dip every ~100 days; fitness falls in the 4 weeks after each dip and a
    break starts a week into it"""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=days)
    hrv = 60 + rng.normal(0, 3, days)
    fit = np.zeros(days)
    starts = np.arange(150, days - 60, 100)
    for s in starts:
        hrv[s:s + 21] -= 7
        fit[s + 14:s + 42] -= 0.0012                    # log fitness a day
    d = pd.DataFrame({"hrv": hrv, "rhr": 50 + rng.normal(0, 1, days), "sleep_h": 7.4 + rng.normal(0, .4, days),
                      "bedtime_h": 22.75 + rng.normal(0, .3, days), "ctl": 50.0, "tsb": 0.0, "monotony": 1.0}, idx)
    fitness = pd.Series(250 * np.exp(np.cumsum(fit)), idx)
    breaks = [{"start": str((idx[s] + pd.Timedelta(days=7)).date()), "cause": "illness"} for s in starts] + \
        [{"start": "2024-01-01", "cause": "travel"}]      # not unplanned: left out
    return d, fitness, breaks


def test_folds_purge_the_days_around_each_test_stretch():
    d, fitness, breaks = rider()
    c = SlumpCheck(d, fitness, breaks)
    days = d.index[200:]
    folds = c.folds(days)
    assert len(folds) == c.FOLDS and sum(t.sum() for _, t in folds) == len(days)
    for train, test in folds:
        gap = np.abs(days[train].to_numpy()[:, None] - days[test].to_numpy()[None, :]).min()
        assert not (train & test).any() and gap > pd.Timedelta(days=c.PURGE)


def test_the_check_finds_a_signal_where_there_is_one_and_reads_both_at_the_rules_rate():
    d, fitness, breaks = rider()
    c = SlumpCheck(d, fitness, breaks)
    assert len(c.breaks) == len(breaks) - 1
    y = c.outcomes()
    assert y["break"].sum() == (c.BREAK_TO - c.BREAK_FROM + 1) * len(c.breaks)
    assert y["fall"].tail(c.FALL_DAYS).isna().all() and y["fall"].sum() > 0
    out = c.run()
    for name in ("fall", "break"):
        r = out[name]
        assert r["auc_regression"] > 0.75 and r["rule"]["episodes"] == r["regression_at_rule_rate"]["episodes"] > 0
        assert abs(r["rule"]["alert_share"] - r["regression_at_rule_rate"]["alert_share"]) < 0.01
        assert r["weights"][0][0].startswith("hrv_")    # (windows overlap: their signs can split, the lead is HRV)
        assert r["watch"]["episodes"] == r["rule"]["episodes"] and r["watch"]["alert_share"] >= r["rule"]["alert_share"]
        w = r["windows"]["scores"]
        assert abs(w["sleep_14d"]["auc"] - 0.5) <= w["sleep_14d"]["null_95"]     # sleep: nothing beyond chance
        assert set(r["windows"]["watch"]) == {f"{k} of {n}" for k, n in SlumpCheck.WATCH_RULES}
    w = out["fall"]["windows"]["scores"]                 # the dip lasts 3 weeks and the fall follows it: a week or
    assert w["recovery_7d"]["auc"] > w["recovery_1d"]["auc"] and w["recovery_7d"]["auc"] > 0.7   # two sees it
    assert w["recovery_7d"]["auc"] - 0.5 > w["recovery_7d"]["null_95"]           # beyond chance
    flat = SlumpCheck(d, None, [])                       # nothing to check against
    assert flat.run()["fall"]["note"] == "too few outcome days to check" and flat.run()["fall"]["weights"] == []
