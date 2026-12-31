"""Why fitness rose or fell over a stretch (models/fitness_change.py): the split of the model's path, and its reading."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from goodpush.models.fitness_change import FitnessChange

DAYS = pd.date_range("2026-01-05", periods=196, name="date")
START, END = DAYS[140], DAYS[167]                      # 4 weeks, with 20 weeks before


def change(training=0.0, unexplained=0.0, drift=0.0, hours=8.0, give=1.0, breaks=None, ill=(), **body):
    """a rider at 8 h a week; over START..END these changes (%), hours a week and body readings (z-scores)."""
    inside = (DAYS >= START) & (DAYS <= END)
    n = inside.sum()
    states = pd.DataFrame({FitnessChange.TRAINING: inside * training / n, FitnessChange.UNEXPLAINED: inside * unexplained / n,
                           FitnessChange.DRIFT: inside * drift / n, FitnessChange.VARIANCE: give ** 2 / n}, index=DAYS)
    daily = pd.DataFrame({"hours": np.where(inside, hours, 8.0) / 7, **{k: inside * v for k, v in body.items()}}, index=DAYS)
    return FitnessChange(states, daily, breaks, ill)


@pytest.mark.parametrize("reading, case", [
    ("rode_less", dict(training=-2.0, hours=4.0)),
    ("less_stimulus", dict(training=-2.0)),
    ("not_responding", dict(training=0.3, unexplained=-2.5)),
    ("not_responding", dict(training=-0.5, unexplained=-2.5, hours=4.0, hrv_z=-1.0)),     # not at a held load
    ("overreaching", dict(training=0.3, unexplained=-2.5, hrv_z=-1.0)),
    ("overreaching", dict(training=2.0, unexplained=-2.2, rhr_z=0.8)),                    # a plateau: gains that don't show
    ("illness", dict(training=0.3, unexplained=-2.5, hrv_z=-1.0, ill=[START + pd.Timedelta(days=9)])),
    ("time_off", dict(training=-2.0, hours=3.0, breaks=[dict(start="2026-05-28", end="2026-06-08", cause="travel")])),
    ("illness", dict(training=-2.0, hours=3.0, breaks=[dict(start="2026-05-28", end="2026-06-08", cause="illness")])),
    ("drift", dict(drift=-1.5)),
    ("unclear", dict(training=-0.2, unexplained=-0.8)),                                   # within its give or take
    ("unclear", dict(training=1.0, unexplained=-1.6, drift=-1.2, give=2.0)),               # drift, but not the most of it
    ("steady", dict(training=0.5, unexplained=-0.5, hrv_z=-1.0)),
    ("rose_training", dict(training=2.0, unexplained=0.5)),
    ("rose_unexplained", dict(training=0.5, unexplained=2.5)),
])
def test_each_cause_has_its_reading(reading, case):
    c = change(**case).of(START, END)
    assert c["reading"] == reading and c["title"] == FitnessChange.TITLES[reading] and c["why"]
    assert c["change"] == pytest.approx(c["training"] + c["unexplained"] + c["drift"], abs=0.02)
    assert c["give"] == pytest.approx(case.get("give", 1.0)) and c["usual_hours"] == pytest.approx(8.0)


def test_a_short_stretch_or_one_past_the_data_is_not_read():
    f = change(training=-2.0)
    assert f.of(START, START + pd.Timedelta(days=6))["reading"] is None
    assert f.of(DAYS[-1] + pd.Timedelta(days=1), DAYS[-1] + pd.Timedelta(days=40))["reading"] is None      # planned days
    assert f.of(DAYS[-20], DAYS[-1] + pd.Timedelta(days=40))["end"] == str(DAYS[-1].date())                # cut to ridden
    early = f.of(DAYS[0], DAYS[27])
    assert early["usual_hours"] is None and early["reading"]                # no weeks before: no usual, still read


def test_the_parts_add_up_to_the_models_path_and_find_an_unexplained_loss():
    """a synthetic rider on the same training throughout, with a loss put into the weekly noise of 4 weeks: the parts
    give the path's change, the loss is in the unexplained part of those weeks, the training part barely moves."""
    from goodpush.physio import PhysioModel
    from goodpush.physio.model import NOISE_SD
    from test_physio import synthetic
    m = PhysioModel(synthetic(n_days=140))
    z = m.spec.mean.copy()
    base = FitnessChange.parts(m, z)
    assert np.allclose(base[[FitnessChange.UNEXPLAINED, FitnessChange.DRIFT]], 0.0, atol=1e-9)
    eta = np.zeros((m.data.n_periods, 5))
    eta[10:14, 0] = -2.0                                            # MAP: 2 sds down, weeks 11-14
    o = m.spec.offsets["eta"]
    z[o:o + eta.size] = eta.ravel()
    P, tr = FitnessChange.parts(m, z), m.trajectory(z)
    fitness = 100 * np.log(tr["cp"] * tr["lt1"] * tr["map"]) / 3
    total = P[[FitnessChange.TRAINING, FitnessChange.UNEXPLAINED, FitnessChange.DRIFT]].sum(axis=1).to_numpy()
    assert np.allclose(np.cumsum(total)[:-1], fitness[1:] - fitness[0], atol=0.02)
    lost = P[FitnessChange.UNEXPLAINED].to_numpy()
    assert lost[70:98].sum() < -3.0 and np.allclose(np.r_[lost[:70], lost[98:]], 0.0, atol=1e-6)
    assert abs((P - base)[FitnessChange.TRAINING].iloc[70:98].sum()) < 0.25 * abs(lost[70:98].sum())
    week = P[FitnessChange.VARIANCE].iloc[:7].sum() ** 0.5          # a whole week: the model's own weekly size
    assert 100 * NOISE_SD[0] * 0.8 < week < 100 * NOISE_SD.sum()


def test_it_loads_from_the_athlete_folder_and_the_server_answers(tmp_path):
    from goodpush.app.server import make_handler
    from goodpush.models.physio import PhysioRun
    from test_diagnostics import project
    proj = project(tmp_path)
    proj.processed.mkdir(parents=True, exist_ok=True)
    proj.reports.mkdir(parents=True, exist_ok=True)
    assert FitnessChange.load(proj) is None
    f = change(training=0.3, unexplained=-2.5)
    f.daily.to_parquet(proj.processed / "daily.parquet")
    f.states[[FitnessChange.TRAINING]].to_parquet(proj.processed / PhysioRun.STATES)
    assert FitnessChange.load(proj) is None                         # a fit saved before the parts: waits for the next
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(proj, None, lan=False, warm=False))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/api/fitness_change"
    ask = f"{url}?start={START.date()}&end={END.date()}"
    try:
        with urllib.request.urlopen(ask) as r:
            assert json.loads(r.read())["missing"]
        f.states.to_parquet(proj.processed / PhysioRun.STATES)
        with urllib.request.urlopen(ask) as r:
            assert json.loads(r.read())["reading"] == "not_responding"
        day = str((START + pd.Timedelta(days=5)).date())
        (proj.reports / "results.json").write_text(json.dumps({"illness": {"episodes": [
            {"onset": day, "comeback_note": None}]}}), encoding="utf-8")
        with urllib.request.urlopen(ask) as r:
            assert json.loads(r.read())["reading"] == "illness"
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(url + "?start=nonsense")
        assert e.value.code == 400
    finally:
        srv.shutdown()


def test_the_saved_states_carry_the_parts(tmp_path):
    from goodpush.models.physio import PhysioRun
    from goodpush.physio import PhysioModel
    from test_physio import synthetic
    m = PhysioModel(synthetic())
    run = PhysioRun(SimpleNamespace(processed=tmp_path, reports=tmp_path, cfg={}))
    st = run.states(m, m.spec.mean, np.zeros((0, m.spec.size)))
    assert set(FitnessChange.COLUMNS) <= set(st) and st[list(FitnessChange.COLUMNS)].notna().all().all()


def test_the_fitness_page_shows_it_under_the_load_chart_not_in_its_pinned_card():
    from goodpush.app import server
    page = (server.STATIC / "js" / "pages" / "fitness.js").read_text(encoding="utf-8")
    pinned, _, after = page.partition('<div class="card md:sticky')[2].partition("${this.whyPanel().html()}")
    assert after and 'id="pmcsel"' in pinned and pinned.count("<div") == pinned.count("</div>") - 1   # the card closed
    assert "this.whyPanel().hide()" in page
