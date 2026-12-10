import gzip
import io
import json

import pandas as pd
import pytest

from goodpush.io.strava import LocalStart
from goodpush.sync.intervals_icu import IcuPull, IcuRateLimited, IntervalsIcu, IntervalsIcuError


class FakeIcu(IntervalsIcu):
    """intervals.icu without the network: records the calls."""

    def __init__(self, key="k" * 20):
        super().__init__(key)
        self.calls = []

    def request(self, method, path, body=None):
        self.calls.append((method, path, body))
        return {"name": "Rider"} if path == "" else None


def plan(tmp_path, sessions):
    d = tmp_path / "plan"
    (d / "workouts").mkdir(parents=True, exist_ok=True)
    for s in sessions:
        if s.get("icu"):
            (d / "workouts" / s["icu"]).write_text(f"- 10m 55%\n# {s['title']}\n", encoding="utf-8")
    (d / "plan.json").write_text(json.dumps({"sessions": sessions}), encoding="utf-8")
    return d


def session(date, title, key=None, icu=True):
    return {"date": date, "key": key or date, "title": title, "minutes": 60, "tss": 50,
            "icu": f"gp_{date}_{title}.txt" if icu else ""}


def test_push_upserts_the_coming_days_and_removes_dropped_ones(tmp_path, monkeypatch):
    monkeypatch.setenv("GOODPUSH_SECRETS", str(tmp_path / "secrets"))
    today = pd.Timestamp("2026-11-23")
    d = plan(tmp_path, [session("2026-11-22", "Past"), session("2026-11-23", "Z2"), session("2026-11-23", "Second", "2026-11-23#2"),
                        session("2026-11-24", "Rest", icu=False), session("2026-11-25", "Threshold"),
                        session("2026-12-20", "Far")])
    icu = FakeIcu()
    res = icu.push(d, today, progress=lambda m: None)
    (method, path, evs), = icu.calls                       # nothing sent before: nothing to delete
    assert (method, path) == ("POST", "/events/bulk?upsert=true") and res["sent"] == 3
    assert [e["external_id"] for e in evs] == ["goodpush_2026-11-23", "goodpush_2026-11-23#2", "goodpush_2026-11-25"]
    e = evs[0]
    assert e["category"] == "WORKOUT" and e["type"] == "Ride" and e["start_date_local"] == "2026-11-23T00:00:00"
    assert e["name"] == "GoodPush - Z2"
    assert e["description"].startswith("- 10m 55%") and e["moving_time"] == 3600 and e["icu_training_load"] == 50
    # the plan moves the threshold session and drops the second one: they are deleted, the rest updated
    d = plan(tmp_path, [session("2026-11-23", "Z2"), session("2026-11-26", "Threshold")])
    icu = FakeIcu()
    res = icu.push(d, today, progress=lambda m: None)
    assert [c[:2] for c in icu.calls] == [("POST", "/events/bulk?upsert=true"), ("PUT", "/events/bulk-delete")]
    assert icu.calls[1][2] == [{"external_id": "goodpush_2026-11-23#2"}, {"external_id": "goodpush_2026-11-25"}]
    assert res == {**res, "sent": 2, "deleted": 2} and IntervalsIcu.info()["last_push"]["deleted"] == 2
    # a day later yesterday's workout stays in intervals.icu (past days are left alone)
    icu = FakeIcu()
    icu.push(plan(tmp_path, [session("2026-11-26", "Threshold")]), today + pd.Timedelta(days=1), progress=lambda m: None)
    assert [c[0] for c in icu.calls] == ["POST"]


def test_key_is_checked_stored_and_forgotten(tmp_path, monkeypatch):
    monkeypatch.setenv("GOODPUSH_SECRETS", str(tmp_path / "secrets"))
    monkeypatch.setattr(IntervalsIcu, "request", FakeIcu.request)
    monkeypatch.setattr(IntervalsIcu, "calls", [], raising=False)
    with pytest.raises(ValueError):
        IntervalsIcu.save_key("short key")
    assert IntervalsIcu.save_key("  abcdefghijklmnop  ") == "Rider"
    assert IntervalsIcu().key == "abcdefghijklmnop" and IntervalsIcu.info()["configured"]
    IntervalsIcu.forget()
    assert not IntervalsIcu.info()["configured"]
    with pytest.raises(IntervalsIcuError):
        IntervalsIcu().push(tmp_path, pd.Timestamp("2026-11-23"))


def test_a_plan_written_without_intervals_text_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("GOODPUSH_SECRETS", str(tmp_path / "secrets"))
    old = {**session("2026-11-24", "Z2"), "fit": "gp_2026-11-24_Z2.fit"}
    del old["icu"]                                          # written by a goodpush without intervals.icu text
    d = plan(tmp_path, [old])
    assert IntervalsIcu.needs_files(d) and not IntervalsIcu.needs_files(tmp_path / "nothing")
    with pytest.raises(IntervalsIcuError, match="update the plan"):
        FakeIcu().push(d, pd.Timestamp("2026-11-23"), progress=lambda m: None)
    d = plan(tmp_path, [{**session("2026-11-24", "Z2"), "fit": "gp_2026-11-24_Z2.fit"}])
    assert not IntervalsIcu.needs_files(d)


def test_push_writes_an_old_plan_again_first(tmp_path, monkeypatch):
    monkeypatch.setenv("GOODPUSH_SECRETS", str(tmp_path / "secrets"))
    old = {**session("2026-11-24", "Z2"), "fit": "gp_2026-11-24_Z2.fit"}
    del old["icu"]
    d = plan(tmp_path, [old])
    icu = FakeIcu()
    res = icu.push(d, pd.Timestamp("2026-11-23"), progress=lambda m: None,
                   rewrite=lambda: plan(tmp_path, [{**session("2026-11-24", "Z2"), "fit": "gp_2026-11-24_Z2.fit"}]))
    assert res["sent"] == 1 and icu.calls[0][2][0]["external_id"] == "goodpush_2026-11-24"


# --- bringing rides and mornings in (IcuPull) -----------------------------------------------------------------
FIT = b"\x0e\x10\x00\x00\x00\x00\x00\x00.FIT" + b"\x00" * 100        # a FIT header: what IcuPull checks


def icu_activity(aid, start, **kw):
    return {"id": aid, "type": "VirtualRide", "name": f"ride {aid}", "start_date": start + "Z",
            "start_date_local": start, "elapsed_time": 3600, "moving_time": 3500, "icu_average_watts": 200,
            "icu_weighted_avg_watts": 210, "average_heartrate": 140, "icu_rpe": 6, **kw}


class FakePull(IntervalsIcu):
    """intervals.icu's activity list, files and wellness without the network; `limit`: a 429 after that many
    file downloads."""

    def __init__(self, acts, files, wellness=(), limit=None):
        super().__init__("k" * 20)
        self.acts, self.files, self.well, self.limit, self.got, self.paths = acts, files, list(wellness), limit, 0, []

    def request(self, method, path, body=None):
        self.paths.append(path)
        q = dict(x.split("=") for x in path.split("?")[1].split("&"))
        lo, hi = q["oldest"][:10], q["newest"][:10]
        if path.startswith("/activities"):
            return [a for a in self.acts if lo <= a.get("start_date_local", lo)[:10] <= hi]
        return [w for w in self.well if lo <= w["id"] <= hi]

    def fetch(self, method, url, body=None, accept="application/json"):
        if self.limit is not None and self.got >= self.limit:
            raise IcuRateLimited("slow down")
        self.got += 1
        return self.files.get(url.split("/")[-2], b"")


def test_pull_brings_the_whole_history_then_only_whats_new(tmp_path, monkeypatch):
    monkeypatch.setenv("GOODPUSH_SECRETS", str(tmp_path / "secrets"))
    acts = [icu_activity("i1", "2024-03-01T08:00:00"), icu_activity("i2", "2026-11-20T08:00:00", gear={"name": "Bike"}),
            icu_activity("i3", "2026-11-21T08:00:00"),                       # a manual entry: no file
            {"id": "i4", "_note": "STRAVA activities are not available via the API", "source": "STRAVA",
             "start_date_local": "2025-05-01T08:00:00"}]
    icu = FakePull(acts, {"i1": gzip.compress(FIT), "i2": FIT},
                   [{"id": "2026-11-20", "restingHR": 48, "hrv": 70, "sleepSecs": 27000}])
    pull = IcuPull(tmp_path / "icu", icu)
    r = pull.sync(progress=lambda m: None, today=pd.Timestamp("2026-11-22"))
    assert (r["activities"], r["files"], r["strava_only"], r["total"], r["days"]) == (3, 2, 1, 3, 1)
    assert (tmp_path / "icu" / "activities" / "icu_i1.fit").read_bytes() == FIT     # gzip opened
    t = pd.read_csv(pull.table, dtype=str, keep_default_na=False).set_index("id")
    assert list(t.index) == ["icu_i1", "icu_i2", "icu_i3"]
    assert t.loc["icu_i2", "type"] == "Virtual Ride" and t.loc["icu_i2", "gear"] == "Bike"
    assert t.loc["icu_i2", "perceived_exertion"] == "6" and t.loc["icu_i3", "filename"] == ""
    assert IntervalsIcu.info()["last_pull"]["total"] == 3
    first = len(icu.paths)
    assert first > 2 * (2026 - IcuPull.FIRST_YEAR)                    # every year, activities and wellness
    # next update: from the newest ride (3 days back), nothing downloaded again
    icu.acts.append(icu_activity("i5", "2026-11-23T08:00:00"))
    icu.files["i5"] = FIT
    icu.got = 0
    r = pull.sync(progress=lambda m: None, today=pd.Timestamp("2026-11-23"))
    assert (r["files"], r["total"], icu.got) == (1, 4, 2)               # i5, and i3 (still no file) asked again
    assert len(icu.paths) - first == 2                                  # one listing, one wellness request


def test_a_table_from_before_local_days_is_listed_again_once_without_downloads(tmp_path, monkeypatch):
    monkeypatch.setenv("GOODPUSH_SECRETS", str(tmp_path / "secrets"))
    acts = [icu_activity("i1", "2024-03-01T20:00:00", start_date="2024-03-02T04:00:00Z"),
            icu_activity("i2", "2026-11-20T08:00:00")]
    icu = FakePull(acts, {"i1": FIT, "i2": FIT})
    pull = IcuPull(tmp_path / "icu", icu)
    pull.sync(progress=lambda m: None, today=pd.Timestamp("2026-11-22"))
    t = pd.read_csv(pull.table, dtype=str, keep_default_na=False)
    t.drop(columns=[LocalStart.COLUMN]).to_csv(pull.table, index=False)       # as an older goodpush wrote it
    icu.got = 0
    r = pull.sync(progress=lambda m: None, today=pd.Timestamp("2026-11-22"))
    t = pd.read_csv(pull.table, dtype=str, keep_default_na=False).set_index("id")
    assert (r["redated"], r["files"], icu.got) == (2, 0, 0)                  # every ride again, no file again
    assert t.loc["icu_i1", LocalStart.COLUMN] == "-480.0"
    r = pull.sync(progress=lambda m: None, today=pd.Timestamp("2026-11-22"))
    assert r["redated"] == 0                                                 # once


def test_pull_stopped_by_a_rate_limit_keeps_what_it_got_and_goes_on(tmp_path, monkeypatch):
    monkeypatch.setenv("GOODPUSH_SECRETS", str(tmp_path / "secrets"))
    acts = [icu_activity(f"i{k}", f"2026-0{k}-01T08:00:00") for k in range(1, 6)]
    icu = FakePull(acts, {a["id"]: FIT for a in acts}, limit=2)
    pull = IcuPull(tmp_path / "icu", icu)
    r = pull.sync(progress=lambda m: None, today=pd.Timestamp("2026-11-22"))
    assert r["stopped"] and r["total"] == 2 and r["days"] == 0
    icu.limit = None
    r = pull.sync(progress=lambda m: None, today=pd.Timestamp("2026-11-22"))
    assert not r["stopped"] and r["total"] == 5 and r["files"] == 3


def test_pull_is_on_only_when_chosen_and_keyed(tmp_path, monkeypatch):
    from goodpush.config import DEFAULTS
    monkeypatch.setenv("GOODPUSH_SECRETS", str(tmp_path / "secrets"))
    assert DEFAULTS["intervals_icu"]["pull"] is False
    assert not IcuPull.on({"intervals_icu": {"pull": True}})            # no key yet
    monkeypatch.setattr(IntervalsIcu, "request", FakeIcu.request)
    monkeypatch.setattr(IntervalsIcu, "calls", [], raising=False)
    IntervalsIcu.save_key("abcdefghijklmnop")
    assert IcuPull.on({"intervals_icu": {"pull": True}}) and not IcuPull.on({})


def test_pulled_rides_join_the_activities_after_garmin(tmp_path):
    from goodpush.io.strava import API_COLUMNS, GARMIN_TABLE, load_activities_csv
    g, i = tmp_path / "garmin" / "activities", tmp_path / "icu" / "activities"
    g.mkdir(parents=True)
    pd.DataFrame([{"id": "garmin_1", "start_utc": "2026-11-20T08:00:30Z", "name": "watch", "type": "Ride",
                   "elapsed_s": 3600, "filename": "garmin_1.fit"}], columns=API_COLUMNS).to_csv(g / GARMIN_TABLE, index=False)
    pull = IcuPull(tmp_path / "icu", FakeIcu())
    pull.write_rows(pull.old_rows(), [IcuPull.row(icu_activity("a", "2026-11-20T08:00:00"), "icu_a.fit"),
                                      IcuPull.row(icu_activity("b", "2026-11-21T08:00:00"), "icu_b.fit")])
    df = load_activities_csv(tmp_path / "strava", tmp_path / "garmin", icu_dir=tmp_path / "icu")
    assert list(df["id"]) == ["garmin_1", "icu_b"]                     # the same ride once: Garmin's
    assert df.loc[0, "also"] == "icu_a" and df.loc[1, "is_cycling"]
    assert (tmp_path / "strava" / df.loc[1, "filename"]).resolve() == (i / "icu_b.fit").resolve()


def test_icu_mornings_fill_garmins_gaps_and_hrv_is_never_mixed(tmp_path):
    from goodpush.io.icu_wellness import IcuWellness
    d = tmp_path / "wellness"
    d.mkdir()
    (d / "2026.json").write_text(json.dumps([
        {"id": "2026-11-20", "restingHR": 48, "hrv": 70, "sleepSecs": 27000, "sleepScore": 80, "weight": 70.5},
        {"id": "2026-11-21", "restingHR": 300, "hrv": 72, "ctl": 50},          # an impossible resting HR
        {"id": "2026-11-22", "ctl": 51, "atl": 60}]), encoding="utf-8")       # intervals.icu's own numbers only
    icu = IcuWellness.load(tmp_path)
    assert list(icu.index.strftime("%Y-%m-%d")) == ["2026-11-20", "2026-11-21"]
    assert icu.loc["2026-11-20", "sleep_h"] == 7.5 and pd.isna(icu.loc["2026-11-21", "rhr"])
    idx = pd.DatetimeIndex(pd.to_datetime(["2026-11-20", "2026-11-21"]), name="date")
    garmin = pd.DataFrame({"rhr": [50.0, float("nan")], "hrv": [60.0, float("nan")], "sleep_h": [8.0, 7.0]}, index=idx)
    m = IcuWellness.merge(garmin, icu)
    assert m.loc["2026-11-20", "rhr"] == 50 and m.loc["2026-11-20", "weight"] == 70.5       # Garmin wins, gaps filled
    assert pd.isna(m.loc["2026-11-21", "hrv"])                          # Garmin has HRV: intervals.icu's isn't mixed in
    only = IcuWellness.merge(garmin.drop(columns="hrv"), icu)
    assert only.loc["2026-11-21", "hrv"] == 72
    assert IcuWellness.load(tmp_path / "nothing").empty


def test_choosing_intervals_icu_saves_the_key_turns_the_pull_on_and_starts_it(tmp_path, monkeypatch):
    """The setup's intervals.icu choice: the key with pull = true sets [intervals_icu] pull and starts the update."""
    import threading
    import time
    import tomllib
    import urllib.request
    from http.server import ThreadingHTTPServer
    from goodpush.app import server
    from goodpush.config import init_project, load_project
    from goodpush.sync import write_secret
    monkeypatch.setenv("GOODPUSH_SECRETS", str(tmp_path / "secrets"))
    monkeypatch.setattr(IntervalsIcu, "save_key", classmethod(
        lambda cls, key: write_secret(cls.KEY_FILE, {"key": key}) and "Rider"))
    ran = []
    monkeypatch.setattr(server, "_garmin_sync", lambda proj, log: ran.append(IcuPull.on(proj.cfg)))
    init_project(tmp_path / "p")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(load_project(tmp_path / "p"), "k" * 20,
                                                                     lan=False, warm=False))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}/api/action",
                                     json.dumps({"action": "icu_key", "key": "a" * 20, "pull": True}).encode(),
                                     {"Content-Type": "application/json", "X-GoodPush": "1"})
        with urllib.request.urlopen(req) as r:
            answer = json.loads(r.read())
        for _ in range(50):
            if ran:
                break
            time.sleep(0.05)
        assert answer["started"] and ran == [True]
        cfg = tomllib.loads((tmp_path / "p" / "goodpush.toml").read_text(encoding="utf-8"))
        assert cfg["garmin"]["auto_sync_hours"] == server.AutoSync.DAILY_HOURS      # checked daily from now on
        assert tomllib.loads((tmp_path / "p" / "goodpush.toml").read_text(encoding="utf-8"))["intervals_icu"]["pull"]
    finally:
        srv.shutdown()


def test_update_now_pulls_from_intervals_icu_alone_when_there_is_no_garmin_key(tmp_path, monkeypatch):
    from goodpush.app import server
    from goodpush.config import init_project, load_project
    from goodpush.sync import garmin_api
    proj = load_project(init_project(tmp_path / "p").root)
    calls = []
    monkeypatch.setattr(IcuPull, "on", classmethod(lambda cls, cfg: True))
    monkeypatch.setattr(IcuPull, "sync", lambda self, progress=print: calls.append("icu") or {"files": 1, "days": 0})
    monkeypatch.setattr(garmin_api, "has_key", lambda: False)
    monkeypatch.setattr(garmin_api, "sync", lambda *a, **k: calls.append("garmin"))
    monkeypatch.setattr(server, "_full_rebuild", lambda proj, log: calls.append("rebuild"))
    assert server._garmin_sync(proj, lambda m: None) is True
    assert calls == ["icu", "rebuild"]


def test_a_rider_without_garmin_gets_numeric_mornings_from_intervals_icu(tmp_path):
    """No Garmin data at all: the merged wellness table stays numbers (an empty Garmin table was text-typed, and
    the analysis after it failed on 'str' columns)."""
    from goodpush.io.garmin import load_wellness
    from goodpush.io.icu_wellness import IcuWellness
    (tmp_path / "icu" / "wellness").mkdir(parents=True)
    (tmp_path / "icu" / "wellness" / "2026.json").write_text(json.dumps(
        [{"id": "2026-11-20", "restingHR": 48, "hrv": 70, "sleepSecs": 27000}]), encoding="utf-8")
    garmin, _ = load_wellness(tmp_path / "no_garmin", scan_zips=False)
    m = IcuWellness.merge(garmin, IcuWellness.load(tmp_path / "icu"))
    assert all(pd.api.types.is_float_dtype(t) for t in m.dtypes) and m.loc["2026-11-20", "rhr"] == 48


def test_automatic_checks_follow_the_last_update_not_the_app_start():
    """A daily check also happens for an app opened every morning: due once the oldest connected source's last
    update is `hours` old; never in the app's first minutes; a failed try waits RETRY_S."""
    import time
    from goodpush.app.server import AutoSync
    t0 = time.time()
    auto = AutoSync(started=t0)
    now = t0 + AutoSync.SETTLE_S + 1
    iso = lambda h: (pd.Timestamp.fromtimestamp(now) - pd.Timedelta(hours=h)).isoformat(timespec="seconds")  # noqa: E731
    assert not auto.due(24, [iso(30)], now=t0 + 60)                    # the app just opened
    assert auto.due(24, [iso(30)], now=now) and not auto.due(24, [iso(3)], now=now)
    assert auto.due(24, [iso(3), iso(30)], now=now)                     # the source furthest behind counts
    assert auto.due(24, [""], now=now)                                  # connected, never updated
    assert not auto.due(0, [iso(30)], now=now) and not auto.due(24, [], now=now)   # off; nothing connected
    auto.tried = now
    assert not auto.due(24, [iso(30)], now=now + 60) and auto.due(24, [iso(30)], now=now + AutoSync.RETRY_S + 1)


def test_https_uses_the_systems_certificates_and_checks_them():
    """sync.TLS: the operating system's certificates (the macOS app has none of Python's own: "certificate verify
    failed"), with the certificate and the host name checked."""
    import ssl

    import truststore

    from goodpush.sync import TLS
    assert isinstance(TLS, truststore.SSLContext)
    assert TLS.verify_mode == ssl.CERT_REQUIRED and TLS.check_hostname


def test_every_call_to_a_service_passes_the_tls_context():
    """each urlopen in the package passes context=TLS, except to this computer's own app (http://127.0.0.1)"""
    import ast
    from pathlib import Path

    src = Path(__file__).parents[1] / "src" / "goodpush"
    missing = []
    for p in src.rglob("*.py"):
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "urlopen"):
                continue
            local = "http://127.0.0.1" in ast.unparse(node.args[0]) if node.args else False
            ctx = [k for k in node.keywords if k.arg == "context"]
            if not local and not (ctx and ast.unparse(ctx[0].value) == "TLS"):
                missing.append(f"{p.relative_to(src)}:{node.lineno}")
    assert not missing


class FakeUrlopen:
    """urllib.request.urlopen without the network: remembers the SSL context it was given."""
    context = None

    def __call__(self, req, timeout=None, context=None):
        self.context = context
        return io.BytesIO(b'{"name": "Rider"}')


def test_intervals_icu_requests_go_through_the_tls_context(monkeypatch):
    import urllib.request

    from goodpush.sync import TLS
    fake = FakeUrlopen()
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    assert IntervalsIcu("k" * 20).athlete_name() == "Rider"
    assert fake.context is TLS


def test_bring_in_from_is_garmin_intervals_icu_or_both(tmp_path, monkeypatch):
    """sync.DataSource: [garmin] pull and [intervals_icu] pull, each only with its key; Garmin stays on while
    intervals.icu isn't pulled (the only way in then)."""
    from goodpush.config import DEFAULTS
    from goodpush.sync import DataSource, garmin_api, write_secret
    monkeypatch.setenv("GOODPUSH_SECRETS", str(tmp_path / "secrets"))
    monkeypatch.setattr(garmin_api, "has_key", lambda: True)
    assert DEFAULTS["garmin"]["pull"] is True
    cfg = lambda g, i: {"garmin": {"pull": g}, "intervals_icu": {"pull": i}}       # noqa: E731
    assert DataSource.choice(cfg(True, True)) == "garmin"                # no intervals.icu key yet
    assert DataSource.choice(cfg(False, True)) == "garmin"               # ... so Garmin, whatever its switch says
    write_secret(IntervalsIcu.KEY_FILE, {"key": "a" * 20})
    assert [DataSource.choice(cfg(*c)) for c in ((True, True), (True, False), (False, True), (False, False))] == [
        "both", "garmin", "intervals_icu", "garmin"]
    assert DataSource.choice({}) == "garmin" and DataSource.label(cfg(True, True)) == "Garmin and intervals.icu"
    for choice in DataSource.CHOICES:                                    # what a choice saves reads back as it
        assert DataSource.choice(DataSource.settings(choice)) == choice
    with pytest.raises(ValueError):
        DataSource.settings("strava")
    monkeypatch.setattr(garmin_api, "has_key", lambda: False)
    assert DataSource.choice(cfg(True, True)) == "intervals_icu" and DataSource.choice(cfg(True, False)) == ""


@pytest.mark.parametrize("garmin, icu, pulled", [(True, True, ["garmin", "icu"]), (False, True, ["icu"]),
                                                  (True, False, ["garmin"])])
def test_update_now_brings_in_from_the_chosen_sources(tmp_path, monkeypatch, garmin, icu, pulled):
    from goodpush.app import server
    from goodpush.config import init_project, load_project
    from goodpush.sync import garmin_api, write_secret
    monkeypatch.setenv("GOODPUSH_SECRETS", str(tmp_path / "secrets"))
    write_secret(IntervalsIcu.KEY_FILE, {"key": "a" * 20})
    proj = load_project(init_project(tmp_path / "p").root)
    proj.cfg["garmin"]["pull"], proj.cfg["intervals_icu"]["pull"] = garmin, icu
    calls = []
    monkeypatch.setattr(garmin_api, "has_key", lambda: True)
    monkeypatch.setattr(garmin_api, "sync", lambda *a, **k: calls.append("garmin") or {"activities": 0, "days": 0})
    monkeypatch.setattr(IcuPull, "sync", lambda self, progress=print: calls.append("icu") or {"files": 0, "days": 0})
    server._garmin_sync(proj, lambda m: None)
    assert calls == pulled
    gh = type("NoFitbit", (), {"connected": lambda self: False})()
    assert len(server.AutoSync.last_updates(proj, gh)) == len(pulled)   # the automatic checks follow it too


def test_bring_in_from_is_saved_from_the_app(tmp_path, monkeypatch):
    """The data_source action: both switches into goodpush.toml, the state's choice; a source without its key
    is refused."""
    import threading
    import tomllib
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer
    from goodpush.app import server
    from goodpush.config import init_project, load_project
    from goodpush.sync import garmin_api, write_secret
    monkeypatch.setenv("GOODPUSH_SECRETS", str(tmp_path / "secrets"))
    monkeypatch.setattr(garmin_api, "has_key", lambda: True)
    init_project(tmp_path / "p")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(load_project(tmp_path / "p"), "k" * 20,
                                                                     lan=False, warm=False))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    post = lambda v: urllib.request.urlopen(urllib.request.Request(  # noqa: E731
        f"{base}/api/action", json.dumps({"action": "data_source", "value": v}).encode(),
        {"Content-Type": "application/json", "X-GoodPush": "1"}))
    try:
        with pytest.raises(urllib.error.HTTPError):
            post("intervals_icu")                                       # no intervals.icu key yet
        write_secret(IntervalsIcu.KEY_FILE, {"key": "a" * 20})
        post("intervals_icu").read()
        cfg = tomllib.loads((tmp_path / "p" / "goodpush.toml").read_text(encoding="utf-8"))
        assert cfg["garmin"]["pull"] is False and cfg["intervals_icu"]["pull"] is True
        with urllib.request.urlopen(f"{base}/api/state") as r:
            st = json.loads(r.read())
        assert st["data_source"] == "intervals_icu" and st["garmin_api"]["pull"] is False
        post("both").read()
        with urllib.request.urlopen(f"{base}/api/state") as r:
            assert json.loads(r.read())["data_source"] == "both"
    finally:
        srv.shutdown()
