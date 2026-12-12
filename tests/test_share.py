"""goodpush share (share.SharePackage): a made-up athlete folder with ride ids, names, notes and settings in every
place the real data keeps them; the .zip must hold none of them and still open as an athlete folder."""
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

IDS = ["1111111111", "garmin_2222222222", "goodpush_1790000000"]
NOTE = "Felt rough on the climb past the old mill"
NAME = "Lakeside loop with friends"


@pytest.fixture
def athlete(tmp_path: Path):
    """the athlete folder: tables, JSON, an npz, a csv, the stream store (one ride only staged) and goodpush.toml."""
    pytest.importorskip("h5py")
    from goodpush.config import load_project
    from goodpush.io import streamstore
    root = tmp_path / "athlete"
    proc = root / "data" / "processed"
    (proc / "streams").mkdir(parents=True)
    (root / "reports").mkdir()
    (root / "goodpush.toml").write_text(
        '# my own comment about my coach\n[athlete]\nname = "Sam Rider"\ntimezone = "UTC"\n\n'
        f'[ingest]\nbad_power = ["{IDS[0]}"]\n\n[sync]\nhome = "laptop"\n\n[incyclist]\nfolder = "incyclist"\n\n'
        '[[events]]\ndate = "2026-05-01"\ntype = "race"\nnote = "Lakeside 100 at the lake"\n', encoding="utf-8")
    pd.DataFrame({"id": IDS, "name": [NAME, "Ramp test", "Ride"], "description": [NOTE, "", None],
                  "private_note": ["", "", "slept badly"], "gear": ["Blue bike", "", ""],
                  "filename": [f"activities/{IDS[0]}.gpx", "", ""], "type": ["Ride"] * 3,
                  "start_unix": [3.0, 1.0, 2.0], "tss": [50.0, 60.0, 70.0]}).to_parquet(proc / "activities.parquet")
    pd.DataFrame({"id": IDS[:2], "watts": [200.0, 250.0]}).to_parquet(proc / "intervals.parquet")
    pd.DataFrame({"id": IDS, "p": [1, 2, 3]}).to_csv(proc / "steady_windows.csv", index=False)
    pd.DataFrame({"id": IDS}).to_csv(proc / "activities.csv.gz")                 # a twin of the parquet: left out
    (proc / "plan_state.json").write_text(json.dumps({"planned": {"2026-05-02": {
        "title": "Ramp test", "compliance": {"ride_id": IDS[1], "ride_name": NAME}, "note": f"merged: {NOTE}"}}}),
        encoding="utf-8")
    (root / "reports" / "results.json").write_text(json.dumps({"illness": {
        "episode_notes": ["sick for days"], "episodes": [{"onset": "2026-01-02", "comeback_note": "2026-01-09"}]},
        f"files/{IDS[2]}.fit": 1}), encoding="utf-8")
    (proc / "hrv_sources.json").write_text(json.dumps({f"activities/{IDS[1]}.fit": 1}), encoding="utf-8")
    np.savez(proc / "physio_severe.npz", ids=np.array(IDS), share=np.ones((3, 2)))
    np.savez(proc / "physio_draws.npz", samples=np.ones(3))
    (proc / "jax_cache").mkdir()
    for i, a in enumerate(IDS):
        np.savez(proc / "streams" / f"{a}.npz", start=np.array([1.7e9 + i]), power=np.full(4, 200, np.float32),
                 heart_rate=np.full(4, 140, np.float32), cadence=np.full(4, 90, np.float32),
                 speed=np.full(4, 8, np.float32), altitude=np.array([np.nan, 500, 510, 505], np.float32) + 100 * i,
                 moving=np.ones(4, bool))
        if i == 1:
            streamstore.pack(proc, progress=lambda *a: None)      # the first two packed, the third only staged
    return load_project(root)


def test_share_package_has_no_ids_or_words(athlete, tmp_path):
    import h5py

    from goodpush.share import SharePackage
    out = tmp_path / "out" / "goodpush_share_x.zip"
    m = SharePackage(athlete).write(out, progress=lambda *a: None)
    with zipfile.ZipFile(out) as z:
        z.extractall(tmp_path / "open")
        raw = {n: z.read(n) for n in z.namelist()}
    for n, body in raw.items():                     # the text files, byte for byte
        if n.endswith((".json", ".csv", ".toml", ".txt")):
            text = body.decode("utf-8")
            for bad in (*IDS, "2222222222", NOTE, NAME, "Sam Rider", "laptop", "coach", "Lakeside 100", "slept"):
                assert bad not in text, (n, bad)
    root = tmp_path / "open" / "goodpush_share_x"
    proc = root / "data" / "processed"
    assert {p.name for p in proc.iterdir()} == {"activities.parquet", "intervals.parquet", "steady_windows.csv",
                                                "plan_state.json", "physio_severe.npz", "streams.h5"}
    assert {"activities.csv.gz", "hrv_sources.json", "physio_draws.npz", "jax_cache/"} <= set(m["left_out"])
    acts = pd.read_parquet(proc / "activities.parquet")
    new = dict(zip(acts["start_unix"], acts["id"]))
    assert [new[1.0], new[2.0], new[3.0]] == ["garmin_a00001", "goodpush_a00002", "a00003"]    # in date order
    assert set(acts["name"]) | set(acts["description"].dropna()) | set(acts["gear"]) | set(acts["filename"]) == {""}
    assert list(acts["type"]) == ["Ride"] * 3
    assert list(pd.read_parquet(proc / "intervals.parquet")["id"]) == ["a00003", "garmin_a00001"]
    assert list(pd.read_csv(proc / "steady_windows.csv")["id"]) == ["a00003", "garmin_a00001", "goodpush_a00002"]
    day = json.loads((proc / "plan_state.json").read_text(encoding="utf-8"))["planned"]["2026-05-02"]
    assert day["title"] == "Ramp test" and day["compliance"] == {"ride_id": "garmin_a00001", "ride_name": ""}
    assert day["note"] == ""
    res = json.loads((root / "reports" / "results.json").read_text(encoding="utf-8"))
    assert res["illness"]["episode_notes"] == [""] and res["illness"]["episodes"][0]["comeback_note"] == "2026-01-09"
    assert "files/goodpush_a00002.fit" in res
    with np.load(proc / "physio_severe.npz") as z:
        assert list(z["ids"]) == ["a00003", "garmin_a00001", "goodpush_a00002"]
    with h5py.File(proc / "streams.h5") as h:
        g = h["ride"]
        ids = [x.decode() for x in g["ids"][:]]
        assert sorted(ids) == sorted(new.values())                   # the staged-only ride too
        alt = g["altitude"][:]
        for o, n in zip(g["offset"][:], g["length"][:]):
            np.testing.assert_array_equal(alt[o:o + n], np.array([np.nan, 0, 10, 5], np.float32))
    cfg = (root / "goodpush.toml").read_text(encoding="utf-8")
    assert "[sync]" not in cfg and "[incyclist]" not in cfg and 'bad_power = ["a00003"]' in cfg
    assert 'type = "race"' in cfg and 'date = "2026-05-01"' in cfg


def test_share_check_stops_a_leak(athlete, tmp_path):
    """a file the sanitising missed (here: one written after it) stops the package, naming it."""
    from goodpush.share import RideText, ShareLeak, SharePackage
    pkg = SharePackage(athlete)
    pkg.text = RideText(IDS, [NOTE])
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / "ok.json").write_text(json.dumps({"id": "a00001"}), encoding="utf-8")
    pkg.check(folder)
    (folder / "late.json").write_text(json.dumps({"x": [f"before {NOTE} after"]}), encoding="utf-8")
    (folder / f"{IDS[0]}.txt").write_text("", encoding="utf-8")
    with pytest.raises(ShareLeak, match=r"1111111111\.txt.*late\.json"):
        pkg.check(folder)


def test_the_app_shares_from_settings(athlete, tmp_path, monkeypatch):
    """Settings > Backup and sharing > Share: a job writes the sanitised .zip to Downloads; a leak fails the job and
    writes nothing; the page has the button and only offers it on the computer running the app."""
    import time

    import goodpush.cli
    from goodpush.app.server import AthleteSwitch, DailyRanges, Data, Jobs, PeerHub
    from goodpush.share import ShareLeak, SharePackage
    monkeypatch.setattr(goodpush.cli, "_downloads_dir", lambda proj: tmp_path / "downloads")
    data, jobs = Data(athlete), Jobs()
    hub = PeerHub(data, jobs, 0)
    switch = AthleteSwitch(data, hub, DailyRanges(jobs, hub.home_here, lambda: data.proj))
    assert switch.share()
    for _ in range(400):
        if not jobs.status()["running"]:
            break
        time.sleep(0.05)
    st = jobs.status()
    assert st["ok"], st["log"]
    zipped = tmp_path / "downloads" / SharePackage.file_name()
    with zipfile.ZipFile(zipped) as z:
        assert any(n.endswith("data/processed/activities.parquet") for n in z.namelist())
    assert any("Saved" in line for line in st["log"])
    monkeypatch.setattr(SharePackage, "check", lambda self, folder: (_ for _ in ()).throw(ShareLeak("not sanitised")))
    zipped.unlink()
    assert switch.share()
    for _ in range(400):
        if not jobs.status()["running"]:
            break
        time.sleep(0.05)
    assert jobs.status()["ok"] is False and not zipped.exists()
    root = Path(__file__).parents[1] / "src/goodpush/app"
    js = (root / "static/js/pages/settings.js").read_text(encoding="utf-8")
    assert 'action: "athlete_share"' in js and '$("#shgo")?.addEventListener("click", () => this.share())' in js
    server = (root / "server.py").read_text(encoding="utf-8")
    assert '("athlete_backup", "athlete_restore", "athlete_share")' in server     # local-only, like backup
