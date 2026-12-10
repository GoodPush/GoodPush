"""goodpush backup / restore: a whole athlete to another computer that never meets this one (backup.py)."""
import json
import os
import re
import socket
import zipfile
from pathlib import Path

import pytest

from goodpush.athletes import Athletes
from goodpush.backup import Backup, BackupRules, Restore

TOML = """# my settings
[athlete]
name = "Test Rider"   # keep me

[sync]
home = "old-box"
serve = true

[paths]
downloads = "/somewhere/old"

[incyclist]
sync = true

# the trainer bar (a comment of the next table)
[ride]
x = 10
ftp_scale = 1.0
"""
OLD_TIME = 1_600_000_000_000_000_000


def athlete(root: Path) -> Path:
    files = {"goodpush.toml": TOML, "data/raw/strava/activities/r1.fit": "fit bytes",
             "data/processed/activities.parquet": "table", "data/processed/streams.h5": "h5" * 1000,
             "data/plans.json": "{}", "reports/results.json": "{}", "key.txt": "an old api key",
             "data/processed/jax_cache/x.bin": "cache", "data/processed/physio_nuts.ckpt": "running",
             "data/processed/_profile.pkl": "pickle", "logs/app.log": "log", ".goodpush-sync/base/a": "base",
             "data/uploads/export.zip": "a dropped export"}
    for rel, body in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(body, encoding="utf-8")
    os.utime(root / "data/raw/strava/activities/r1.fit", ns=(OLD_TIME, OLD_TIME))
    return root


def credentials(d: Path) -> Path:
    d.mkdir(parents=True)
    for n in ("garmin_personal_api.json", "intervals_icu.json", "peers.toml", "paired.toml", "peer_cert.pem",
              "peer_key.pem"):
        (d / n).write_text(json.dumps({"key": n}), encoding="utf-8")
    (d / "garmin_tokens").mkdir()
    (d / "garmin_tokens" / "oauth.json").write_text("{}", encoding="utf-8")
    return d


@pytest.fixture
def made(tmp_path):
    src = athlete(tmp_path / "old")
    out = tmp_path / "b.zip"
    m = Backup(src, "rider", credentials(tmp_path / "creds"), progress=lambda *a: None).write(out, "pass phrase")
    return out, m


def test_the_backup_holds_the_folder_and_seals_the_sign_ins(made):
    out, m = made
    names = set(zipfile.ZipFile(out).namelist())
    assert {"athlete/goodpush.toml", "athlete/data/raw/strava/activities/r1.fit", "athlete/data/processed/streams.h5",
            "athlete/reports/results.json", Backup.MANIFEST, Backup.SEALED} <= names
    assert not any(x in n for n in names for x in ("jax_cache", "physio_nuts", ".pkl", "logs/", ".goodpush-sync",
                                                   "key.txt", "uploads/"))
    assert m["sealed"] == ["athlete/key.txt", "credentials/garmin_personal_api.json", "credentials/garmin_tokens/"
                           "oauth.json", "credentials/intervals_icu.json"]           # no pairing files
    raw = zipfile.ZipFile(out).read(Backup.SEALED)
    assert b"garmin_personal_api" not in raw and b"api key" not in raw              # sealed, not readable
    assert m["machine"] == socket.gethostname()


@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_a_restore_puts_everything_in_its_place(made, tmp_path):
    out, m = made
    m["machine"] = "old-box"                     # made on the old computer, the athlete's home
    with zipfile.ZipFile(out, "a") as z:
        z.writestr(Backup.MANIFEST, json.dumps(m))     # (a second entry of the name: the last one is read)
    reg = Athletes(tmp_path / "machine")
    dest = tmp_path / "new" / "rider"
    done = Restore(out, folder=dest, reg=reg, progress=lambda *a: None).run("pass phrase")
    assert (dest / "data/raw/strava/activities/r1.fit").read_text(encoding="utf-8") == "fit bytes"
    assert (dest / "data/raw/strava/activities/r1.fit").stat().st_mtime_ns == OLD_TIME   # times kept
    assert (dest / "key.txt").read_text(encoding="utf-8") == "an old api key"
    creds = reg.secrets("rider")
    assert sorted(p.relative_to(creds).as_posix() for p in creds.rglob("*") if p.is_file()) == \
        ["garmin_personal_api.json", "garmin_tokens/oauth.json", "intervals_icu.json"]
    assert Athletes(tmp_path / "machine").folders["rider"] == dest.resolve()
    toml = (dest / "goodpush.toml").read_text(encoding="utf-8")
    assert "# keep me" in toml and "# the trainer bar" in toml and "ftp_scale = 1.0" in toml      # comments kept
    assert not any(k in toml for k in ("serve", "downloads", "sync = true", "x = 10"))     # the old computer's own
    assert done["home"] == socket.gethostname() and f'home = "{socket.gethostname()}"' in toml


def test_backup_and_restore_are_noted_for_diagnostics(made, tmp_path):
    """logs/backups.json on each computer: the last backup there, and where a restored athlete came from"""
    from types import SimpleNamespace
    from goodpush.app.diagnostics import Diagnostics
    out, m = made
    b = Backup.notes(tmp_path / "old")["backup"]
    assert b["file"] == str(out) and b["files"] == len(m["files"]) and b["sign_ins"] is True
    dest = tmp_path / "new"
    Restore(out, folder=dest, reg=Athletes(tmp_path / "machine"), progress=lambda *a: None).run("")
    rec = Backup.notes(dest)
    assert "backup" not in rec                                  # the old computer's note stays there (logs/)
    assert rec["restored"]["made"] == m["made"] and rec["restored"]["machine"] == socket.gethostname()
    facts = {f.label: f for f in Diagnostics(SimpleNamespace(root=dest)).backup_facts()}
    assert facts["Last backup"].value == "none from this computer" and "Last backup file" not in facts
    assert m["made"] in facts["Restored here"].value and facts["Restored from computer"].private
    facts = {f.label: f for f in Diagnostics(SimpleNamespace(root=tmp_path / "old")).backup_facts()}
    assert "sign-ins sealed" in facts["Last backup"].value and facts["Last backup file"].private
    assert not facts["Last backup"].private


@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_a_backup_from_a_newer_goodpush_is_refused(made, tmp_path):
    from goodpush.sync.peer import SYNC_FORMAT
    out, m = made
    assert m["sync_format"] == SYNC_FORMAT
    m["sync_format"], m["goodpush"] = SYNC_FORMAT + 1, "99.0"
    with zipfile.ZipFile(out, "a") as z:
        z.writestr(Backup.MANIFEST, json.dumps(m))
    with pytest.raises(ValueError, match="newer GoodPush"):
        Restore(out, folder=tmp_path / "new", reg=Athletes(tmp_path / "machine"))
    del m["sync_format"]                                        # a backup from before the field: restored
    with zipfile.ZipFile(out, "a") as z:
        z.writestr(Backup.MANIFEST, json.dumps(m))
    Restore(out, folder=tmp_path / "new", reg=Athletes(tmp_path / "machine"))


def test_a_backup_is_not_taken_for_a_garmin_export(tmp_path):
    """a backup holds data/raw/garmin/DI_CONNECT: dropped on the app it goes to Restore, not the Garmin import"""
    import io
    from types import SimpleNamespace
    from goodpush.app.server import save_upload
    from goodpush.importer import export_kind, import_path
    zb = io.BytesIO()
    with zipfile.ZipFile(zb, "w") as z:
        z.writestr(Backup.MANIFEST, "{}")
        z.writestr("athlete/data/raw/garmin/DI_CONNECT/DI-Connect-Fitness/x.json", "[]")
    proj = SimpleNamespace(processed=tmp_path / "data" / "processed")
    path, kind = save_upload(proj, io.BytesIO(zb.getvalue()), len(zb.getvalue()), "goodpush_backup_x.zip")
    assert kind == "backup" == export_kind(path)
    with pytest.raises(ValueError, match="GoodPush backup"):
        import_path(SimpleNamespace(path=lambda k: tmp_path / k), path)


def test_a_wrong_passphrase_writes_nothing_and_none_leaves_the_sign_ins_out(made, tmp_path):
    out, _ = made
    reg = Athletes(tmp_path / "machine")
    r = Restore(out, folder=tmp_path / "new", reg=reg, progress=lambda *a: None)
    with pytest.raises(ValueError, match="passphrase"):
        r.run("wrong")
    assert not (tmp_path / "new").exists() and "rider" not in Athletes(tmp_path / "machine").folders
    done = r.run("")
    assert done["sign_ins"] == [] and not (tmp_path / "new" / "key.txt").exists()
    assert (tmp_path / "new" / "data/plans.json").exists()


@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_a_restore_refuses_a_taken_name_a_full_folder_and_paths_outside(made, tmp_path):
    out, m = made
    reg = Athletes(tmp_path / "machine")
    reg.add("rider", tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="already"):
        Restore(out, reg=reg)
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="isn't empty"):
        Restore(out, name="two", folder=tmp_path / "full", reg=reg)
    m["files"]["../evil.txt"] = [1, OLD_TIME]
    with zipfile.ZipFile(out, "a") as z:
        z.writestr(Backup.MANIFEST, json.dumps(m))
    with pytest.raises(ValueError, match="outside"):
        Restore(out, name="three", folder=tmp_path / "new", reg=reg)
    assert not BackupRules.safe("D:x") and not BackupRules.safe("/x") and BackupRules.safe("data/a.fit")


def test_a_restore_asks_before_replacing_sign_ins_this_computer_has(made, tmp_path):
    out, _ = made
    reg = Athletes(tmp_path / "machine")
    mine = reg.secrets("rider") / "intervals_icu.json"
    mine.parent.mkdir(parents=True)
    mine.write_text('{"key": "this computer\'s"}', encoding="utf-8")
    r = Restore(out, folder=tmp_path / "new", reg=reg, progress=lambda *a: None)
    assert r.clashes(r.sign_ins("pass phrase")) == ["intervals_icu.json"]
    assert r.clashes(r.sign_ins("")) == []                         # no passphrase: no sign-ins, nothing to ask
    done = r.run("pass phrase", replace=False)
    assert done["kept"] == ["intervals_icu.json"] and "this computer" in mine.read_text(encoding="utf-8")
    r = Restore(out, name="again", folder=tmp_path / "new2", reg=reg, progress=lambda *a: None)
    mine2 = reg.secrets("again") / "intervals_icu.json"
    mine2.parent.mkdir(parents=True)
    mine2.write_text("{}", encoding="utf-8")
    done = r.run("pass phrase", replace=True)
    assert "intervals_icu.json" in done["sign_ins"] and json.loads(mine2.read_text(encoding="utf-8")) == \
        {"key": "intervals_icu.json"}


def finished(jobs) -> None:
    """the app's job done (10 s at most), and well"""
    import time
    for _ in range(200):
        if not jobs.status()["running"]:
            break
        time.sleep(0.05)
    assert jobs.status()["ok"], jobs.status()["log"]


def test_the_app_backs_up_and_restores_an_athlete(tmp_path, monkeypatch):
    """Settings > Backup: a job writes the .zip to Downloads; Restore asks about sign-ins there already, then adds
    the athlete as a job and shows them."""
    import goodpush.cli
    from goodpush.app.server import AthleteSwitch, DailyRanges, Data, Jobs, PeerHub
    from goodpush.config import init_project, load_project
    monkeypatch.setattr(goodpush.cli, "_downloads_dir", lambda proj: tmp_path / "downloads")
    monkeypatch.delenv("GOODPUSH_SECRETS", raising=False)               # (else the app may not switch athletes)
    monkeypatch.setattr(Athletes, "SET", None)
    reg = Athletes()
    init_project(tmp_path / "first")
    reg.add("first", tmp_path / "first")
    reg.secrets("first").mkdir(parents=True, exist_ok=True)
    (reg.secrets("first") / "garmin_personal_api.json").write_text('{"key": "k"}', encoding="utf-8")
    data, jobs = Data(load_project(athlete="first")), Jobs()
    hub = PeerHub(data, jobs, 0)
    switch = AthleteSwitch(data, hub, DailyRanges(jobs, hub.home_here, lambda: data.proj))
    assert switch.backup("pw")
    finished(jobs)
    [zipped] = (tmp_path / "downloads").glob("goodpush_backup_first_*.zip")
    with pytest.raises(ValueError, match="passphrase"):
        switch.restore(str(zipped), "wrong", "second", str(tmp_path / "second"), None)
    reg.secrets("second").mkdir(parents=True, exist_ok=True)
    (reg.secrets("second") / "garmin_personal_api.json").write_text('{"key": "other"}', encoding="utf-8")
    asked = switch.restore(f'"{zipped}"', "pw", "second", str(tmp_path / "second"), None)
    assert asked["answer"] == "replace" and "garmin_personal_api.json" in asked["ask"]
    assert not (tmp_path / "second").exists()                              # nothing written before the answer
    dropped = tmp_path / "first" / "data" / "uploads" / zipped.name       # as if dropped on the app (save_upload)
    dropped.parent.mkdir(parents=True)
    dropped.write_bytes(zipped.read_bytes())
    assert switch.restore(str(dropped), "pw", "second", str(tmp_path / "second"), True)["started"]
    finished(jobs)
    assert not dropped.exists() and zipped.exists()        # the dropped copy goes once restored, the user's own not
    assert data.proj.root == (tmp_path / "second").resolve()                # the app shows them
    assert json.loads((Athletes().secrets("second") / "garmin_personal_api.json").read_text())["key"] == "k"


def test_the_settings_page_has_the_backup_section():
    js = (Path(__file__).parents[1] / "src/goodpush/app/static/js/pages/settings.js").read_text(encoding="utf-8")
    assert 'LOCAL ? this.section("backup"' in js                            # on the computer running the app only
    for act in ('action: "athlete_backup"', 'action: "athlete_restore"', '$("#bkgo")?.addEventListener',
                '$("#rsgo")?.addEventListener'):
        assert act in js, act
    assert re.search(r'if \(d\.id === "set-backup"( \|\| [^)]*)?\) return;', js)   # nothing to save: no "unsaved" mark
    assert "offerRestore(file) {" in js and 'value="${esc(this.restoreFile)}"' in js
    drop = (Path(__file__).parents[1] / "src/goodpush/app/static/js/export_drop.js").read_text(encoding="utf-8")
    assert 'j.kind === "backup"' in drop and "settingsPage.offerRestore(j.file)" in drop
