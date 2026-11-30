"""goodpush backup / restore: a whole athlete to another computer that never meets this one (backup.py)."""
import json
import os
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
             "data/processed/_profile.pkl": "pickle", "logs/app.log": "log", ".goodpush-sync/base/a": "base"}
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
                                                   "key.txt"))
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
