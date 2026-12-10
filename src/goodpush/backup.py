"""A whole athlete in one file, to keep or to take to a new computer without the two meeting (`goodpush backup`,
`goodpush restore`): the athlete folder as it is (raw exports, processed data, plan, model fits, reports) and their
sign-ins, sealed with a passphrase you choose. Restoring puts each part where it belongs on this computer.

Left out, because they are this computer's own or rebuilt on their own: the peer-sync state and the pairings (pair
the new computer again), JAX's compile cache, a running NUTS run's checkpoint, pickled caches, logs and lock files.
Without a passphrase the sign-ins stay out too (sign in again on the new computer).
"""
from __future__ import annotations

import base64
import fnmatch
import hashlib
import json
import os
import shutil
import socket
import time
import zipfile
from pathlib import Path, PurePosixPath

from .athletes import NAME, Athletes
from .folders import Folders
from .importer import BACKUP_MANIFEST
from .progress import Progress


class BackupRules:
    """What of an athlete folder and their credentials folder goes in, and how (paths relative, with /)."""
    LEFT_OUT = (".goodpush-sync", "data/processed/jax_cache", "data/processed/physio_nuts.*", "logs",
                "data/uploads")                      # exports and backups dropped on the app (server.save_upload)
    LEFT_OUT_NAMES = ("*.pkl", "*.lock", "*.peer-tmp", "*.part", "*.log", ".DS_Store", "Thumbs.db", "__pycache__",
                      "*.pyc")
    SECRET_NAMES = ("key.txt", "app_key", "*token*", "*secret*", "*credential*")   # sealed (as PeerRules skips them)
    MACHINE_DIRS = ("webview",)              # the app window's browser profile (launcher), in the machine folder
    STORED = (".h5", ".gz", ".zip", ".parquet", ".png", ".jpg")                     # compressed already

    @classmethod
    def kind(cls, rel: str) -> str:
        """out | secret | file"""
        name = PurePosixPath(rel).name
        if any(fnmatch.fnmatch(rel, p) for p in cls.LEFT_OUT) or \
                any(fnmatch.fnmatch(name, p) for p in cls.LEFT_OUT_NAMES):
            return "out"
        return "secret" if any(fnmatch.fnmatch(name.lower(), p) for p in cls.SECRET_NAMES) else "file"

    @staticmethod
    def pairing() -> tuple[str, ...]:
        """the credentials folder's files that make this computer itself to its paired ones"""
        from .sync.peer import Devices, PeerCert, Peers
        return Peers.FILE, Devices.FILE, PeerCert.CERT, PeerCert.KEY

    @staticmethod
    def safe(rel: str) -> bool:
        """a path in the archive that stays inside the folder it is unpacked into"""
        p = PurePosixPath(rel)
        return bool(rel) and not p.is_absolute() and ".." not in p.parts and ":" not in rel and "\\" not in rel


class Sealed:
    """Small files sealed with a passphrase: scrypt (stdlib) -> AES-GCM (cryptography). {path: bytes} <-> a dict."""
    N, R, P = 1 << 15, 8, 1
    AAD = b"goodpush-backup|v1"

    @classmethod
    def key(cls, passphrase: str, salt: bytes) -> bytes:
        return hashlib.scrypt(passphrase.encode(), salt=salt, n=cls.N, r=cls.R, p=cls.P, maxmem=1 << 26, dklen=32)

    @classmethod
    def seal(cls, files: dict[str, bytes], passphrase: str) -> dict:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        salt, nonce = os.urandom(16), os.urandom(12)
        body = json.dumps({k: base64.b64encode(v).decode() for k, v in files.items()}).encode()
        data = AESGCM(cls.key(passphrase, salt)).encrypt(nonce, body, cls.AAD)
        return {"kdf": "scrypt", "n": cls.N, "r": cls.R, "p": cls.P, "salt": salt.hex(), "nonce": nonce.hex(),
                "data": data.hex()}

    @classmethod
    def open(cls, box: dict, passphrase: str) -> dict[str, bytes]:
        """ValueError: the wrong passphrase (or a changed file)"""
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        key = hashlib.scrypt(passphrase.encode(), salt=bytes.fromhex(box["salt"]), n=box["n"], r=box["r"],
                             p=box["p"], maxmem=1 << 26, dklen=32)
        try:
            body = AESGCM(key).decrypt(bytes.fromhex(box["nonce"]), bytes.fromhex(box["data"]), cls.AAD)
        except InvalidTag:
            raise ValueError("That passphrase doesn't open the sign-ins.") from None
        return {k: base64.b64decode(v) for k, v in json.loads(body).items()}


class Backup:
    """Athlete `name`'s folder and credentials folder in one .zip: `write(out, passphrase)` -> the manifest.
    In the zip: backup.json (what, from where, every file's size and time), athlete/... and sign-ins.sealed.
    The athlete folder's logs/backups.json keeps this computer's last backup and restore of them (Diagnostics);
    logs/ stays on this computer (neither backups nor peer sync take it)."""
    FORMAT = 1
    MANIFEST, FOLDER, SEALED = BACKUP_MANIFEST, "athlete/", "sign-ins.sealed"
    ATHLETE, CREDENTIALS = "athlete", "credentials"          # the sealed files' two places
    RECORD = "logs/backups.json"                             # {"backup": {...}, "restored": {...}}
    MB = 1 << 20

    def __init__(self, root: Path, name: str, secrets: Path | None, progress=print):
        self.root, self.name, self.progress = Path(root), name, progress
        self.secrets = Path(secrets) if secrets else None
        self.done = self.total = 0

    @classmethod
    def of(cls, root: Path, progress=print) -> Backup:
        """the backup of the athlete whose folder `root` is: their credentials (a folder not registered: this
        computer's own sign-ins, named after the folder)"""
        from .sync import secrets_dir
        reg = Athletes()
        name = reg.name_of(root) or Path(root).name.lower()
        return cls(root, name, reg.secrets(name) if name in reg.folders else secrets_dir(), progress)

    def file_name(self) -> str:
        return f"goodpush_backup_{self.name}_{time.strftime('%Y-%m-%d')}.zip"

    def athlete_files(self) -> tuple[list[str], list[str]]:
        """(files, secret files) of the athlete folder, relative"""
        files, secret = [], []
        for d, dirs, names in os.walk(self.root):
            pre = Path(d).relative_to(self.root).as_posix()
            pre = "" if pre == "." else pre + "/"
            dirs[:] = sorted(x for x in dirs if BackupRules.kind(pre + x) != "out")
            for n in sorted(names):
                k = BackupRules.kind(pre + n)
                if k != "out":
                    (secret if k == "secret" else files).append(pre + n)
        return files, secret

    def credential_files(self) -> list[str]:
        if not self.secrets or not self.secrets.is_dir():
            return []
        skip = set(BackupRules.pairing()) | set(Athletes.MACHINE_FILES) | set(BackupRules.MACHINE_DIRS)
        return sorted(p.relative_to(self.secrets).as_posix() for p in self.secrets.rglob("*")
                      if p.is_file() and p.relative_to(self.secrets).parts[0] not in skip
                      and BackupRules.kind(p.name) != "out")

    def write(self, out: Path, passphrase: str = "") -> dict:
        """the .zip at `out` (written whole: a .part file swapped in); no passphrase: the sign-ins left out"""
        from . import __version__
        from .sync.peer import SYNC_FORMAT
        out = Path(out)
        files, secret = self.athlete_files()
        creds = self.credential_files()
        self.total = sum((self.root / f).stat().st_size for f in files)
        self.progress(f"{len(files)} files, {self.total // self.MB} MB -> {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_name(out.name + ".part")
        listed = {}
        try:
            with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
                for rel in files:
                    listed[rel] = self.add(z, rel)
                sealed = []
                if passphrase and (secret or creds):
                    box = {f"{self.ATHLETE}/{r}": (self.root / r).read_bytes() for r in secret}
                    box |= {f"{self.CREDENTIALS}/{r}": (self.secrets / r).read_bytes() for r in creds}
                    z.writestr(self.SEALED, json.dumps(Sealed.seal(box, passphrase)))
                    sealed = sorted(box)
                manifest = {"format": self.FORMAT, "goodpush": __version__, "sync_format": SYNC_FORMAT,
                            "made": time.strftime("%Y-%m-%d %H:%M"), "athlete": self.name,
                            "machine": socket.gethostname(), "files": listed,
                            "sealed": sealed, "sign_ins_left_out": not sealed and bool(secret or creds)}
                z.writestr(self.MANIFEST, json.dumps(manifest, indent=1))
            os.replace(part, out)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        self.note(self.root, "backup", {"at": manifest["made"], "file": str(out), "files": len(listed),
                                        "mb": round(out.stat().st_size / self.MB), "sign_ins": bool(sealed)})
        return manifest

    @classmethod
    def notes(cls, root: Path) -> dict:
        """this computer's last backup and restore of the athlete in `root` ({} when none)"""
        try:
            return json.loads((Path(root) / cls.RECORD).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    @classmethod
    def note(cls, root: Path, what: str, entry: dict) -> None:
        """keep `entry` as the last `what` ("backup" / "restored") in RECORD, written whole"""
        rec = cls.notes(root) | {what: entry}
        p = Path(root) / cls.RECORD
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        os.replace(tmp, p)

    def add(self, z: zipfile.ZipFile, rel: str) -> list[int]:
        """one file in; [size, mtime_ns] as it went in"""
        p = self.root / rel
        mtime = p.stat().st_mtime_ns
        how = zipfile.ZIP_STORED if p.suffix.lower() in BackupRules.STORED else zipfile.ZIP_DEFLATED
        z.write(p, self.FOLDER + rel, compress_type=how)
        size = z.getinfo(self.FOLDER + rel).file_size
        self.done += size
        Progress.step(self.progress, "Backing up (MB)", self.done // self.MB, max(self.total // self.MB, 1))
        return [size, mtime]


class Restore:
    """A backup unpacked onto this computer: the athlete folder into `folder` (new or empty), the sign-ins into the
    athlete's credentials folder here (ones there already only replaced when you say so: clashes), the athlete
    registered, and goodpush.toml's settings of the old computer taken out (as peer sync keeps them per computer);
    [sync] home follows to this computer when the old one was home. ValueError before anything is written: why not."""

    def __init__(self, path: Path, name: str = "", folder: Path | str = "", reg: Athletes | None = None,
                 progress=print):
        self.path, self.progress = Path(path), progress
        self.reg = reg or Athletes()
        with zipfile.ZipFile(self.path) as z:
            try:
                self.manifest = json.loads(z.read(Backup.MANIFEST))
            except KeyError:
                raise ValueError(f"{self.path.name} isn't a goodpush backup (no {Backup.MANIFEST}).") from None
            self.box = json.loads(z.read(Backup.SEALED)) if Backup.SEALED in z.namelist() else None
        if self.manifest.get("format") != Backup.FORMAT:
            raise ValueError(f"This backup's format ({self.manifest.get('format')}) is not this goodpush's "
                             f"({Backup.FORMAT}): update goodpush.")
        from .sync.peer import SYNC_FORMAT
        if int(self.manifest.get("sync_format") or 0) > SYNC_FORMAT:     # its plan and settings files are newer
            raise ValueError(f"This backup is from a newer GoodPush ({self.manifest.get('goodpush')}): update "
                             "GoodPush here first.")
        self.name = (name or self.manifest["athlete"]).strip().lower()
        if not NAME.match(self.name):
            raise ValueError("An athlete name is lower-case letters, digits, - or _ (give one with --name).")
        if self.name in self.reg.folders:
            raise ValueError(f"There is an athlete '{self.name}' on this computer already: give another --name.")
        self.folder = Path(folder or self.default_folder()).expanduser().resolve()
        if self.folder.exists() and (not self.folder.is_dir() or any(self.folder.iterdir())):
            raise ValueError(f"{self.folder} isn't empty: pick a new or an empty folder.")
        bad = [r for r in self.manifest["files"] if not BackupRules.safe(r)]
        if bad:
            raise ValueError(f"This backup has a path outside its folder ({bad[0]}): not restored.")
        need = sum(s for s, _ in self.manifest["files"].values())
        free = shutil.disk_usage(self.existing(self.folder)).free
        if free < need * 1.05:
            raise ValueError(f"Not enough space there: {need // Backup.MB} MB needed, {free // Backup.MB} MB free.")

    def default_folder(self) -> Path:
        """next to this computer's default athlete's folder, else in the app's data folder"""
        reg = self.reg
        parent = reg.folders[reg.default].parent if reg.default in reg.folders else Folders.data_dir()
        return parent / self.name

    @staticmethod
    def existing(p: Path) -> Path:
        while not p.exists():
            p = p.parent
        return p

    def sign_ins(self, passphrase: str) -> dict[str, bytes]:
        """the sealed files (none without a passphrase); ValueError: the wrong one"""
        if not self.box or not passphrase:
            return {}
        out = Sealed.open(self.box, passphrase)
        bad = [k for k in out if not BackupRules.safe(k)]
        if bad:
            raise ValueError(f"A sealed path outside its folder ({bad[0]}): not restored.")
        return out

    def run(self, passphrase: str = "", default: bool = False, replace: bool = False) -> dict:
        """unpack, place, register: what was done ({"folder", "files", "sign_ins", "kept", "home"}). `replace`:
        sign-ins this computer has already for them are replaced (clashes: ask first)."""
        sealed = self.sign_ins(passphrase)            # a wrong passphrase stops it before anything is written
        files = self.manifest["files"]
        total, done = max(sum(s for s, _ in files.values()) // Backup.MB, 1), 0
        made = not self.folder.exists()
        self.folder.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(self.path) as z:
                for rel, (size, mtime) in files.items():
                    dst = self.folder / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(Backup.FOLDER + rel) as src, open(dst, "wb") as f:   # the CRC is checked on read
                        shutil.copyfileobj(src, f, 1 << 20)
                    if dst.stat().st_size != size:
                        raise ValueError(f"{rel} came out {dst.stat().st_size} bytes, not {size}: not restored.")
                    os.utime(dst, ns=(mtime, mtime))     # peer sync and the stream store compare files' times
                    done += size
                    Progress.step(self.progress, "Restoring (MB)", done // Backup.MB, total)
            for k, v in sealed.items():
                if k.startswith(Backup.ATHLETE + "/"):
                    self.put(self.folder / k[len(Backup.ATHLETE) + 1:], v)
        except BaseException:
            if made:
                shutil.rmtree(self.folder, ignore_errors=True)
            else:
                self.empty(self.folder)
            raise
        home = self.machine_settings()
        placed, kept = self.credentials(sealed, replace)
        self.reg.add(self.name, self.folder, default=default)
        m = self.manifest
        Backup.note(self.folder, "restored", {"at": time.strftime("%Y-%m-%d %H:%M"), "made": m.get("made"),
                                              "goodpush": m.get("goodpush"), "machine": m.get("machine")})
        return {"folder": self.folder, "files": len(files), "sign_ins": placed, "kept": kept, "home": home}

    @staticmethod
    def empty(folder: Path) -> None:
        for p in folder.iterdir():
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)

    @staticmethod
    def put(p: Path, data: bytes) -> None:
        """only this user may read it"""
        p.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)

    def credential_files(self, sealed: dict[str, bytes]) -> dict[str, bytes]:
        """the sealed sign-ins of the credentials folder: path in it -> bytes"""
        pre = Backup.CREDENTIALS + "/"
        return {k[len(pre):]: v for k, v in sorted(sealed.items()) if k.startswith(pre)}

    def clashes(self, sealed: dict[str, bytes]) -> list[str]:
        """the sign-in files this computer has already for the athlete, other than the backup's (ask before
        replacing them)"""
        dest = self.reg.secrets(self.name)
        return [r for r, v in self.credential_files(sealed).items()
                if (dest / r).is_file() and (dest / r).read_bytes() != v]

    def credentials(self, sealed: dict[str, bytes], replace: bool = False) -> tuple[list[str], list[str]]:
        """the sign-ins into this athlete's credentials folder here: (placed, kept as they were here). Ones there
        already are kept unless `replace`."""
        dest, placed, kept = self.reg.secrets(self.name), [], []
        for rel, v in self.credential_files(sealed).items():
            if (dest / rel).exists() and not replace:
                kept.append(rel)
            else:
                self.put(dest / rel, v)
                placed.append(rel)
        return placed, kept

    def machine_settings(self) -> str:
        """goodpush.toml without the old computer's own settings (comments kept); the home computer: this one
        when the old one was. Returns [sync] home now."""
        from .app.tomledit import TomlEdit
        from .config import CONFIG_NAME
        from .sync.peer import PeerRules
        p = self.folder / CONFIG_NAME
        if not p.is_file():
            return ""
        t = TomlEdit(p)
        for section, keys in PeerRules.MACHINE.items():
            if section not in t.doc:
                continue
            table = t.doc[section]                   # its keys only: its comments (the next table's) stay
            for k in list(table) if keys is None else keys:
                table.pop(k, None)
        sync = t.doc.get("sync")
        home = str((sync or {}).get("home") or "")
        if home and home == self.manifest.get("machine"):
            home = sync["home"] = socket.gethostname()
        t.save()
        return home
