"""intervals.icu: send the plan's sessions to your intervals.icu calendar as planned workouts (IntervalsIcu), and
bring your rides and mornings in from it instead of Garmin (IcuPull).

Uses your own free API key (intervals.icu Settings -> Developer Settings), sent as HTTP Basic auth with user
"API_KEY"; athlete id 0 is the key's own athlete. Sessions go in one bulk upsert keyed by `external_id`
(goodpush_<session key>), so sending again updates them instead of adding copies; sessions sent earlier that the
plan no longer has (from today on) are deleted. Past days are left alone, as are workouts you made yourself.
The workout is the session's intervals.icu text (report/plan_out.session_icu, the gp_*.txt next to the .fit).
"""
from __future__ import annotations

import base64
import gzip
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from ..io.strava import API_COLUMNS, ICU_TABLE, LocalStart
from ..report.plan_out import outbound_title
from . import TLS, read_secret, secrets_dir, write_secret
from .strava import TYPE_MAP


class IntervalsIcuError(RuntimeError):
    pass


class IcuRateLimited(IntervalsIcuError):
    pass


class IntervalsIcu:
    """The intervals.icu API for one athlete's key (in their credentials folder, athletes.Athletes.secrets)."""
    BASE = "https://intervals.icu/api/v1/athlete/0"
    KEY_FILE = "intervals_icu.json"            # {"key", "saved"}
    SENT_FILE = "intervals_icu_sent.json"      # {"at", "ids": {external_id: date}, "sent", "deleted"}: the last push
    PREFIX = "goodpush_"
    DAYS = 14                                  # today and the next 13 days
    UA = "goodpush (personal use)"
    TIMEOUT = 60
    RETRIES = 2                                # after a 429 (waits Retry-After) or a dropped connection

    def __init__(self, key: str | None = None):
        self.key = key if key is not None else read_secret(self.KEY_FILE).get("key", "")

    # --- the key -------------------------------------------------------------------------------
    @classmethod
    def save_key(cls, key: str) -> str:
        """Check the key with intervals.icu, then store it; returns the athlete's name there."""
        key = (key or "").strip()
        if len(key) < 10 or any(c.isspace() for c in key):
            raise ValueError("That doesn't look like an intervals.icu API key.")
        name = cls(key).athlete_name()
        write_secret(cls.KEY_FILE, {"key": key, "saved": pd.Timestamp.now().isoformat(timespec="seconds")})
        return name

    @classmethod
    def forget(cls) -> None:
        for n in (cls.KEY_FILE, cls.SENT_FILE, IcuPull.PULL_FILE):
            (secrets_dir() / n).unlink(missing_ok=True)

    @classmethod
    def info(cls) -> dict:
        k, sent = read_secret(cls.KEY_FILE), read_secret(cls.SENT_FILE)
        return {"configured": bool(k.get("key")), "saved": k.get("saved"), "days": cls.DAYS,
                "last_push": {x: sent.get(x) for x in ("at", "sent", "deleted")} if sent else None,
                "last_pull": IcuPull.last() or None}

    def athlete_name(self) -> str:
        return str((self.request("GET", "") or {}).get("name") or "")

    # --- the plan -> events ----------------------------------------------------------------------
    @classmethod
    def needs_files(cls, plan_dir: Path) -> bool:
        """The plan was written before it had intervals.icu text (an older goodpush): write it again first."""
        p = Path(plan_dir) / "plan.json"
        rows = json.loads(p.read_text(encoding="utf-8")).get("sessions") or [] if p.exists() else []
        return any(r.get("fit") and not (Path(plan_dir) / "workouts" / str(r.get("icu") or "")).is_file()
                   for r in rows)

    @classmethod
    def events(cls, plan_dir: Path, today: pd.Timestamp) -> list[dict]:
        """The plan's sessions from today on (DAYS days) that have a workout file, as intervals.icu events."""
        plan_dir = Path(plan_dir)
        rows = json.loads((plan_dir / "plan.json").read_text(encoding="utf-8")).get("sessions") or []
        first, last = str(today.date()), str((today + pd.Timedelta(days=cls.DAYS - 1)).date())
        out = []
        for r in rows:                                          # a few weeks of sessions
            f = plan_dir / "workouts" / str(r.get("icu") or "")
            if not (r.get("icu") and first <= r["date"] <= last and f.is_file()):
                continue
            out.append({"category": "WORKOUT", "type": "Ride", "start_date_local": f"{r['date']}T00:00:00",
                        "name": outbound_title(r["title"]), "description": f.read_text(encoding="utf-8"),
                        "moving_time": int(r["minutes"]) * 60, "icu_training_load": int(r["tss"]),
                        "external_id": cls.PREFIX + str(r.get("key") or r["date"])})
        return out

    def push(self, plan_dir: Path, today: pd.Timestamp, progress=print, rewrite=None) -> dict:
        """Send the next DAYS days of the plan; delete what an earlier push sent that the plan no longer has.
        `rewrite()` writes the plan again, called first when it was written without intervals.icu text."""
        if not self.key:
            raise IntervalsIcuError("No intervals.icu API key yet: add it under Settings > API keys.")
        if rewrite is not None and self.needs_files(plan_dir):
            progress("intervals.icu: writing the plan's workout text first")
            rewrite()
        evs = self.events(plan_dir, today)
        if not evs and self.needs_files(plan_dir):
            raise IntervalsIcuError("The plan has no intervals.icu workout text yet: update the plan, then send again.")
        progress(f"intervals.icu: sending {len(evs)} workout(s)")
        if evs:
            self.request("POST", "/events/bulk?upsert=true", evs)
        ids = {e["external_id"]: e["start_date_local"][:10] for e in evs}
        before = read_secret(self.SENT_FILE).get("ids") or {}
        gone = [x for x, d in before.items() if x not in ids and d >= str(today.date())]
        if gone:
            progress(f"intervals.icu: removing {len(gone)} workout(s) the plan no longer has")
            self.request("PUT", "/events/bulk-delete", [{"external_id": x} for x in gone])
        kept = {x: d for x, d in before.items() if d < str(today.date())}      # past ones: theirs to keep
        res = {"at": pd.Timestamp.now().isoformat(timespec="seconds"), "sent": len(evs), "deleted": len(gone)}
        write_secret(self.SENT_FILE, {**res, "ids": {**kept, **ids}})
        progress(f"intervals.icu: {len(evs)} workout(s) on your calendar, {len(gone)} removed")
        return res

    # --- HTTP ---------------------------------------------------------------------------------
    def request(self, method: str, path: str, body=None):
        """JSON in and out, under the athlete (BASE)."""
        txt = self.fetch(method, self.BASE + path, body).decode("utf-8", "replace")
        return json.loads(txt) if txt.strip() else None

    def fetch(self, method: str, url: str, body=None, accept: str = "application/json") -> bytes:
        """the answer's bytes; a 404 gives b"" (e.g. an activity without a file)."""
        auth = base64.b64encode(f"API_KEY:{self.key}".encode()).decode()
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Authorization": f"Basic {auth}", "User-Agent": self.UA, "Accept": accept,
                   **({"Content-Type": "application/json"} if data is not None else {})}
        for attempt in range(self.RETRIES + 1):
            req = urllib.request.Request(url, data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.TIMEOUT, context=TLS) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < self.RETRIES:
                    time.sleep(min(float(e.headers.get("Retry-After") or 5), 60))
                    continue
                if e.code == 429:
                    raise IcuRateLimited("intervals.icu asked goodpush to slow down: the rest comes with the next "
                                         "update.") from None
                if e.code in (401, 403):
                    raise IntervalsIcuError("intervals.icu didn't accept the API key (Settings > intervals.icu).")
                if e.code == 404:
                    return b""
                msg = e.read().decode("utf-8", "replace")[:300]
                raise IntervalsIcuError(f"intervals.icu answered {e.code}: {msg}") from None
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                if attempt < self.RETRIES:
                    time.sleep(2)
                    continue
                raise IntervalsIcuError(f"Couldn't reach intervals.icu: {getattr(e, 'reason', e)}") from None
        return b""


class IcuPull:
    """Your rides (their original files) and your mornings (sleep, HRV, resting HR, weight) from intervals.icu, for
    a rider whose data lives there instead of Garmin ([intervals_icu] pull = true). The first update brings the
    whole history, later ones what is new since the newest ride (OVERLAP_DAYS back). Into the athlete's
    paths.intervals_icu folder:
      activities/activities_icu.csv   one row per activity (io.strava.API_COLUMNS), ids icu_<intervals.icu id>
      activities/icu_<id>.fit         the original file (gzip opened); .gpx / .tcx as uploaded
      wellness/<year>.json            intervals.icu's wellness records, read by io.icu_wellness.IcuWellness
    Activities intervals.icu got from Strava come without data (Strava's API terms): those are counted and
    left out; a Strava export brings them in. A rate limit stops the update cleanly; the next one goes on."""
    ACTIVITIES = "activities"
    WELLNESS = "wellness"
    PREFIX = "icu_"
    FIRST_YEAR = 2000              # the history is listed year by year from here
    OVERLAP_DAYS = 3
    WELLNESS_BACK_DAYS = 7         # a morning filled in late
    SAVE_EVERY = 25                # rows written while the files come in, so a stopped update keeps them
    FILE_TYPES = {".fit", ".gpx", ".tcx"}
    PULL_FILE = "intervals_icu_pull.json"   # the last update: {"at", "activities", "files", "days", ...}

    def __init__(self, folder: Path, icu: IntervalsIcu | None = None):
        self.folder = Path(folder)
        self.icu = icu or IntervalsIcu()

    @classmethod
    def on(cls, cfg: dict) -> bool:
        """this athlete brings their data in from intervals.icu (and has the key)"""
        return bool((cfg.get("intervals_icu") or {}).get("pull")) and bool(IntervalsIcu().key)

    @classmethod
    def last(cls) -> dict:
        return read_secret(cls.PULL_FILE)

    @property
    def table(self) -> Path:
        return self.folder / self.ACTIVITIES / ICU_TABLE

    # --- activities ---------------------------------------------------------------------------
    def listing(self, oldest: pd.Timestamp, today: pd.Timestamp) -> list[dict]:
        """intervals.icu's activities from `oldest` to today, a year per request."""
        out = []
        for y in range(oldest.year, today.year + 1):
            lo = max(oldest, pd.Timestamp(f"{y}-01-01"))
            out += self.icu.request("GET", f"/activities?oldest={lo:%Y-%m-%d}&newest={y}-12-31T23:59:59") or []
        return out

    @staticmethod
    def placeholder(a: dict) -> bool:
        """an activity intervals.icu may not pass on (from Strava): no type, a note instead"""
        return bool(a.get("_note")) or not a.get("type") or not a.get("start_date")

    @classmethod
    def row(cls, a: dict, filename: str = "") -> dict:
        """intervals.icu activity -> one row in goodpush's activity columns"""
        gear = a.get("gear")
        return {"id": cls.PREFIX + str(a["id"]), "start_utc": a.get("start_date") or "", "name": a.get("name") or "",
                "type": TYPE_MAP.get(a.get("type") or "", a.get("type") or ""),
                "description": a.get("description") or "", "private_note": "",
                "elapsed_s": a.get("elapsed_time"), "moving_s_csv": a.get("moving_time"),
                "distance_m": a.get("distance"), "elev_gain": a.get("total_elevation_gain"),
                "avg_hr_csv": a.get("average_heartrate"), "max_hr_csv": a.get("max_heartrate"),
                "avg_watts_csv": a.get("icu_average_watts"), "wap_csv": a.get("icu_weighted_avg_watts"),
                "max_watts_csv": None, "relative_effort": None, "perceived_exertion": a.get("icu_rpe"),
                "athlete_weight": a.get("icu_weight"),
                "gear": (gear.get("name") or "") if isinstance(gear, dict) else "",
                "commute": bool(a.get("commute")), "filename": filename, "avg_temp": a.get("average_temp"),
                "calories": a.get("calories"),
                LocalStart.COLUMN: LocalStart.offset_min(a.get("start_date_local"), a.get("start_date"))}

    @staticmethod
    def unpack(blob: bytes) -> tuple[bytes, str]:
        """(the file, its extension): gzip opened; "" when it is no ride file goodpush reads"""
        if blob[:2] == b"\x1f\x8b":
            blob = gzip.decompress(blob)
        if len(blob) >= 12 and blob[8:12] == b".FIT":
            return blob, ".fit"
        head = blob[:1000].lstrip().lower()
        if b"<gpx" in head:
            return blob, ".gpx"
        if b"<trainingcenterdatabase" in head:
            return blob, ".tcx"
        return blob, ""

    def save_file(self, aid: str, blob: bytes) -> str:
        data, ext = self.unpack(blob)
        if ext not in self.FILE_TYPES:
            return ""
        name = f"{self.PREFIX}{aid}{ext}"
        self.write(self.folder / self.ACTIVITIES / name, data)
        return name

    @staticmethod
    def write(path: Path, data: bytes) -> None:
        """replaced whole: the app may read it while an update writes it"""
        from ..models.physio import PhysioRun
        path.parent.mkdir(parents=True, exist_ok=True)
        PhysioRun.write_whole(path, lambda f: f.write(data))

    def old_rows(self) -> pd.DataFrame:
        if self.table.exists():
            return pd.read_csv(self.table, dtype=str, keep_default_na=False)
        return pd.DataFrame(columns=API_COLUMNS)

    def write_rows(self, old: pd.DataFrame, rows: list[dict]) -> int:
        """the rows replace their ids in the table; the table's length"""
        new = pd.DataFrame(rows, columns=API_COLUMNS).astype(str).replace({"None": "", "nan": ""})
        out = pd.concat([old[~old["id"].isin(new["id"])], new], ignore_index=True).sort_values("start_utc")
        self.write(self.table, out.to_csv(index=False).encode("utf-8"))
        return len(out)

    def activities(self, today: pd.Timestamp, progress=print) -> dict:
        old = self.old_rows()
        starts = pd.to_datetime(old["start_utc"], utc=True, errors="coerce").dropna()
        redate = len(starts) > 0 and LocalStart.COLUMN not in old     # a table from before rides had their own zone
        if redate:
            oldest = pd.Timestamp(f"{self.FIRST_YEAR}-01-01")
            progress("intervals.icu: listing your whole history again for each ride's own day (once; no downloads)")
        elif len(starts):
            oldest = starts.max().tz_localize(None).normalize() - pd.Timedelta(days=self.OVERLAP_DAYS)
            progress(f"intervals.icu: rides since {oldest:%Y-%m-%d}")
        else:
            oldest = pd.Timestamp(f"{self.FIRST_YEAR}-01-01")
            progress("intervals.icu: listing your whole history (the first update)")
        listed = self.listing(oldest, today)
        stubs = {a.get("id") for a in listed if self.placeholder(a)}
        acts = sorted((a for a in listed if not self.placeholder(a)), key=lambda a: a["start_date"])
        have = dict(zip(old["id"], old["filename"]))
        todo = [a for a in acts if not have.get(self.PREFIX + str(a["id"]))]
        progress(f"intervals.icu: {len(acts)} activit(ies) listed, {len(todo)} to download"
                 + (f"; {len(stubs)} came from Strava and intervals.icu can't pass them on" if stubs else ""))
        rows, files, stopped = [], 0, None
        try:
            for i, a in enumerate(acts, 1):          # (a few per update; the whole history once)
                aid = str(a["id"])
                fname = have.get(self.PREFIX + aid, "")
                if not fname:
                    url = f"https://intervals.icu/api/v1/activity/{aid}/file"
                    fname = self.save_file(aid, self.icu.fetch("GET", url, accept="*/*"))
                    files += bool(fname)
                rows.append(self.row(a, fname))
                if fname and fname != have.get(self.PREFIX + aid):
                    progress(f"  {str(a.get('start_date_local', ''))[:10]}  {a.get('name') or ''}")
                if i % self.SAVE_EVERY == 0:
                    self.write_rows(old, rows)
        except IcuRateLimited as e:
            stopped = str(e)
        total = self.write_rows(old, rows) if rows else len(old)
        return {"activities": len(rows), "files": files, "strava_only": len(stubs), "total": total,
                "stopped": stopped, "redated": len(rows) if redate else 0}

    # --- wellness -----------------------------------------------------------------------------
    def wellness(self, today: pd.Timestamp, progress=print) -> int:
        """intervals.icu's wellness records into wellness/<year>.json; the days it sent"""
        d = self.folder / self.WELLNESS
        years = sorted(int(p.stem) for p in d.glob("????.json")) if d.exists() else []
        if years:
            oldest = today - pd.Timedelta(days=self.WELLNESS_BACK_DAYS)
        else:
            oldest = pd.Timestamp(f"{self.FIRST_YEAR}-01-01")
            progress("intervals.icu: your sleep, HRV and resting HR history")
        n = 0
        for y in range(oldest.year, today.year + 1):
            lo = max(oldest, pd.Timestamp(f"{y}-01-01"))
            recs = self.icu.request("GET", f"/wellness?oldest={lo:%Y-%m-%d}&newest={y}-12-31") or []
            if not recs:
                continue
            p = d / f"{y}.json"
            have = {r.get("id"): r for r in (json.loads(p.read_text(encoding="utf-8")) if p.exists() else [])}
            have.update({r.get("id"): r for r in recs if r.get("id")})
            self.write(p, json.dumps(sorted(have.values(), key=lambda r: str(r.get("id")))).encode("utf-8"))
            n += len(recs)
        return n

    def sync(self, progress=print, today: pd.Timestamp | None = None) -> dict:
        """rides, then mornings; {"activities", "files", "days", "strava_only", "total", "stopped", "redated"}"""
        if not self.icu.key:
            raise IntervalsIcuError("No intervals.icu API key yet: add it under Settings > API keys.")
        today = today if today is not None else pd.Timestamp.now().normalize()
        out = self.activities(today, progress)
        out["days"] = 0
        if not out["stopped"]:
            try:
                out["days"] = self.wellness(today, progress)
            except IcuRateLimited as e:
                out["stopped"] = str(e)
        if out["stopped"]:
            progress(out["stopped"])
        write_secret(self.PULL_FILE, {"at": pd.Timestamp.now().isoformat(timespec="seconds"), **out})
        progress(f"intervals.icu: {out['files']} new ride file(s), {out['total']} activities in all; "
                 f"{out['days']} day(s) of sleep / HRV")
        return out
