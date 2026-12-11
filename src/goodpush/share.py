"""A sanitised copy of an athlete's processed data to send to someone else (`goodpush share`): one .zip that opens as
an athlete folder (goodpush.toml, data/processed/, reports/results.json) for the physio model and the planner.

Nothing raw goes in (no ride files, exports, GPS, sleep files), nor what is only this computer's (model caches,
NUTS checkpoints and draws, logs, pickles). Taken out of what goes in:
* ride ids: every one replaced by a new id in date order (a00001, ...; Strava's id leads to the ride on the web),
  in every table, file name, JSON file and the stream store
* ride names, descriptions, private notes, gear and the athlete's name, wherever they were copied to
* the altitude stream relative to each ride's start (the climbs stay, where you live doesn't)
* settings of this computer (sign-ins, sync, paths, the trainer) and the events' notes
Dates stay. A last check reads every file written and stops the package when an old id or a ride's text is left.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
import zipfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd


class ShareLeak(ValueError):
    """The package would still hold an athlete's ride id or own words (the files named)."""


class RideText:
    """The athlete's ride ids and own words, and how to take them out of strings.

    `ids`: every ride id -> a new one in the order given ("a00001"; the garmin_ / goodpush_ prefixes stay, the code
    reads them; a Garmin id's bare number maps to the same new id). `texts`: their words; one of LONG characters or
    more is taken out wherever a string contains it, a shorter one only as a whole string. `keep`: words that are
    also goodpush's own (a ride named after the plan's session) and stay."""
    TOKEN = re.compile(r"(?<![0-9A-Za-z])(?:garmin_|goodpush_)?\d{6,}(?![0-9])")
    PREFIXES = ("garmin_", "goodpush_")
    COLUMNS = ("name", "description", "private_note", "gear")    # activities' text columns: the athlete's words
    LONG = 12

    def __init__(self, ids: Iterable[str], texts: Iterable[str] = (), keep: Iterable[str] = ()):
        self.ids: dict[str, str] = {}
        for i, a in enumerate(dict.fromkeys(str(x) for x in ids)):
            new = f"a{i + 1:05d}"
            pre = next((p for p in self.PREFIXES if a.startswith(p)), "")
            self.ids[a] = pre + new
            if pre == "garmin_" and a[len(pre):].isdigit():
                self.ids.setdefault(a[len(pre):], new)
        keep = set(keep)
        words = {t.strip() for t in texts if isinstance(t, str)} - keep - {""}
        self.long = sorted(t for t in words if len(t) >= self.LONG)
        self.short = {t for t in words if len(t) < self.LONG}

    @classmethod
    def of(cls, acts: pd.DataFrame, more_ids: Iterable[str] = (), names: Iterable[str] = (),
           keep: Iterable[str] = ()) -> RideText:
        """From the activities table (ids in date order, their text columns), ids found elsewhere (after them) and
        other words of the athlete's (their name)."""
        order = acts.sort_values("start_unix", kind="stable") if "start_unix" in acts else acts
        ids = list(order["id"].astype(str)) + sorted(set(map(str, more_ids)) - set(order["id"].astype(str)))
        texts = pd.concat([acts[c] for c in cls.COLUMNS if c in acts] or [pd.Series(dtype=str)])
        return cls(ids, list(texts.dropna().astype(str)) + list(names), keep)

    def swap(self, match: re.Match) -> str:
        return self.ids.get(match.group(0), match.group(0))

    def renamed(self, values: pd.Series) -> pd.Series:
        """the strings with every ride id replaced (whole strings and ids inside them, e.g. a file name)."""
        s = values.astype(str)
        s = s.map(self.ids).fillna(s)
        return s.str.replace(self.TOKEN, self.swap, regex=True)

    def containing(self, values: pd.Series) -> np.ndarray:
        """True where a string holds a long text of the athlete's (one search a text through all of them)."""
        s = values.astype(str)
        u = pd.unique(s[s.str.len() >= self.LONG])
        if not len(u) or not self.long:
            return np.zeros(len(s), bool)
        buf = "\x00".join(u)
        ends = np.cumsum([len(x) + 1 for x in u]) - 1
        hit = set()
        for t in self.long:
            i = buf.find(t)
            while i >= 0:
                hit.add(int(np.searchsorted(ends, i, side="right")))
                i = buf.find(t, i + 1)
        return s.isin(u[sorted(hit)]).to_numpy() if hit else np.zeros(len(s), bool)

    def cleaned(self, values: pd.Series) -> pd.Series:
        """ids replaced, and strings with the athlete's words emptied."""
        s = self.renamed(values)
        out = values.astype(str)
        blank = out.isin(self.short).to_numpy() | self.containing(out)
        return s.mask(blank, "")

    def leaks(self, values: pd.Series) -> list[str]:
        """the strings still holding an old ride id or a long text of the athlete's (the last check)."""
        s = values.dropna().astype(str).reset_index(drop=True)
        if s.empty:
            return []
        changed = {k for k, v in self.ids.items() if k != v}
        old = s.isin(changed).to_numpy().copy()
        tokens = s.str.findall(self.TOKEN).explode().dropna()
        old[np.unique(tokens.index[tokens.isin(changed).to_numpy()]).astype(int)] = True
        return list(s[old | self.containing(s)].unique())


class SharePackage:
    """An athlete folder's shareable part, sanitised (RideText), checked and zipped. `write(out)` -> what went in."""
    PROCESSED = "data/processed"
    RESULTS = "reports/results.json"
    LEFT_OUT = ("physio_draws.npz",             # posterior draws: hundreds of MB, a NUTS run makes them again
                "garmin_zip_hrv.json", "hrv_sources.json")   # what was read from the raw files (their names)
    CONFIG_KEEP = ("athlete", "ftp", "load", "ingest", "analysis", "plan", "physio", "events")
    EVENT_KEEP = ("date", "end", "type")
    RIDE_TEXT_KEYS = ("ride_name", "episode_notes")   # rides' words copied into the plan / the illness notes
    MANIFEST = "shared.json"

    def __init__(self, proj):
        self.proj = proj
        self.root = Path(proj.root)
        self.processed = Path(proj.processed)
        self.text: RideText | None = None
        self.files: list[str] = []
        self.left: list[str] = []

    @staticmethod
    def file_name() -> str:
        """the .zip's name: today's date in it"""
        return f"goodpush_share_{time.strftime('%Y-%m-%d')}.zip"

    # --- choosing ---------------------------------------------------------------------------------------------
    def kind(self, path: Path) -> str | None:
        """how a file of processed/ is written: table / csv / json / npz / plain, or None (left out)."""
        n = path.name
        if path.is_dir() or n in self.LEFT_OUT:
            return None
        if n.endswith(".parquet"):
            return "table"
        if n.endswith(".csv") or n.endswith(".csv.gz"):
            twin = path.with_name(n.removesuffix(".gz").removesuffix(".csv") + ".parquet")
            return None if twin.exists() else "csv"          # the parquet one is what goodpush reads
        return {".json": "json", ".npz": "npz", ".txt": "plain"}.get(path.suffix)

    def ride_ids(self, stores: Iterable[Path]) -> set[str]:
        """ride ids beyond the activities table's: the stream stores' and the tables' id columns."""
        from .io import streamstore
        out: set[str] = set()
        for p in stores:
            for g in ("ride", "alpha"):
                out |= streamstore.ids(p, g)
        for f in self.processed.glob("*.parquet"):
            cols = pd.read_parquet(f).columns
            if "id" in cols:
                out |= set(pd.read_parquet(f, columns=["id"])["id"].dropna().astype(str))
        return out

    def plan_titles(self) -> set[str]:
        """the plan's session titles: goodpush's own words even where a ride is named after one."""
        try:
            state = json.loads((self.processed / "plan_state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return set()
        found: list[str] = []
        self.titles(state, found)
        return set(found)

    def titles(self, x, found: list[str]) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "title" and isinstance(v, str):
                    found.append(v)
                else:
                    self.titles(v, found)
        elif isinstance(x, list):
            for v in x:
                self.titles(v, found)

    # --- writing ----------------------------------------------------------------------------------------------
    def write(self, out: str | Path, progress=print) -> dict:
        """The .zip at `out` (written whole: a .part file swapped in); returns the manifest."""
        out = Path(out)
        acts = pd.read_parquet(self.processed / "activities.parquet")
        with tempfile.TemporaryDirectory(prefix="goodpush_share_") as tmp:
            tmp = Path(tmp)
            progress("streams: packing a copy ...")
            streams = self.packed_streams(tmp / "streams_in")
            name = str((self.proj.cfg.get("athlete") or {}).get("name") or "")
            self.text = RideText.of(acts, self.ride_ids([streams] if streams else []), [name] if name else (),
                                    self.plan_titles())
            folder = tmp / "share"
            dest = folder / self.PROCESSED
            dest.mkdir(parents=True)
            progress(f"tables and files: {len(self.text.ids)} ride ids replaced ...")
            for f in sorted(self.processed.iterdir()):
                k = self.kind(f)
                if k is None:
                    if f.name != "streams.h5":
                        self.left.append(f.name + ("/" if f.is_dir() else ""))
                    continue
                getattr(self, k)(f, dest / f.name)
                self.files.append(f"{self.PROCESSED}/{f.name}")
            if streams:
                progress("streams: new ids, altitude from each ride's start ...")
                self.streams(streams / "streams.h5", dest / "streams.h5")
                self.files.append(f"{self.PROCESSED}/streams.h5")
            if (self.root / self.RESULTS).exists():
                (folder / "reports").mkdir()
                self.json(self.root / self.RESULTS, folder / self.RESULTS)
                self.files.append(self.RESULTS)
            self.config(folder / "goodpush.toml")
            self.files.append("goodpush.toml")
            progress("checking every file for ids and notes left ...")
            self.check(folder)
            manifest = self.manifest()
            (folder / self.MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            self.zip(folder, out, out.stem)
        return manifest

    def packed_streams(self, tmp: Path) -> Path | None:
        """a copy of streams.h5 with the staged .npz files packed in, compact (no replaced rides' samples)."""
        from .io import streamstore
        src = streamstore.h5_path(self.processed)
        staged = streamstore.stream_dir(self.processed)
        if not streamstore.available() or not (src.exists() or staged.exists()):
            return None
        tmp.mkdir(parents=True)
        if src.exists():
            shutil.copyfile(src, tmp / src.name)
        if staged.exists():
            shutil.copytree(staged, tmp / staged.name, copy_function=shutil.copy2)   # mtimes: packed ones stay out
        streamstore.pack(tmp, progress=lambda *a: None, compact=True)
        return tmp if (tmp / src.name).exists() else None

    def table(self, src: Path, dst: Path) -> None:
        df = pd.read_parquet(src)
        for c in df.columns:
            if c in RideText.COLUMNS or c == "filename":
                df[c] = df[c].where(df[c].isna(), "")
            elif self.texty(df[c]):
                df[c] = self.text.renamed(df[c]).where(df[c].notna(), None)
        if self.texty(df.index.to_series()):
            df.index = pd.Index(self.text.renamed(df.index.to_series()), name=df.index.name)
        df.to_parquet(dst)

    @staticmethod
    def texty(s: pd.Series) -> bool:
        return pd.api.types.infer_dtype(s, skipna=True) == "string"

    def csv(self, src: Path, dst: Path) -> None:
        df = pd.read_csv(src, dtype=str, keep_default_na=False)
        df.columns = ["" if c.startswith("Unnamed: ") else c for c in df.columns]
        for c in df.columns:
            df[c] = "" if c in RideText.COLUMNS or c == "filename" else self.text.renamed(df[c])
        df.to_csv(dst, index=False)

    def json(self, src: Path, dst: Path) -> None:
        dst.write_text(json.dumps(self.clean_json(json.loads(src.read_text(encoding="utf-8")))), encoding="utf-8")

    def clean_json(self, data):
        """ids replaced in keys and strings; strings with the athlete's words, and RIDE_TEXT_KEYS' values, emptied."""
        found: list[str] = []
        self.strings(data, found)
        u = pd.Series(list(dict.fromkeys(found)), dtype=object)
        table = dict(zip(u, self.text.cleaned(u))) if len(u) else {}
        keys = dict(zip(u, self.text.renamed(u))) if len(u) else {}
        return self.rebuilt(data, table, keys)

    def strings(self, x, found: list[str]) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                found.append(str(k))
                self.strings(v, found)
        elif isinstance(x, list):
            for v in x:
                self.strings(v, found)
        elif isinstance(x, str):
            found.append(x)

    def rebuilt(self, x, table: dict, keys: dict, blank: bool = False):
        if isinstance(x, dict):
            return {keys.get(str(k), k): self.rebuilt(v, table, keys, k in self.RIDE_TEXT_KEYS) for k, v in x.items()}
        if isinstance(x, list):
            return [self.rebuilt(v, table, keys, blank) for v in x]
        if isinstance(x, str):
            return "" if blank else table.get(x, x)
        return x

    def npz(self, src: Path, dst: Path) -> None:
        with np.load(src, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        for k, v in arrays.items():
            if v.dtype.kind in "US":
                flat = pd.Series([x.decode() if v.dtype.kind == "S" else x for x in v.ravel()], dtype=object)
                new = list(self.text.cleaned(flat)) if len(flat) else []
                arrays[k] = np.array(new, dtype=str if v.dtype.kind == "U" else bytes).reshape(v.shape)
        with open(dst, "wb") as f:
            np.savez_compressed(f, **arrays)

    def plain(self, src: Path, dst: Path) -> None:
        body = src.read_text(encoding="utf-8")
        dst.write_text(self.text.TOKEN.sub(self.text.swap, body), encoding="utf-8")

    def streams(self, src: Path, dst: Path) -> None:
        """the packed stream store with new ride ids and each ride's altitude from its first reading."""
        import h5py
        with h5py.File(src, "r") as f, h5py.File(dst, "w") as w:
            w.attrs.update(dict(f.attrs))
            for name, g in f.items():
                out = w.create_group(name)
                for c, ds in g.items():
                    if c == "ids":
                        ids = pd.Series([x.decode() for x in ds[:]], dtype=object)
                        new = self.text.renamed(ids) if len(ids) else ids
                        out.create_dataset(c, data=np.array([x.encode() for x in new], ds.dtype),
                                           maxshape=(None,), chunks=ds.chunks)
                    elif c == "altitude":
                        out.create_dataset(c, data=self.relative(ds[:], g["offset"][:], g["length"][:]),
                                           maxshape=(None,), chunks=ds.chunks, compression=ds.compression,
                                           compression_opts=ds.compression_opts, shuffle=ds.shuffle)
                    else:
                        f.copy(ds, out, c)

    @staticmethod
    def relative(alt: np.ndarray, offset: np.ndarray, length: np.ndarray) -> np.ndarray:
        """altitude minus each ride's first finite reading; samples no ride points to emptied (NaN)."""
        take = np.repeat(offset - np.cumsum(length) + length, length) + np.arange(length.sum())
        ride = np.repeat(np.arange(len(length)), length)
        live = alt[take]
        ok = np.isfinite(live)
        first, at = np.unique(ride[ok], return_index=True)
        base = np.zeros(len(length), alt.dtype)
        base[first] = live[ok][at]
        out = np.full(alt.shape, np.nan, alt.dtype)
        out[take] = live - base[ride]
        return out

    def config(self, dst: Path) -> None:
        """goodpush.toml with only what the analysis and the plan use (no sign-ins, sync, paths, trainer); no
        comments (yours could say anything), the athlete's name and the events' notes emptied, ride ids replaced."""
        import tomllib

        import tomlkit
        src = self.root / "goodpush.toml"
        cfg = tomllib.loads(src.read_text(encoding="utf-8")) if src.exists() else {}
        keep = {k: v for k, v in cfg.items() if k in self.CONFIG_KEEP}
        if "athlete" in keep:
            keep["athlete"] = {**keep["athlete"], "name": ""}
        if "events" in keep:
            keep["events"] = [{k: v for k, v in e.items() if k in self.EVENT_KEEP} for e in keep["events"]]
        body = tomlkit.dumps(keep)
        dst.write_text(self.text.TOKEN.sub(self.text.swap, body), encoding="utf-8")

    # --- checking and packing ---------------------------------------------------------------------------------
    def check(self, folder: Path) -> None:
        """every file written read back: no old ride id and none of the athlete's long texts anywhere (file names
        too). Raises ShareLeak naming the files."""
        bad = {}
        for f in sorted(p for p in folder.rglob("*") if p.is_file()):
            rel = f.relative_to(folder).as_posix()
            found = self.text.leaks(pd.Series([rel, *self.read_strings(f)], dtype=object))
            if found:
                bad[rel] = found[:3]
        if bad:
            raise ShareLeak("not sanitised: " + "; ".join(f"{k} ({len(v)}+)" for k, v in bad.items()))

    def read_strings(self, f: Path) -> list[str]:
        """the strings a written file holds (tables' text columns and index, JSON keys and values, string arrays)."""
        n = f.name
        if n.endswith(".parquet"):
            df = pd.read_parquet(f)
            cols = [df[c] for c in df.columns if self.texty(df[c])] + [df.index.to_series().astype(str)]
            return [x for c in cols for x in c.dropna().astype(str)]
        if n.endswith(".csv") or n.endswith(".csv.gz"):
            df = pd.read_csv(f, dtype=str, keep_default_na=False)
            return [x for c in df.columns for x in df[c]] + list(df.columns)
        if n.endswith(".json"):
            found: list[str] = []
            self.strings(json.loads(f.read_text(encoding="utf-8")), found)
            return found
        if n.endswith(".npz"):
            with np.load(f, allow_pickle=False) as z:
                return [x.decode() if isinstance(x, bytes) else str(x)
                        for k in z.files if z[k].dtype.kind in "US" for x in z[k].ravel()]
        if n.endswith(".h5"):
            import h5py
            with h5py.File(f, "r") as h:
                return [x.decode() for g in h.values() for ds in g.values() if ds.dtype.kind == "S" for x in ds[:]]
        return [f.read_text(encoding="utf-8")]

    def manifest(self) -> dict:
        from . import __version__
        return {"made": time.strftime("%Y-%m-%d %H:%M"), "goodpush": __version__, "files": self.files,
                "left_out": self.left, "rides": len(self.text.ids),
                "taken_out": ["ride ids (new ones in date order)", "ride names, descriptions, private notes, gear",
                              "the athlete's name, the events' notes, this computer's settings",
                              "altitude: relative to each ride's start", "raw files, caches, logs, posterior draws"]}

    @staticmethod
    def zip(folder: Path, out: Path, top: str) -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_name(out.name + ".part")
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f in sorted(p for p in folder.rglob("*") if p.is_file()):
                z.write(f, f"{top}/{f.relative_to(folder).as_posix()}")
        os.replace(part, out)
