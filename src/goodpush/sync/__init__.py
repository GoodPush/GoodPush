"""Pull the latest data straight from Strava and Garmin Connect.

Credentials and tokens live in this computer's machine folder (folders.Folders: outside the project folder, so
the project can be shared or put in git without leaking them); each athlete's in its credentials/<name>/
(GOODPUSH_SECRETS, set by athletes.Athletes.use).
"""
from __future__ import annotations

import json
import os
import ssl
from pathlib import Path

import truststore

from ..folders import Folders

# HTTPS to the services (urlopen(..., context=TLS)) checked against the operating system's certificates (macOS
# Keychain, Windows store, Linux's CA bundle): Python's own default finds none in the macOS app, and this also
# trusts what an antivirus or a company network adds there. Peer sync pins its own certificate instead.
TLS = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

# a first sync (nothing from that source yet) reaches this far back; older history comes from the
# services' account exports (`goodpush import`), not from their APIs
FIRST_SYNC_DAYS = 90


class DataSource:
    """Where Update now and the automatic checks bring rides and mornings in from: Garmin, intervals.icu or both
    ([garmin] pull, [intervals_icu] pull; "Bring in from" in the app sets both). A source counts only with its key,
    and Garmin's key is used whatever [garmin] pull says while intervals.icu isn't pulled: it's then the only way in."""
    CHOICES = ("garmin", "intervals_icu", "both")

    @staticmethod
    def garmin(cfg: dict) -> bool:
        """Update now pulls from Garmin"""
        from . import garmin_api
        from .intervals_icu import IcuPull
        return garmin_api.has_key() and (bool((cfg.get("garmin") or {}).get("pull", True)) or not IcuPull.on(cfg))

    @classmethod
    def choice(cls, cfg: dict) -> str:
        """"garmin", "intervals_icu", "both", or "" (no source connected)"""
        from .intervals_icu import IcuPull
        g, i = cls.garmin(cfg), IcuPull.on(cfg)
        return "both" if g and i else "garmin" if g else "intervals_icu" if i else ""

    @classmethod
    def label(cls, cfg: dict) -> str:
        """the chosen sources by name, for the update's job"""
        return {"both": "Garmin and intervals.icu", "intervals_icu": "intervals.icu"}.get(cls.choice(cfg), "Garmin")

    @classmethod
    def settings(cls, choice: str) -> dict[str, dict]:
        """the goodpush.toml values for a choice: section -> values"""
        if choice not in cls.CHOICES:
            raise ValueError(f"Bring in from: {choice!r} isn't one of {', '.join(cls.CHOICES)}")
        return {"garmin": {"pull": choice != "intervals_icu"}, "intervals_icu": {"pull": choice != "garmin"}}


def secrets_dir() -> Path:
    p = Path(os.environ.get("GOODPUSH_SECRETS") or Folders.machine())
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_secret(name: str) -> dict:
    p = secrets_dir() / name
    return json.loads(p.read_text()) if p.exists() else {}


def write_secret(name: str, data: dict) -> Path:
    p = secrets_dir() / name
    p.write_text(json.dumps(data, indent=1))
    try:
        os.chmod(p, 0o600)
    except OSError:  # pragma: no cover - Windows
        pass
    return p
