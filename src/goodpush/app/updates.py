"""Is a newer GoodPush out? The app asks GitHub for the project's latest release at most once a day ([updates]
check, on by default) and tells the rider on Today and in Settings > Diagnostics. The question carries nothing of
the rider's: one anonymous request for the release's version. The answer is kept in this computer's machine folder
(Folders.machine), so restarts and several athletes don't ask again.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from .. import __version__
from ..folders import Folders
from ..sync import TLS


class UpdateCheck:
    REPO = "https://github.com/GoodPush/GoodPush"          # privacy: ok (the project's public home, not a rider)
    LATEST = "https://api.github.com/repos/GoodPush/GoodPush/releases/latest"   # privacy: ok (the project's)
    FILE = "update_check.json"
    EVERY_S = 24 * 3600            # asks again once the last answer is this old
    RETRY_S = 3600                 # ... or this long after a failed try (offline)
    TIMEOUT_S = 10

    def __init__(self, folder: Path | None = None, current: str = __version__):
        self.path = (folder or Folders.machine()) / self.FILE
        self.current = current
        self.tried = float("-inf")   # this process's last failed try (time.time)

    @staticmethod
    def on(cfg: dict) -> bool:
        return bool((cfg.get("updates") or {}).get("check", True))

    @staticmethod
    def parts(version: str) -> tuple[int, ...] | None:
        """a version's numbers (0.8.1.dev3+g1234 -> (0, 8, 1)); None = not a version."""
        m = re.match(r"v?(\d+)\.(\d+)(?:\.(\d+))?", (version or "").strip())
        return tuple(int(x or 0) for x in m.groups()) if m else None

    def newer(self, latest: str) -> bool:
        """latest is a later release than this one (a development build after it isn't behind)."""
        a, b = self.parts(latest), self.parts(self.current)
        return bool(a and b and b != (0, 0, 0) and a > b)

    def last(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def due(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        if self.parts(self.current) in (None, (0, 0, 0)):      # no version to compare (not installed from a tag)
            return False
        return now - float(self.last().get("checked") or 0) >= self.EVERY_S and now - self.tried >= self.RETRY_S

    def fetch(self) -> dict:
        """GitHub's latest release: its version and page."""
        req = urllib.request.Request(self.LATEST, headers={"Accept": "application/vnd.github+json",
                                                           "User-Agent": "GoodPush"})
        with urllib.request.urlopen(req, timeout=self.TIMEOUT_S, context=TLS) as r:
            rel = json.loads(r.read())
        return {"latest": str(rel.get("tag_name") or "").lstrip("v"), "url": rel.get("html_url") or self.REPO}

    def check(self, now: float | None = None) -> bool:
        """ask GitHub and keep the answer; False = couldn't (offline: tried again after RETRY_S)."""
        now = time.time() if now is None else now
        try:
            got = self.fetch()
        except (OSError, ValueError, urllib.error.URLError):
            self.tried = now
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({**got, "checked": now}), encoding="utf-8")
        tmp.replace(self.path)
        return True

    def tick(self, cfg: dict) -> None:
        """the app's minute loop: ask when it's on and due."""
        if self.on(cfg) and self.due():
            self.check()

    def status(self, cfg: dict) -> dict:
        """for the app: this version, the latest one seen, whether it's newer and where to get it."""
        last = self.last()
        latest = last.get("latest") or ""
        return {"on": self.on(cfg), "current": self.current, "latest": latest,
                "newer": self.on(cfg) and self.newer(latest), "url": last.get("url") or f"{self.REPO}/releases/latest",
                "checked": last.get("checked")}
