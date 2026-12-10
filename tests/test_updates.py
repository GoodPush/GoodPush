"""The update check (app.updates.UpdateCheck): a newer GoodPush out, asked at most once a day, shown on Today."""
from __future__ import annotations

from pathlib import Path

from goodpush.app.updates import UpdateCheck

ON, OFF = {"updates": {"check": True}}, {"updates": {"check": False}}
DAY = UpdateCheck.EVERY_S
T0 = 100 * DAY                 # a time well after the epoch (no answer kept = asked at 0)


class FakeCheck(UpdateCheck):
    """GitHub answers `latest` (None: offline); counts the requests."""
    def __init__(self, folder: Path, current: str, latest: str | None):
        super().__init__(folder, current)
        self.answer, self.asked = latest, 0

    def fetch(self) -> dict:
        self.asked += 1
        if self.answer is None:
            raise OSError("offline")
        return {"latest": self.answer, "url": f"{self.REPO}/releases/tag/v{self.answer}"}


def test_newer_versions():
    cases = [("0.8.0", "0.8.1", True), ("0.8.0", "0.8.0", False), ("0.8.1.dev3+g12ab", "0.8.0", False),
             ("0.8.1.dev3+g12ab", "0.9.0", True), ("0.9.0", "0.10.0", True), ("1.0.0", "0.9.9", False),
             ("0.0.0", "0.8.0", False), ("0.8.0", "", False), ("0.8.0", "nightly", False)]
    for current, latest, want in cases:
        assert UpdateCheck(Path("."), current).newer(latest) is want, (current, latest)


def test_asks_once_a_day_and_keeps_the_answer(tmp_path: Path):
    c = FakeCheck(tmp_path, "0.8.0", "0.9.0")
    assert c.due(T0) and c.check(T0) and c.asked == 1
    assert not c.due(T0 + DAY - 1) and c.due(T0 + DAY)
    s = FakeCheck(tmp_path, "0.8.0", None).status(ON)         # a restart reads the kept answer, asks nothing
    assert s["newer"] and s["latest"] == "0.9.0" and s["url"].endswith("/v0.9.0") and s["checked"] == T0


def test_offline_tries_again_an_hour_later(tmp_path: Path):
    c = FakeCheck(tmp_path, "0.8.0", None)
    assert not c.check(T0) and not (tmp_path / UpdateCheck.FILE).exists()
    assert not c.due(T0 + UpdateCheck.RETRY_S - 1) and c.due(T0 + UpdateCheck.RETRY_S)
    assert c.status(ON)["latest"] == "" and not c.status(ON)["newer"]


def test_off_or_no_version_never_asks(tmp_path: Path):
    off = FakeCheck(tmp_path, "0.8.0", "0.9.0")
    off.tick(OFF)
    unversioned = FakeCheck(tmp_path, "0.0.0", "0.9.0")       # a checkout without hatch-vcs's version
    unversioned.tick(ON)
    assert off.asked == 0 and unversioned.asked == 0
    assert UpdateCheck.on({}) and not UpdateCheck.on(OFF)    # on unless turned off
    FakeCheck(tmp_path, "0.8.0", "0.9.0").check()
    assert not UpdateCheck(tmp_path, "0.8.0").status(OFF)["newer"]


def test_diagnostics_show_the_latest_version(tmp_path: Path, monkeypatch):
    from goodpush.app.diagnostics import Diagnostics
    from goodpush.folders import Folders
    monkeypatch.setattr(Folders, "machine", classmethod(lambda cls: tmp_path))
    FakeCheck(tmp_path, "0.8.0", "0.9.0").check()
    proj = type("P", (), {"cfg": ON})()
    facts = {f.label: f.value for f in Diagnostics(proj).update_facts()}
    assert facts["Latest version"].startswith("0.9.0") and facts["Update check"].startswith("on, last asked")
    proj.cfg = OFF
    assert [f.value for f in Diagnostics(proj).update_facts()] == ["off ([updates] check)"]


def test_today_shows_it_and_settings_turn_it_off():
    static = Path(__file__).parents[1] / "src" / "goodpush" / "app" / "static" / "js"
    today = (static / "pages" / "today.js").read_text(encoding="utf-8")
    assert "updateLine()" in today and "S.update" in today and "#updatelater" in today
    settings = (static / "pages" / "settings.js").read_text(encoding="utf-8")
    assert '"updates"' in settings
