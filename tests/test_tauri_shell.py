"""The desktop app (tauri/): its server entry point and the PyInstaller spec it writes from packaging/goodpush.spec.

The spec test is the one a change to packaging/goodpush.spec trips first: a change where the desktop app
edits it fails here, before a build does."""
from __future__ import annotations

import importlib.util
import sys
import threading
from pathlib import Path

import pytest

TAURI = Path(__file__).resolve().parents[1] / "tauri"


class Load:
    """tauri/'s scripts as modules (tauri/ is not a package: PyInstaller and the build script run them as files)."""

    @staticmethod
    def module(name: str):
        spec = importlib.util.spec_from_file_location(f"tauri_{name}", TAURI / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod


rewrite = Load.module("spec_rewrite")
sidecar = Load.module("sidecar")


def test_spec_rewrite_applies_to_packaging_spec():
    s = rewrite.SpecRewrite()
    assert s.missing() == [], "packaging/goodpush.spec changed where tauri/spec_rewrite.py edits it"
    text = s.text()
    compile(text, "goodpush-server.spec", "exec")            # still Python
    assert "goodpush_app.py" not in text
    assert (TAURI / "sidecar.py").as_posix() in text
    assert f'name="{s.BUNDLE_NAME}"' in text and s.BUNDLE_ID in text
    assert "PySide6.QtWebEngineCore" in text.split("UNUSED = ")[1].split("]")[0]
    assert '"icon.png"' not in text and '"../LICENSE"' not in text   # every path absolute


def test_spec_rewrite_names_what_changed():
    s = rewrite.SpecRewrite(rewrite.SpecRewrite().source.replace('["goodpush_app.py"]', '["launcher.py"]'))
    with pytest.raises(ValueError, match="goodpush_app.py"):
        s.text()


def test_spec_rewrite_skips_fixes_the_spec_already_has(monkeypatch):
    s = rewrite.SpecRewrite()
    fix = rewrite.Edit("a fix the spec has by now", "no such text in the spec", "anything", required=False)
    monkeypatch.setattr(rewrite.SpecRewrite, "edits", lambda self: [fix])
    assert s.missing() == [] and s.text().endswith(s.source)


def test_the_installers_spec_has_the_desktop_apps_two_fixes():
    """found building the desktop app, fixed in packaging/goodpush.spec itself, so the installers have them too:
    goodpush's .py files in the bundle (numba's kernel cache), and pyarrow's substrait library kept (pyarrow.lib
    links it since pyarrow 26: without it no parquet file opens)."""
    src = rewrite.SpecRewrite().source
    assert 'collect_data_files("goodpush", include_py_files=True)' in src
    unused = src.split("UNUSED_FILES = ", 1)[1].split(")", 1)[0]
    assert '"substrait"' not in unused and '"flight"' in unused


def test_a_release_waits_for_the_desktop_builds_but_not_on_their_success():
    """build.yml: publish waits for the desktop job (its files go on the release first), but only the installers
    must have built: a failed desktop build doesn't hold the release back."""
    wf = (TAURI.parent / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")
    pub = wf.split("\n  publish:\n", 1)[1].split("\n    runs-on:", 1)[0]
    assert "needs: [release, build, desktop]" in pub
    assert "!cancelled()" in pub and "needs.build.result == 'success'" in pub and "needs.desktop.result" not in pub


def test_the_shell_shows_a_goodpush_already_running():
    """main.rs: before starting a server of its own, the shell looks for a goodpush on its ports (/api/job names a
    build, as launcher.App.build_at reads it) and shows that one: two servers on one athlete folder would both sync
    and write the plan."""
    rs = (TAURI / "src-tauri" / "src" / "main.rs").read_text(encoding="utf-8")
    setup = rs.split(".setup(|app| {", 1)[1].split("match Server::start(&handle)", 1)[0]
    assert "if let Some(port) = Server::running()" in setup and "return Ok(());" in setup
    assert "GET /api/job" in rs and 'answer.contains("\\"build\\"")' in rs


def test_spec_rewrite_check_and_write(tmp_path):
    with pytest.raises(SystemExit) as e:
        rewrite.SpecRewrite.main(["--check"])
    assert e.value.code == 0
    out = tmp_path / "build" / "goodpush-server.spec"
    rewrite.SpecRewrite.main([str(out)])
    assert out.read_text(encoding="utf-8").startswith("# Written by tauri/spec_rewrite.py")


class FakeApp:
    """launcher.App's part the server entry uses: stopped, quit()."""

    def __init__(self):
        self.stopped = threading.Event()
        self.quits = 0

    def quit(self):
        self.quits += 1
        self.stopped.set()


def test_server_stops_when_the_desktop_app_goes(monkeypatch):
    srv = sidecar.ShellServer(0)
    srv.app = FakeApp()
    monkeypatch.setattr(srv, "WATCH_S", 0.01)
    monkeypatch.setattr(sidecar.sys, "platform", "darwin")    # macOS, Linux: a process is re-parented
    monkeypatch.setattr(sidecar.os, "getppid", lambda: 1)     # re-parented: the desktop app is gone
    srv.watch(parent=4242)
    assert srv.app.quits == 1


class FakeKernel32:
    """the three kernel32 calls ShellServer.wait_windows makes, recorded."""

    def __init__(self, handle: int):
        self.handle = handle
        self.calls = []

    def OpenProcess(self, access, inherit, pid):
        self.calls.append(("open", access, pid))
        return self.handle

    def WaitForSingleObject(self, handle, ms):
        self.calls.append(("wait", handle, ms))

    def CloseHandle(self, handle):
        self.calls.append(("close", handle))


def test_windows_waits_for_the_desktop_app_to_end():
    k = FakeKernel32(handle=7)
    assert sidecar.ShellServer.wait_windows(4242, k)
    S = sidecar.ShellServer
    assert k.calls == [("open", S.SYNCHRONIZE, 4242), ("wait", 7, S.INFINITE), ("close", 7)]


def test_windows_without_the_desktop_app_to_watch():
    k = FakeKernel32(handle=0)                  # OpenProcess failed: no such process, or no right to wait on it
    assert not sidecar.ShellServer.wait_windows(4242, k)
    assert [c[0] for c in k.calls] == ["open"]


def test_windows_server_stops_when_the_desktop_app_ends(monkeypatch):
    srv = sidecar.ShellServer(0)
    srv.app = FakeApp()
    monkeypatch.setattr(sidecar.sys, "platform", "win32")
    monkeypatch.setattr(sidecar.ShellServer, "wait_windows", classmethod(lambda cls, parent: True))
    srv.watch(parent=4242)
    assert srv.app.quits == 1


def test_numba_cache_outside_the_windows_app(monkeypatch, tmp_path):
    monkeypatch.setattr(sidecar.sys, "platform", "win32")
    monkeypatch.setattr(sidecar.sys, "frozen", True, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    sidecar.ShellServer.caches()
    assert sidecar.os.environ["NUMBA_CACHE_DIR"] == str(tmp_path / "goodpush" / "numba")


def test_server_stops_on_sigterm():
    srv = sidecar.ShellServer(0)
    srv.app = FakeApp()
    srv.stop()
    assert srv.app.stopped.wait(2) and srv.app.quits == 1


def test_other_arguments_are_the_command_line(monkeypatch):
    seen = []
    import goodpush.launcher
    monkeypatch.setattr(goodpush.launcher, "main", lambda args: seen.append(args))
    sidecar.ShellServer.main(["--root", "x", "ride", "--save-only"])      # how the server starts Ride now
    assert seen == [["--root", "x", "ride", "--save-only"]]


def test_serve_needs_a_port():
    with pytest.raises(SystemExit):
        sidecar.ShellServer.main([sidecar.ShellServer.FLAG])
