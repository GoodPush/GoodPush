"""The phone's link and QR code (app/phone.py) and who may see them (GET /api/phone)."""
import io
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from goodpush.app.phone import PhoneAccess, PhoneLink
from goodpush.app.server import make_handler
from goodpush.config import init_project, load_project

KEY = "k" * 24


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture
def serve(tmp_path):
    init_project(tmp_path)
    running = []

    def start(lan: bool, client: str | None = None) -> str:  # hygiene: ok (a pytest factory fixture)
        handler = make_handler(load_project(tmp_path), KEY, lan=lan)
        if client:                                  # requests look as if they came from this address
            authed = handler._authed
            handler._authed = lambda self, q: setattr(self, "client_address", (client, 1)) or authed(self, q)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        handler.phone.host = "127.0.0.1"                # its own server, once allowed: never on the network here
        handler.phone.port = srv.server_address[1] if lan else 0
        running.append(srv)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{srv.server_address[1]}"

    yield start
    for srv in running:
        srv.shutdown()
        srv.server_close()


def test_the_computer_gets_the_link_and_code(serve):
    base = serve(lan=True)
    with urllib.request.urlopen(f"{base}/api/phone") as r:
        got = json.loads(r.read())
    assert got["on"] and got["url"].endswith(f":{base.rsplit(':', 1)[1]}/?key={KEY}")
    assert got["svg"].startswith("<svg") and "viewBox" in got["svg"]


def test_without_lan_there_is_no_link(serve):
    with urllib.request.urlopen(f"{serve(lan=False)}/api/phone") as r:
        assert json.loads(r.read()) == {"on": False, "allowed": False, "fixed": False, "error": ""}


def switch(base: str, on: bool) -> dict:
    req = urllib.request.Request(f"{base}/api/action", method="POST", headers={"X-GoodPush": "1"},
                                 data=json.dumps({"action": "phone_access", "on": on}).encode())
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def test_the_switch_opens_and_closes_the_phones_port(serve, monkeypatch):
    base = serve(lan=False)
    got = switch(base, True)
    assert got["on"] and got["allowed"] and got["url"].endswith(f"/?key={KEY}") and PhoneAccess.file().exists()
    port = int(got["url"].split(":")[2].split("/")[0])
    phone = f"http://127.0.0.1:{port}/api/job"
    with pytest.raises(OSError):                           # this computer isn't let in there without the key
        urllib.request.urlopen(phone, timeout=5)
    monkeypatch.setattr(PhoneAccess, "HERE", ())
    with urllib.request.urlopen(phone, timeout=5) as r:
        assert r.status == 200
    got = switch(base, False)
    assert not got["on"] and not got["allowed"] and "url" not in got and not PhoneAccess.file().exists()
    with pytest.raises(OSError):
        urllib.request.urlopen(phone, timeout=5)


def test_a_phone_cannot_switch_it(serve):
    base = serve(lan=True, client="192.0.2.7")
    req = urllib.request.Request(f"{base}/api/action", method="POST", data=b'{"action": "phone_access", "on": true}',
                                 headers={"X-GoodPush": "1", "Cookie": f"goodpush_key={KEY}"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 400 and not PhoneAccess.file().exists()


def test_off_no_key_gets_a_phone_in(serve):
    base = serve(lan=False, client="192.0.2.7")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(f"{base}/api/state?key={KEY}")
    assert e.value.code == 403


def test_the_switch_is_kept_for_the_next_start():
    first = PhoneAccess(0, KEY, host="127.0.0.1")
    first.start()
    assert not first.on and first.summary() == "off"
    first.port = 0
    first.allow(True)
    again = PhoneAccess(0, KEY, host="127.0.0.1")
    again.port = 0
    again.start()
    assert again.on and again.accepts(KEY) and not again.accepts("x") and not again.accepts(None)
    again.stop()
    first.allow(False)
    assert not again.accepts(KEY) and not PhoneAccess(0, KEY).allowed()


def test_a_port_that_cannot_be_opened_is_said(monkeypatch):
    phone = PhoneAccess(0, KEY, host="192.0.2.1")          # not this computer's address
    phone.allow(True)
    assert not phone.on and "can't connect" in phone.status()["error"] == phone.summary()
    phone.allow(False)
    assert phone.summary() == "off"


def test_a_phone_is_never_shown_the_key(serve):
    base = serve(lan=True, client="192.0.2.7")
    for cookie, says in ((None, "scan the QR code"), (f"goodpush_key={KEY}", "only on the computer")):
        req = urllib.request.Request(f"{base}/api/phone", headers={"Cookie": cookie} if cookie else {})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        body = e.value.read().decode()
        assert e.value.code == 403 and says in body and KEY not in body


def test_the_terminal_shows_the_code_only_on_a_terminal(monkeypatch):
    link = PhoneLink("192.0.2.1", 8765, KEY)
    assert KEY not in repr(link)
    for out, shown in ((Terminal(), True), (io.StringIO(), False)):
        monkeypatch.setattr(sys, "__stdout__", out)
        link.show()
        assert bool(out.getvalue()) is shown
    monkeypatch.setattr(sys, "__stdout__", None)           # the installed app has no terminal
    link.show()
