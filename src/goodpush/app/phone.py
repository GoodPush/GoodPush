"""The app on your phone: the link that opens it with its QR code (PhoneLink), and whether phones may connect at all
(PhoneAccess: Settings > Phone's "Allow my phone", or `goodpush app --lan` for one run)."""
from __future__ import annotations

import hmac
import sys
import threading
from dataclasses import dataclass, field
from http.server import ThreadingHTTPServer
from pathlib import Path

import segno


@dataclass(frozen=True)
class PhoneLink:
    """http://<this computer>:<port>/?key=...: the key opens the rider's data, so it is only ever shown on this
    computer."""
    host: str
    port: int
    key: str = field(repr=False)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/?key={self.key}"

    def svg(self) -> str:
        """the QR code for a page: black on white in either theme (phones read inverted codes badly), sized by CSS"""
        return segno.make(self.url, micro=False).svg_inline(dark="#000", light="#fff", omitsize=True)

    def show(self) -> None:
        """the QR code on the terminal, when there is one (not in a file, nor in app.log: sys.__stdout__)"""
        out = sys.__stdout__
        if out is not None and out.isatty():
            segno.make(self.url, micro=False).terminal(out=out, compact=True)
            out.flush()


class PhoneServer(ThreadingHTTPServer):
    """the same pages for the network. Never for this computer itself: it uses the app's own port, and is trusted
    there without the key."""
    def verify_request(self, request, client_address) -> bool:
        return client_address[0] not in PhoneAccess.HERE

    def handle_error(self, request, client_address) -> None:
        """a phone dropping off mid-way isn't news"""


class PhoneAccess:
    """May phones on this network open the app? Off until you allow it. The app itself listens on 127.0.0.1 only;
    allowed, a second server (PhoneServer) answers the network on the app's port + PORT_OFFSET, so it can start and
    stop while the app runs, on any address the computer gets. The choice is this computer's own: a file in its
    machine folder, not goodpush.toml, which paired computers share. `--lan` (fixed) opens the app's own port to the
    network instead, for that run."""
    FILE = "phone_access"
    PORT_OFFSET = 200                            # the paired computers' server is at + 100 (PeerServer)
    HERE = ("127.0.0.1", "::1")

    def __init__(self, port: int, key: str | None = None, fixed: bool = False, host: str = "0.0.0.0"):
        self.port, self.host, self.fixed = port if fixed else port + self.PORT_OFFSET, host, fixed
        self._key = key
        self.handler = None                      # the app's request handler (make_handler)
        self.httpd: PhoneServer | None = None
        self.error = ""
        self.lock = threading.Lock()

    @property
    def key(self) -> str:
        if self._key is None:
            from .server import app_key
            self._key = app_key()
        return self._key

    @property
    def on(self) -> bool:
        """phones can connect now"""
        return self.fixed or self.httpd is not None

    @classmethod
    def file(cls) -> Path:
        from ..athletes import Athletes
        return Athletes().home / cls.FILE

    def allowed(self) -> bool:
        """the switch, as last set on this computer"""
        return self.file().exists()

    def accepts(self, key: str | None) -> bool:
        return self.on and bool(key) and hmac.compare_digest(key.encode(), self.key.encode())

    def start(self) -> None:
        """listen if the switch is on (as the app starts, or just switched on)"""
        with self.lock:
            if self.fixed or self.httpd or not self.allowed():
                return
            try:
                self.httpd = PhoneServer((self.host, self.port), self.handler)
            except OSError as e:
                self.error = f"Your phone can't connect: port {self.port} couldn't be opened ({e})."
                return
            self.error = ""
            self.port = self.httpd.server_address[1]
            threading.Thread(target=self.httpd.serve_forever, daemon=True, name="goodpush phone").start()

    def stop(self) -> None:
        with self.lock:
            if self.httpd:
                self.httpd.shutdown()
                self.httpd.server_close()
                self.httpd = None
            self.error = ""

    def allow(self, on: bool) -> None:
        """the switch: kept for the next start, and done now"""
        f = self.file()
        if on:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("on\n", encoding="utf-8")
            self.start()
        else:
            f.unlink(missing_ok=True)
            self.stop()

    def link(self) -> PhoneLink:
        from .server import _lan_ip
        return PhoneLink(_lan_ip(), self.port, self.key)

    def status(self) -> dict:
        """for Settings > Phone on this computer: the switch, and the link and code while phones can connect"""
        out = {"on": self.on, "allowed": self.allowed(), "fixed": self.fixed, "error": self.error}
        if self.on:
            link = self.link()
            out |= {"url": link.url, "svg": link.svg()}
        return out

    def summary(self) -> str:
        """one line for Diagnostics"""
        if self.fixed:
            return f"on for this run (--lan), port {self.port}"
        return f"on, port {self.port}" if self.on else self.error or "off"
