# GoodPush Desktop (Tauri)

GoodPush in a window of its own instead of a browser tab, for Macs, Windows and Linux. This folder is all the desktop app
adds: the app itself (pages, server, analysis, Ride now) is the same code as the browser app, so every change to
it reaches the desktop app too, with nothing to port.

## How it works

| Part | What it is |
|---|---|
| `src-tauri/` | the Tauri shell (Rust): the window, the tray icon, starting and stopping goodpush's server |
| `sidecar.py` | the server's entry point: `goodpush --tauri-serve PORT` (the installed app's server, no browser or tray); any other arguments are the command line |
| `spec_rewrite.py` | writes the server's PyInstaller spec from `packaging/goodpush.spec` with a few edits, so there is one spec to keep up |
| `ui/index.html` | what the window shows while the server starts |
| `build_mac.sh` | builds, signs, notarizes and staples the macOS disk image, on your Mac |
| `build_windows.ps1` | builds the Windows .zip (not code-signed), on a Windows computer or GitHub Actions |
| `build_linux.sh` | builds the Linux .tar.gz, on a Linux computer or GitHub Actions |

When it starts, the shell first looks for a goodpush already running on ports 8765-8774 (the installed app, or
`goodpush app`) and shows that one: two servers on one athlete folder would both sync and write the plan. Quitting
the desktop app then leaves that goodpush running. Otherwise it runs its own server on the first free port from
8765 and shows its page once it listens. The window keeps its own page settings (the choices the pages remember),
apart from your browser's. Closing the window leaves goodpush running,
as closing the browser tab did: the Dock icon or the tray icon opens it again. Quit (the menu, the tray, or the
page's Quit) stops the server; if the shell goes another way, the server notices and stops too.

What a browser did for the page, the shell does: links to other sites and links that open a new tab go to your
browser, downloads (workout files, plan.ics) go into Downloads, and a dropped account export reaches the page's own
drop zone.

**Ride now** works as in the installed app: the server starts the ride window (the PySide6 overlay) as its own
process from the same bundle, here `GoodPush Desktop.app/Contents/Helpers/goodpush-server.app`. That bundle is
started by the desktop app, so macOS asks the desktop app for Bluetooth; `src-tauri/Info.plist` says why.

## Develop

Rust and Node, then once:

```bash
(cd packaging && uv run python make_icon.py)        # the icon, drawn (not committed)
cd tauri && npm ci && npx tauri icon ../packaging/icon.png -o src-tauri/icons
```

Run the shell on the checkout's goodpush (`uv run`, so a front-end change shows on a reload, Cmd+R):

```bash
cd tauri && npx tauri dev
```

It uses your real athlete folder, like `goodpush app` does: try changes on a copy (AGENTS.md).

## Build for macOS

```bash
tauri/build_mac.sh "Developer ID Application: NAME (TEAMID)" NOTARY_PROFILE
```

It writes `build/tauri/goodpush-desktop-VERSION-mac-arm64.dmg`. Without arguments it builds an ad-hoc signed app
(`build/tauri/GoodPush Desktop.app`) and `...-mac-arm64-unsigned.dmg`: macOS blocks that once downloaded, until
you allow it (System Settings > Privacy & Security > Open Anyway). The server is built with Python 3.12 in
`.venv-build`, as the installed app is (`GOODPUSH_BUILD_PYTHON` changes it).

On an Intel Mac, `uv.lock`'s jax and numba have no wheels: name the last ones that do, as the Intel installer does,
and it installs those instead of `uv.lock`'s (the disk image is then `...-mac-x86_64...`):

```bash
GOODPUSH_BUILD_PINS="jax==0.4.38 jaxlib==0.4.38 numba==0.62.1 numpy<2.4" tauri/build_mac.sh
```

## Build for Windows

On Windows, with uv, Node and Rust (PowerShell 7):

```powershell
pwsh tauri/build_windows.ps1
```

It writes `build/tauri/goodpush-desktop-VERSION-windows-x64-unsigned.zip`: a `GoodPush Desktop` folder with
`GoodPush Desktop.exe` and the server next to it (`goodpush-server\goodpush.exe`). Unpack it anywhere and run the
.exe; it isn't code-signed, so SmartScreen asks the first time (More info > Run anyway). The window is Microsoft
Edge WebView2, which Windows 10 and 11 have. Windows has no SIGTERM: Quit sends the server the page's Quit instead,
and the server stops by itself when the desktop app ends (`sidecar.py`, `ShellServer.wait_windows`). Its log is in
`%LOCALAPPDATA%\io.github.goodpush.desktop\logs\server.log`.

## Build for Linux

With uv, Node, Rust and Tauri's system libraries (Debian, Ubuntu 22.04 or later):

```bash
sudo apt install libwebkit2gtk-4.1-dev libayatana-appindicator3-dev librsvg2-dev libxdo-dev libssl-dev
tauri/build_linux.sh
```

It writes `build/tauri/goodpush-desktop-VERSION-linux-x86_64.tar.gz`: a `goodpush-desktop` folder with the
`goodpush-desktop` program and the server next to it (`goodpush-server/goodpush`). Unpack it anywhere and run
`goodpush-desktop/goodpush-desktop`. It needs WebKitGTK 4.1 (`libwebkit2gtk-4.1-0`) and, for the tray icon,
`libayatana-appindicator3-1`. Its log is in `~/.local/share/io.github.goodpush.desktop/logs/server.log`.

## Builds on GitHub Actions

The installers' workflow (`.github/workflows/build.yml`) builds the desktop app next to the browser app's
installers: its `desktop` job runs `build_mac.sh` on Apple Silicon and Intel (no signing identity: the
`...-unsigned.dmg`), `build_windows.ps1` and `build_linux.sh`, and puts them on the same release. A tag's release
goes public once all of them are on it.

The app is called GoodPush Desktop so that it doesn't replace the installed browser app (`goodpush.app`) in
Applications; both use the same athlete folders.

## When packaging/goodpush.spec changes

- `spec_rewrite.py --check` fails (and `tests/test_tauri_shell.py` with it): a line of `packaging/goodpush.spec`
  the desktop app edits changed. Change that `Edit` in `spec_rewrite.py` to the new text. Fixes marked
  `required=False` are skipped once the spec has them; delete them then.
- The server doesn't start: the window says so and names its log
  (`~/Library/Logs/io.github.goodpush.desktop/server.log`; on Windows and Linux, the folders above).
