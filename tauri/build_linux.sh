#!/bin/bash
# The desktop app for Linux: goodpush's server (PyInstaller, from tauri/spec_rewrite.py) next to the Tauri shell, in
# a .tar.gz to unpack anywhere and run goodpush-desktop/goodpush-desktop. Runs on a Linux computer or a GitHub
# Actions runner (.github/workflows/build.yml).
#   tauri/build_linux.sh
# Needs uv, Node, Rust and Tauri's system libraries (tauri/README.md, "Build for Linux"). Writes build/tauri/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
OUT=build/tauri
PY_VERSION="${GOODPUSH_BUILD_PYTHON:-3.12}"          # the installed app's Python
export UV_PROJECT_ENVIRONMENT="$ROOT/.venv-build"   # its own environment: .venv (development) stays as it is

echo "== 1/4 the server's environment (Python $PY_VERSION, uv.lock)"
uv sync --frozen --python "$PY_VERSION" --extra build --reinstall-package goodpush   # its version from git, now
VERSION="$(uv run --no-sync python -c 'import goodpush; print(goodpush.__version__)')"
SEMVER="$(echo "$VERSION" | grep -oE '^[0-9]+\.[0-9]+\.[0-9]+')"
echo "   goodpush $VERSION (app version $SEMVER)"

echo "== 2/4 the server (PyInstaller)"
# make_icon.py draws with Qt: no screen needed
(cd packaging && QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}" uv run --no-sync python make_icon.py &&
  uv run --no-sync python notices.py)
uv run --no-sync python tauri/spec_rewrite.py "$OUT/goodpush-server.spec"
uv run --no-sync pyinstaller "$OUT/goodpush-server.spec" --noconfirm --distpath "$OUT/dist" --workpath "$OUT/work"
SERVER="$OUT/dist/goodpush"                          # the spec's COLLECT: goodpush and its _internal folder

echo "== 3/4 the Tauri shell"
(cd tauri && npm ci --no-fund --no-audit && npx tauri icon ../packaging/icon.png -o src-tauri/icons >/dev/null &&
  npx tauri build --no-bundle --config "{\"version\": \"$SEMVER\"}")
BIN=tauri/src-tauri/target/release/goodpush-desktop

echo "== 4/4 the .tar.gz"
NAME="goodpush-desktop-$SEMVER-linux-$(uname -m)"
STAGE="$OUT/linux"
APP="$STAGE/goodpush-desktop"
rm -rf "$STAGE" "$OUT/$NAME.tar.gz" && mkdir -p "$APP"
cp "$BIN" "$APP/goodpush-desktop"
cp -R "$SERVER" "$APP/goodpush-server"               # where the shell looks for it (main.rs, Server::bundled)
cp LICENSE DISCLAIMER.md packaging/THIRD_PARTY_NOTICES.txt packaging/icon.png "$APP/"
tar -czf "$OUT/$NAME.tar.gz" -C "$STAGE" goodpush-desktop
echo "built $OUT/$NAME.tar.gz"
