# The desktop app for Windows: goodpush's server (PyInstaller, from tauri/spec_rewrite.py) next to the Tauri shell,
# in a .zip to unpack anywhere and run "GoodPush Desktop.exe". Not code-signed: Windows SmartScreen asks once
# ("More info", "Run anyway"). Runs on a Windows computer or a GitHub Actions runner (.github/workflows/desktop.yml).
#   pwsh tauri/build_windows.ps1
# Needs uv, Node and Rust. Writes build/tauri/.
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true      # a failing uv, npm or pyinstaller stops the build
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root
$Out = "build/tauri"
$PyVersion = if ($env:GOODPUSH_BUILD_PYTHON) { $env:GOODPUSH_BUILD_PYTHON } else { "3.12" }   # the installed app's
$env:UV_PROJECT_ENVIRONMENT = Join-Path $Root ".venv-build"   # its own environment: .venv (development) stays

Write-Host "== 1/4 the server's environment (Python $PyVersion, uv.lock)"
uv sync --frozen --python $PyVersion --extra build --reinstall-package goodpush
$Version = uv run --no-sync python -c "import goodpush; print(goodpush.__version__)"
$SemVer = [regex]::Match($Version, '^\d+\.\d+\.\d+').Value
Write-Host "   goodpush $Version (app version $SemVer)"

Write-Host "== 2/4 the server (PyInstaller)"
Push-Location packaging
$env:QT_QPA_PLATFORM = "offscreen"                    # make_icon.py draws with Qt, no screen needed
uv run --no-sync python make_icon.py
uv run --no-sync python notices.py
Pop-Location
uv run --no-sync python tauri/spec_rewrite.py "$Out/goodpush-server.spec"
uv run --no-sync pyinstaller "$Out/goodpush-server.spec" --noconfirm --distpath "$Out/dist" --workpath "$Out/work"
$Server = "$Out/dist/goodpush"                        # the spec's COLLECT: goodpush.exe and its _internal folder

Write-Host "== 3/4 the Tauri shell"
# the version as a config file: a JSON string on the command line loses its quotes on the way through npx.cmd
@{ version = $SemVer } | ConvertTo-Json | Set-Content "$Out/version.json" -Encoding utf8
$VersionJson = (Resolve-Path "$Out/version.json").Path
Push-Location tauri
npm ci --no-fund --no-audit
npx tauri icon ../packaging/icon.png -o src-tauri/icons | Out-Null
npx tauri build --no-bundle --config $VersionJson
Pop-Location
$Shell = "tauri/src-tauri/target/release/goodpush-desktop.exe"
if (-not (Test-Path $Shell)) { throw "the Tauri build made no $Shell" }

Write-Host "== 4/4 the .zip"
$Name = "goodpush-desktop-$SemVer-windows-x64-unsigned"
$Stage = "$Out/win"
$App = "$Stage/GoodPush Desktop"
if (Test-Path $Stage) { Remove-Item $Stage -Recurse -Force }
New-Item -ItemType Directory $App | Out-Null
Copy-Item $Shell "$App/GoodPush Desktop.exe"
Copy-Item $Server "$App/goodpush-server" -Recurse       # where the shell looks for it (main.rs, Server::bundled)
Copy-Item LICENSE, DISCLAIMER.md, packaging/THIRD_PARTY_NOTICES.txt $App
if (Test-Path "$Out/$Name.zip") { Remove-Item "$Out/$Name.zip" }
# Windows' own bsdtar (Git's GNU tar, often first on the PATH, makes no .zip): much faster than Compress-Archive
& "$env:SystemRoot\System32\tar.exe" -a -c -f "$Out/$Name.zip" -C $Stage "GoodPush Desktop"
Write-Host "built $Out/$Name.zip"
