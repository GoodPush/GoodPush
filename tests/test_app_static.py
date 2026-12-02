"""The app's front end (app/static/js, ES modules): every import names an export of an existing module, the
page loads the entry module, and the package ships every file."""
import re
from pathlib import Path

import goodpush.app.server as server

STATIC = Path(server.__file__).with_name("static")
JS = STATIC / "js"
IMPORT = re.compile(r'^import \{([^}]*)\} from "([^"]+)";', re.M)
EXPORT = re.compile(r"^export (?:async function|function|class|const|let) ([\w$]+)", re.M)


def modules() -> list[Path]:
    return sorted(JS.rglob("*.js"))


def vendored() -> dict[Path, set[str]]:
    """static/vendor: third-party ES modules (minified); their names from the closing export{a as name, ...}."""
    out = {}
    for p in (STATIC / "vendor").glob("*.js"):
        block = p.read_text(encoding="utf-8").rsplit("export{", 1)[-1]
        out[p.resolve()] = {part.split(" as ")[-1].strip(" };\n") for part in block.split(",")}
    return out


def test_every_import_names_an_export_of_an_existing_module():
    exports = {p.resolve(): set(EXPORT.findall(p.read_text(encoding="utf-8"))) for p in modules()} | vendored()
    problems = []
    for p in modules():
        for names, target in IMPORT.findall(p.read_text(encoding="utf-8")):
            t = (p.parent / target).resolve()
            if not target.startswith(".") or t not in exports:
                problems.append(f"{p.relative_to(JS)}: no module {target}")
                continue
            for n in (x.strip() for x in names.split(",") if x.strip()):
                if n not in exports[t]:
                    problems.append(f"{p.relative_to(JS)}: {target} doesn't export {n}")
    assert not problems, problems


def test_vendored_libraries_are_the_released_files():
    """static/vendor is skipped by the pre-commit hooks: its files must stay byte for byte what was released
    (ECharts 6.1.0, dist/echarts.esm.min.js of the npm package; update the hash together with the file)."""
    import hashlib
    js = (STATIC / "vendor" / "echarts.esm.min.js").read_bytes()
    released = "28515f26aa57f87eb1e4ed4eb446927eaf329b5f5e02b4bfd4b0264fea40d1da"  # pragma: allowlist secret
    assert hashlib.sha256(js).hexdigest() == released
    assert (STATIC / "vendor" / "echarts.LICENSE").is_file() and (STATIC / "vendor" / "echarts.NOTICE").is_file()


def test_page_loads_the_entry_module_and_no_single_script_is_left():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert '<script type="module" src="js/main.js"></script>' in html
    assert not (STATIC / "app.js").exists()
    pages = [p for p in (JS / "pages").glob("*.js") if p.name != "page.js"]
    assert pages and all(re.search(r"^class \w+Page extends Page \{", p.read_text(encoding="utf-8"), re.M) for p in pages)


def test_the_wheel_ships_every_front_end_file():
    """What hatchling would put in the wheel (no build): every static file, the template and sync's .js."""
    from hatchling.builders.wheel import WheelBuilder
    project = Path(server.__file__).parents[3]
    shipped = {f.distribution_path.replace("\\", "/") for f in WheelBuilder(str(project)).recurse_included_files()}
    package = STATIC.parents[1]                                # the goodpush package
    wanted = [p for p in [*STATIC.rglob("*"), *(package / "templates").glob("*"), *(package / "sync").glob("*.js")]
              if p.is_file() and "__pycache__" not in p.parts]
    missing = [p for p in wanted if "goodpush/" + p.relative_to(package).as_posix() not in shipped]
    assert wanted and not missing, missing


def test_send_to_strava_copies_the_title_before_strava_opens():
    """The title goes on the clipboard before anything is awaited: once Strava's page opens this page loses the
    focus (and the click's activation) the browser's clipboard asks for. It says where the ride came from."""
    ride = (JS / "pages" / "ride.js").read_text(encoding="utf-8")
    send = ride.split("  async sendToStrava() {")[1].split("\n  }\n")[0]
    assert send.index("navigator.clipboard.writeText(this.stravaTitle(") < send.index("await ")
    assert "return `GoodPush - ${" in ride.split("  stravaTitle(a) {")[1].split("\n  }\n")[0]


def test_charts_smooth_with_the_recursive_exponential_filter_not_a_box():
    util = (JS / "util.js").read_text(encoding="utf-8")
    assert "export function expSmooth(arr, sigma)" in util and "export const boxSigma" in util
    for path in modules():
        text = path.read_text(encoding="utf-8")
        assert "boxSmooth" not in text and "smoothC" not in text, path.name
    for name in ("pages/ride.js", "dips.js"):
        assert "expSmooth(" in (JS / name).read_text(encoding="utf-8"), name


def test_ride_power_starts_raw_with_a_two_minute_smoothing_slider():
    ride = (JS / "pages" / "ride.js").read_text(encoding="utf-8")
    assert "  rideSmooth = 0;" in ride
    assert '<input type="range" id="smooth" min="0" max="120"' in ride


def test_session_buttons_dont_share_an_attribute_with_the_workout_profile():
    """The profile's bars carry data-m (minutes): the session window's Mark done / Skipped listener must not
    pick them up (a click on an interval sent its minutes as the status)."""
    session = (JS / "calendar" / "session.js").read_text(encoding="utf-8")
    listened = set(re.findall(r'querySelectorAll\("\[(data-[\w-]+)\]"\)', session))
    widgets = (JS / "widgets.js").read_text(encoding="utf-8")
    profile = set(re.findall(r'(data-[\w-]+)=', widgets.split("export function profileSVG")[1].split("\nexport ")[0]))
    assert listened and profile and not listened & profile


def test_header_and_favicon_use_the_logo_files():
    """The header draws logo.svg's #logo (its letters take the page's text colour), the tab icon is the bike."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert '<link rel="icon" href="mark.svg" type="image/svg+xml">' in html
    assert '<use href="logo.svg#logo"/>' in html
    logo = (STATIC / "logo.svg").read_text(encoding="utf-8")
    assert 'id="logo"' in logo and 'fill="currentColor"' in logo
    assert (STATIC / "mark.svg").is_file()


def test_the_guide_opens_in_the_browser_from_the_header_help_and_model():
    """The guide (the built docs, published online) is one click away: the header, Help and Model link to it in a
    new tab; Help and Model point at the model's own pages."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    help_js = (JS / "pages" / "help.js").read_text(encoding="utf-8")
    guide = re.search(r'export const GUIDE = "([^"]+)"', help_js).group(1)
    assert f'<a class="guidelink" href="{guide}" target="_blank" rel="noopener"' in html
    model_js = (JS / "pages" / "model.js").read_text(encoding="utf-8")
    assert 'import {GUIDE} from "./help.js";' in model_js
    for js in (help_js, model_js):
        assert '${GUIDE}model/overview.html" target="_blank" rel="noopener"' in js
    assert (Path(server.__file__).parents[3] / "docs" / "model" / "overview.html").is_file()


def test_the_stylesheet_is_built_from_the_pinned_tailwind_and_daisyui():
    """app.css is compiled from styles/app.css (python styles/build.py) and committed. daisyUI is vendored in
    styles/vendor (its 5.8.3 release files, byte for byte); Tailwind's CLI is pinned in styles/build.py. The
    committed app.css must come from those versions."""
    import hashlib
    styles = Path(server.__file__).parents[3] / "styles"
    released = {"daisyui.mjs": "b1e758e7a719ca213ec51b2ebcc58678dd5b79a845b2853cb8a7426b53680762",  # pragma: allowlist secret
                "daisyui-theme.mjs": "e3dc6a029c5e98dadb1eb108aa7559dfc6dbe35b0334677093ce044f93e3197c"}  # pragma: allowlist secret
    for name, sha in released.items():
        assert hashlib.sha256((styles / "vendor" / name).read_bytes()).hexdigest() == sha, name
    assert 'VERSION = "4.3.5"' in (styles / "build.py").read_text(encoding="utf-8")
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    assert css.startswith("/*! tailwindcss v4.3.5 ") and "daisyUI 5.8.3" in css
    assert (STATIC / "vendor" / "tailwindcss.LICENSE").is_file() and (STATIC / "vendor" / "daisyui.LICENSE").is_file()


def test_utilities_win_over_the_apps_css_which_wins_over_daisyui():
    """styles/app.css: the app's own CSS is the layer utilities.app, after daisyUI's components (utilities.daisyui)
    and before Tailwind's utility classes (unlayered in utilities), so a utility in the markup wins over the app's
    CSS and the app's CSS still restyles daisyUI's .btn. daisyUI builds only the parts include: names."""
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    assert "@layer theme, base, components, utilities;\n@layer utilities.daisyui, utilities.app;\n" in src
    app = src.split("\n@layer utilities.app {\n", 1)[1]
    assert src.count("@layer utilities.app {") == 1 and app.rstrip().endswith("}   /* @layer utilities.app */")
    assert ":root { --radius: 14px; --nav-h: 64px }" in app and ".btn { --btn-color:var(--surface)" in app
    include = re.search(r"^  include: ([\w, ]+);$", src, re.M).group(1).split(", ")
    assert {"properties", "rootcolor", "scrollbar", "svg", "radius", "button"} <= set(include)   # the themes' base
    clash = {"card", "loading", "stack", "status", "steps", "toast", "tab", "modal"}      # the app's own class names
    assert not clash & set(include) and "exclude:" not in src
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    daisy, app_layer = css.index("@layer daisyui"), css.index("@layer utilities.app{")
    assert css.index("@layer utilities{") < daisy < app_layer                      # daisyUI first, then the app
    assert ".btn{" in css and ".tile{" in css[app_layer:]
    for unused in (".menu{", ".dropdown{", ".tooltip{", ".timeline{", ".select{", ".textarea{", ".toggle{"):
        assert unused not in css, unused


def test_the_apps_css_has_no_rule_for_a_tailwind_utility_name():
    """A utility in the markup (grid, grow, hidden ...) means only what Tailwind says: the app's CSS has no rule of its
    own for those names (its .grid had a 12 px gap, which every "grid" picked up; the gap is on .g2 / .g3 now)."""
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    app = re.sub(r"/\*.*?\*/", "", src.split("\n@layer utilities.app {\n", 1)[1], flags=re.S)
    names = set(re.findall(r"\.([a-zA-Z][\w-]*)", app))
    utilities = {"grid", "flex", "hidden", "block", "inline", "table", "contents", "relative", "absolute", "fixed", "sticky",
                 "static", "grow", "shrink", "truncate", "border", "rounded", "shadow", "ring", "container", "sr-only",
                 "visible", "invisible", "collapse", "italic", "underline", "uppercase", "transform", "transition",
                 "filter", "outline", "isolate", "inline-block", "inline-flex", "inline-grid", "flow-root", "resize"}
    assert not names & utilities, names & utilities


def test_the_theme_holds_the_apps_tokens_only():
    """@theme: 3 breakpoints (md where the phone's bottom bar ends: the CSS's max-width:760px), 8 text sizes, the
    theme colours by their own names (no Tailwind palette), 2 shadows; every colour token names a theme variable."""
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    theme = src.split("@theme {", 1)[1].split("}", 1)[0]
    assert re.findall(r"--breakpoint-(\w+): (\d+)px", theme) == [("sm", "441"), ("md", "761"), ("lg", "1001")]
    assert "@media (max-width:760px)" in src and "@media (min-width:761px)" in src
    sizes = [float(v) for v in re.findall(r"--text-[\w]+: ([\d.]+)px", theme)]
    assert len(sizes) == 8 and sizes == sorted(sizes)
    assert re.findall(r"--shadow-(\w+):", theme) == ["pop", "modal"]
    for reset in ("--breakpoint-*: initial;", "--text-*: initial;", "--shadow-*: initial;"):
        assert reset in theme
    colours = src.split("@theme inline {", 1)[1].split("}", 1)[0]
    assert "--color-*: initial;" in colours
    named = re.findall(r"--color-([\w-]+): var\(--([\w-]+)\);", colours)
    defined = set(re.findall(r"^\s*--([\w-]+):", src.split('name: "light"', 1)[1].split("}", 1)[0], re.M)) | \
        set(re.findall(r"--([\w-]+): #", src.split('name: "light"', 1)[1].split("}", 1)[0]))
    assert named and all(a == b and b in defined for a, b in named), named
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    assert "--color-red-500" not in css and "--color-gray-" not in css


# spacing written as inline styles in index.html and js/ (style="margin..." / "padding..."): moved to Tailwind
# utilities one page at a time, so this number only goes down (lower it when a page moves; never raise it)
INLINE_SPACING = 143


def test_inline_spacing_styles_only_go_down():
    found = 0
    for p in [STATIC / "index.html", *modules()]:
        found += sum(1 for s in re.findall(r'style="([^"]*)"', p.read_text(encoding="utf-8")) if re.search(r"margin|padding", s))
    assert found <= INLINE_SPACING, f"{found} inline margin / padding styles (at most {INLINE_SPACING}): use utilities"


def test_questions_use_the_apps_dialog_not_the_browsers():
    """confirm() / prompt() / alert() stop the page and look like the browser, not the app: every question goes
    through Ask (controls.js), a <dialog> with a title and buttons that say what they do."""
    native = re.compile(r"(?<![\w.$])(?:window\.)?(?:confirm|prompt|alert)\(")
    method = re.compile(r"^  (?:async )?(?:confirm|prompt)\(\{.*\) \{$", re.M)        # Ask's own methods
    found = []
    for p in modules():
        code = re.sub(r"//.*$", "", method.sub("", p.read_text(encoding="utf-8")), flags=re.M)
        found += [f"{p.relative_to(JS)}: {m.group()}" for m in native.finditer(code)]
    assert not found, found
    controls = (JS / "controls.js").read_text(encoding="utf-8")
    assert "export const ask = new Ask();" in controls and "d.showModal();" in controls
    css = (STATIC / "app.css").read_text(encoding="utf-8")                       # its styles built in
    assert "dialog.ask{" in css and "dialog.ask::backdrop{" in css


def test_the_sync_icon_is_two_arrows_not_a_cloud():
    """goodpush keeps everything on your computer: nothing in the app or the guide may look like a cloud (2026-11-27,
    the Today redesign's sync icon)."""
    status = (JS / "status_bar.js").read_text(encoding="utf-8")
    assert "export const syncIcon" in status and "const ARROWS" in status
    code = "\n".join(re.sub(r"//.*$", "", p.read_text(encoding="utf-8"), flags=re.M) for p in modules())
    words = re.findall(r"\bcloud\w*", re.sub(r"console\.cloud\.google\.com", "", code), flags=re.I)
    assert not words, words
    guide = Path(__file__).parents[1] / "srcdocs"
    said = [p.name for p in guide.rglob("*.md") if re.search(r"cloud icon", p.read_text(encoding="utf-8"), re.I)]
    assert not said, said


def test_the_status_bar_sync_page_and_setup_checklist_are_wired():
    """the top bar's sync icon and Setup pill (status_bar.js), the Sync page (#sync) and the links into Settings'
    sections."""
    main = (JS / "main.js").read_text(encoding="utf-8")
    assert "sync: syncPage" in main and 'id="statusbar"' in (STATIC / "index.html").read_text(encoding="utf-8")
    status = (JS / "status_bar.js").read_text(encoding="utf-8")
    keys = re.findall(r'\{key: "(\w+)", title:', status)
    assert keys == ["garmin", "history", "model", "rideapp"]
    settings = (JS / "pages" / "settings.js").read_text(encoding="utf-8")
    from goodpush.config import SETTINGS                                       # settingsCard: one section each
    sections = set(re.findall(r'this\.section\("(\w+)"', settings)) | set(SETTINGS)
    links = set(re.findall(r"#settings/(\w+)", "".join(p.read_text(encoding="utf-8") for p in modules())))
    assert links and links <= sections, links - sections


def test_today_steps_through_days_without_module_state():
    """#today/YYYY-MM-DD shows that day; the arrow keys and a swipe step through days (DaySteps: its state on the
    class, not a module-level variable)."""
    today = (JS / "pages" / "today.js").read_text(encoding="utf-8")
    assert "router.routeArg()" in today and "ISO_DAY.test(a)" in today
    assert "class DaySteps" in today and "new DaySteps().listen();" in today
    assert not re.findall(r"^(?:let|var) ", today, re.M)


def test_today_shows_its_why_and_steps_open_and_no_next_line():
    """2026-11-27: the verdict's Why starts open, the session's steps are shown (no fold), and the links to the next
    session and the week plan at the bottom are gone."""
    today = (JS / "pages" / "today.js").read_text(encoding="utf-8")
    assert 'id="todaywhy" open>' in today
    assert 'id="todaysteps"' in today and '<details class="dayfold" id="todaysteps"' not in today
    assert "nextline" not in today and "Week plan" not in today


# colour-vision simulation (Machado, Oliveira & Fernandes 2009, full severity) and OKLab (Ottosson 2020): published
# colour-science constants (the privacy check reads pairs of decimals as coordinates)
CVD = {"protan": [[0.152286, 1.052583, -0.204868],      # privacy: ok
                  [0.114503, 0.786281, 0.099216],       # privacy: ok
                  [-0.003882, -0.048116, 1.051998]],    # privacy: ok
       "deutan": [[0.367322, 0.860646, -0.227968],      # privacy: ok
                  [0.280085, 0.672501, 0.047413],       # privacy: ok
                  [-0.011820, 0.042940, 0.968881]],     # privacy: ok
       "tritan": [[1.255528, -0.076749, -0.178779],     # privacy: ok
                  [-0.078411, 0.930809, 0.147602],      # privacy: ok
                  [0.004733, 0.691367, 0.303900]]}      # privacy: ok
OKLAB_LMS = [[0.4122214708, 0.5363325363, 0.0514459929],     # privacy: ok
             [0.2119034982, 0.6806995451, 0.1073969566],     # privacy: ok
             [0.0883024619, 0.2817188376, 0.6299787005]]     # privacy: ok
OKLAB_LAB = [[0.2104542553, 0.7936177850, -0.0040720468],    # privacy: ok
             [1.9779984951, -2.4285922050, 0.4505937099],    # privacy: ok
             [0.0259040371, 0.7827717662, -0.8086757660]]    # privacy: ok


def oklab(hex_colour: str, sim=None):
    """a colour (#rrggbb) in OKLab, as seen with the colour-vision simulation `sim` (Machado 2009, full severity)."""
    import numpy as np
    c = np.array([int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    rgb = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    rgb = np.clip(np.asarray(sim) @ rgb, 0, 1) if sim is not None else rgb
    return np.asarray(OKLAB_LAB) @ np.cbrt(np.asarray(OKLAB_LMS) @ rgb)


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two colours (#rrggbb)."""
    import numpy as np
    lum = []
    for h in (a, b):
        c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
        lum.append(float(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722]))
    return (max(lum) + 0.05) / (min(lum) + 0.05)


def test_red_amber_green_is_colour_blind_safe_everywhere():
    """every red / amber / green in the app is --good / --warn / --bad (verdicts, chips, the morning ovals, the sync
    icon and its lights; 2026-11-27). In each theme every pair stays apart for normal vision (OKLab Delta E x100 >= 15)
    and for protan, deutan and tritan vision (>= 8), and as text each keeps 4.5:1 on its own tint (--good-bg ...).
    The HTML report uses the same colours, and each morning oval carries its verdict in its label too."""
    import itertools
    import numpy as np
    css = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    inks = re.findall(r"--good: (#\w{6}); --warn: (#\w{6}); --bad: (#\w{6});", css)
    tints = re.findall(r"--good-bg: (#\w{6}); --warn-bg: (#\w{6}); --bad-bg: (#\w{6});", css)
    assert len(inks) == len(tints) == 2
    for cols, bgs in zip(inks, tints):
        for a, b in itertools.combinations(cols, 2):
            assert 100 * np.linalg.norm(oklab(a) - oklab(b)) >= 15, (a, b)
            for name, sim in CVD.items():
                assert 100 * np.linalg.norm(oklab(a, sim) - oklab(b, sim)) >= 8, (name, a, b)
        assert all(contrast(ink, bg) >= 4.5 for ink, bg in zip(cols, bgs)), (cols, bgs)
    report = (Path(__file__).parents[1] / "src" / "goodpush" / "report" / "dashboard.py").read_text(encoding="utf-8")
    assert set(re.findall(r"--good:(#\w{6}); --bad:(#\w{6});", report)) == {(c[0], c[2]) for c in inks}
    assert "--mgreen" not in css and ".mdot7.green { background:var(--good) }" in css
    widgets = (JS / "widgets.js").read_text(encoding="utf-8")
    assert 'class="mdot7 ${esc(m.status)}" role="img" title="${esc(t)}" aria-label="${esc(t)}"' in widgets


def test_the_physio_lines_take_their_zone_colours():
    """2026-11-27: the model's LT1 / CP / FTP / MAP / W′ / Pmax lines (Rider and Model pages) and their legends are
    coloured where their intensity lands on the zone colour map (util.js INTENSITY_COL), not the series colours; each
    stays visible as a line (3:1 on the chart surface) in both themes."""
    util = (JS / "util.js").read_text(encoding="utf-8")
    col = dict(re.findall(r'(\w+): "(--z\d)"', util.split("export const INTENSITY_COL = ", 1)[1].split("};", 1)[0]))
    assert col == {"lt1": "--z3", "cp": "--z4", "ftp": "--z4", "map": "--z5", "w_prime": "--z6", "pmax": "--z7"}
    model = (JS / "pages" / "model.js").read_text(encoding="utf-8")
    rider = (JS / "pages" / "rider.js").read_text(encoding="utf-8")
    for line in (model.split("const MODEL_Q", 1)[1].split("};", 1)[0], model.split("const READ_LINE", 1)[1].split("};", 1)[0],
                 rider.split("const PHYSIO_LINES", 1)[1].split("\n", 1)[0]):
        assert "INTENSITY_COL" in line and not re.search(r'"--s\d"', line), line
    assert "lines = PHYSIO_LINES" in rider.split("chartPhysio(", 1)[1].split("const series", 1)[0]   # the chart ...
    legend = next(x for x in rider.splitlines() if '<div class="legend">${PHYSIO_LINES.map(' in x)       # ... its legend
    assert "INTENSITY_COL.cp" in legend and "--s" not in legend
    assert "background:var(${qCol})" in model                                   # the readings chart's legend
    css = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    surfaces = re.findall(r"--surface: (#\w{6});", css)
    zones = [dict(re.findall(r"--(z\d): (#\w{6})", z)) for z in re.findall(r"(--z1: #\w{6};.*)", css)]
    assert len(surfaces) == len(zones) == 2
    for surface, z in zip(surfaces, zones):
        assert all(contrast(z[c[2:]], surface) >= 3 for c in col.values()), (surface, z)


def test_calendar_is_styled_with_utilities_and_keeps_css_for_its_grid_only():
    """The Calendar moved to Tailwind utilities: its markup holds the page's layout, spacing and colours (whole class
    names, so the build finds them) and its old classes (.calchart, .caltools, .clipbar, .pr-row ...) are gone from the
    stylesheet. CSS stays for what follows states set from JS: the TSS chart's scroller, the week grid, the day cells
    and the sessions and rides in them (dragging, pasting), the week's totals. No inline spacing styles."""
    cal = {p.name: p.read_text(encoding="utf-8") for p in (JS / "calendar").glob("*.js")}
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    gone = ("calchart", "tssbox", "caltools", "goto", "away-list", "edit-row", "ev", "pr-row", "pr-what", "pr-was",
            "pr-new", "pr-btns", "prop", "clipbar", "season-tools", "season-edit")
    assert not [c for c in gone if re.search(rf"\.{c}\b", src)], [c for c in gone if re.search(rf"\.{c}\b", src)]
    assert "details.edit" not in src
    classes = " ".join(" ".join(re.findall(r'class="([^"]*)', js)) for js in cal.values())
    for c in (*gone, "row", "spacer", "small", "muted", "b-fields"):                   # utilities in their place
        assert not re.search(rf"(?<![\w:-]){c}(?![\w-])", classes), c
    for kept in (".tss-scroll {", ".cal-head, .wk {", ".cd.today {", ".pl.done {", ".cal.dragging .cd.over {",
                 ".cal.pasting .cd.fut", ".awaytag.sel {", ".ws b {", ".drag-ghost {"):
        assert kept in src, kept
    for name, js in cal.items():
        assert not re.search(r'style="[^"]*(margin|padding)', js), name
    assert 'export const ROW = "flex flex-wrap items-center gap-2.5";' in cal["calendar.js"]
    assert "[&[hidden]]:hidden" in cal["calendar.js"]           # the days-away bar: a utility's flex can't show it
    assert 'querySelectorAll(".card.proposal [data-goto]")' in cal["calendar.js"]    # the proposal card's rows only
    assert "group-hover:underline" in cal["session.js"]
    card = cal["session.js"].split("  proposalCard() {", 1)[1].split("\n  }\n", 1)[0]
    assert 'cursor-pointer" data-goto' not in card            # attributes beside the class, not spliced into it
    assert 'max-md:grid-cols-1 ${day[0]}"${day[1]}>' in card
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    for built in (r".grid-cols-\[1fr_auto\]{", r".max-md\:grid-cols-1{", r".row-\[1\/span_2\]{", r".max-md\:row-auto{",
                  r".\[\&\[hidden\]\]\:hidden[hidden]{", r".max-md\:bottom-\[calc\(var\(--nav-h\)\+20px\)\]{", r".-translate-x-1\/2{", r".w-37\.5{", r".min-h-90{",
                  r".max-md\:h-\[calc\(100vh-360px-var\(--nav-h\)\)\]{", r".grid-cols-\[40px_minmax\(0\,1fr\)\]{"):
        assert built in css, built

def test_trend_reads_a_number_and_its_change_over_days():
    """trend.js (Trend): a day's number from the physio model's states and its change over n days, run in Node."""
    import json
    import shutil
    import subprocess
    import pytest
    node = shutil.which("node")
    if not node:
        pytest.skip("no Node.js")
    script = """globalThis.location = {hostname: "test"};
const {Trend} = await import("./trend.js");
const P = {date: ["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-08"], cp: [200, 202, null, 207.4]};
const t = new Trend(P);
console.log(JSON.stringify([t.value("cp", "2026-11-08"), t.value("cp", "2026-11-11"), t.value("cp", "2026-11-12"),
  t.change("cp", "2026-11-08", 7), t.change("cp", "2026-11-08", 5), t.change("cp", "2026-11-08", 30),
  t.change("cp", "2026-11-10", 7), t.change("cp", "2026-11-12", 7),
  Trend.words(5.4), Trend.words(-2.6), Trend.words(0.4), Trend.words(0.04, 1), Trend.words(null)]));"""
    # (Node detects an ES module by its syntax since 22.7; --experimental-default-type is gone in Node 26)
    out = subprocess.run([node, "--input-type=module", "-e", script], cwd=JS,
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    got = json.loads(out)
    assert got[:3] == [207.4, 207.4, None]          # a day up to 3 past the last state reads the last; later, none
    assert abs(got[3] - 7.4) < 1e-9 and got[4] is None and got[5] is None   # no number then (null, or before the first)
    assert abs(got[6] - 7.4) < 1e-9 and got[7] is None   # 2 days past the last state: 7 days back from that day
    assert got[8:] == [["+5", "up"], ["−3", "down"], ["±0", ""], ["±0", ""], ["–", ""]]


def test_today_shows_your_numbers_with_their_changes():
    """Today: LT1, CP · FTP, MAP, 20 min and W′ from the physio model (S.physio, p20 from the server), each with its
    7, 14 and 30-day change (Trend), below the morning strip; not for days ahead of the model."""
    today = (JS / "pages" / "today.js").read_text(encoding="utf-8")
    assert 'import {Trend} from "../trend.js";' in today and "const SPANS = [7, 14, 30];" in today
    for k in ('"lt1"', '"cp"', '"map"', '"p20"', '"w_prime"'):
        assert k in today.split("const NUMBERS = ", 1)[1].split(";", 1)[0]
    assert "${this.strip(d)}\n      ${this.numbers(d)}" in today and "T.index(d) < 0" in today
    numbers = today.split("  numbers(d) {", 1)[1].split("\n  }\n", 1)[0]
    assert "grid-cols-3 lg:grid-cols-5" in numbers and "grid-cols-[repeat(3,auto)]" in numbers     # 5 cells, 3 changes
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    assert r".lg\:grid-cols-5" in css and r".grid-cols-\[repeat\(3\,auto\)\]" in css             # built in


def test_today_is_styled_with_utilities_and_has_no_css_of_its_own():
    """Today moved to Tailwind utilities (the first page): its markup holds the layout, spacing and colours (whole
    class names, so the build finds them), its old classes (.daycard, .verdict, .strip ...) are gone from the
    stylesheet, and it writes no inline spacing styles."""
    today = (JS / "pages" / "today.js").read_text(encoding="utf-8")
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    gone = ("dayhead", "daytitle", "dayarrow", "backtoday", "nudge", "daycard", "verdict", "daysession", "vword",
            "vbadge", "basis", "vwhy", "feel", "dayfold", "whybody", "eyebrow", "striptitle", "planline", "strip",
            "nextline", "todaynumbers", "chg")
    assert not [c for c in gone if re.search(rf"\.{c}\b", src)], [c for c in gone if re.search(rf"\.{c}\b", src)]
    classes = " ".join(re.findall(r'class="([^"$]*)', today))
    assert not [c for c in gone if re.search(rf"(?<![\w-]){c}(?![\w-])", classes)]
    assert 'const BADGE = {green: "bg-good-bg text-good", amber: "bg-warn-bg text-warn", red: "bg-bad-bg text-bad"};' in today
    assert "lg:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]" in today and "grid-cols-3 lg:grid-cols-6" in today
    assert not re.search(r'style="[^"]*(margin|padding)', today)
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    for built in (r".bg-good-bg", r".lg\:grid-cols-6", r".size-13", r".\*\:my-0\!", r".ico svg"):
        assert built in css, built

def test_the_model_page_answers_can_i_trust_it_at_the_top():
    """2026-11-27 Model page critique (reviews/model-page/README.md): one ranges verdict opens the page (no Ranges tile
    beside it to disagree with), predicted vs observed has titled axes over one range, the readings chart can take
    each source's bias out, chart kinds have shapes as well as colours, and the charts have a text alternative."""
    model = (JS / "pages" / "model.js").read_text(encoding="utf-8")
    charts = (JS / "charts.js").read_text(encoding="utf-8")
    assert 'tile("Ranges"' not in model and "rangesVerdict()" in model
    assert all(f'["Ranges: {w}' in model for w in ("none yet", "rough", "trustworthy"))
    effort = model.split('EChart.draw("mdEffort"', 1)[1].split("series:", 1)[0]
    assert all(k in effort for k in ("xDomain: [lo, hi]", "yDomain: [lo, hi]", "xName:", "yName:", "tick", "label:"))
    assert "yDomain" in charts.split("yRange(view) {", 1)[1].split("}", 1)[0]
    assert 'id="mdReadFair"' in model and "bias[n]" in model and "READ_NAME" in model
    assert all(f'"{s}"]' in model for s in ("diamond", "triangle")) and "symbol: s.shape" in charts
    assert 'box.setAttribute("role", "img")' in charts
    assert all(f'EChart.draw("{c}"' in model for c in ("mdEffort", "mdRead", "mdFatigue"))
    assert model.count("label: `") >= 3
    assert "j.stage || j.other" in model                         # keeps polling while a run started elsewhere goes on


def test_the_model_page_shows_todays_best_fit_before_any_ranges():
    """2026-11-28 Model page review: before a sampling run the verdict says today's numbers come from the best fit,
    so the page shows them (W' in kJ, as on the Rider page); the fatigue legend names "Planned" only when the plan's
    forecast draws that dashed line; the riding table's hint sits in its heading, not alone in the card."""
    model = (JS / "pages" / "model.js").read_text(encoding="utf-8")
    assert "if (!rows) return this.bestFitSection();" in model
    best = model.split("bestFitSection() {", 1)[1].split("\n  }\n", 1)[0]
    assert "Today, from the best fit" in best and "after a sampling run" in best and "/ 1000" in best
    fatigue = model.split("fatigueSection() {", 1)[1].split("\n  }\n", 1)[0]
    assert "this.fatiguePlanned() ?" in fatigue
    riding = model.split("ridingSection() {", 1)[1].split("\n  }\n", 1)[0]
    assert '<div class="card">${hint(' not in riding


def test_the_model_page_says_where_you_are_heading_and_what_the_fit_used():
    """2026-11-28 Model page ideas: today's numbers with their 6-week change and what the latest rides moved (a big
    move flagged), what the fit was given (days, rides, best powers, readings, rides set aside), the predicted vs
    observed chart in one sentence, and how fresh the LT1 / CP readings are, with a ramp test named when they're old."""
    model = (JS / "pages" / "model.js").read_text(encoding="utf-8")
    assert model.count("this.trendCell(k)") == 2 and model.count("${this.movedLine()}") == 2
    assert "const TREND_DAYS = 42;" in model and "const MOVED_BIG = 0.03;" in model and "const FRESH_DAYS = 42;" in model
    assert "${this.inputsCard()}" in model and "I.set_aside" in model
    assert 'id="mdEffortSay"' in model and '$("#mdEffortSay").textContent = this.effortSay(pick);' in model
    assert "${this.readingsFresh()}" in model and "a ramp test would add a fresh one" in model
    server = (Path(__file__).parents[1] / "src" / "goodpush" / "app" / "server.py").read_text(encoding="utf-8")
    assert "PhysioDiagnostics.set_aside(" in server


def test_the_intensity_colours_keep_their_order_in_both_themes():
    """--z1 (easy) is the navy / blue end and --z7 (hard) the yellow end in light and dark alike: cividis' order, as
    the Rider page's power over time (the highest power yellow; 2026-11-30, the other way round was wrong in both);
    text on a zone colour (--on-z*) stays readable on it."""
    css = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    zones = [dict(re.findall(r"--(z\d): (#\w{6})", z)) for z in re.findall(r"(--z1: #\w{6};.*)", css)]
    on = [dict(re.findall(r"--on-(z\d): (#\w{6})", z)) for z in re.findall(r"(--on-z1: #\w{6};.*)", css)]
    assert len(zones) == len(on) == 2
    for z, t in zip(zones, on):
        r, g, b = (int(z["z1"][i:i + 2], 16) for i in (1, 3, 5))
        assert b > r + 40                                        # z1 blue
        r, g, b = (int(z["z7"][i:i + 2], 16) for i in (1, 3, 5))
        assert r > b + 60 and g > b + 60                         # z7 yellow
        assert all(contrast(t[k], z[k]) >= 4.5 for k in t), (z, t)


def test_the_model_page_shows_one_model_and_its_two_fits():
    """GoodPush issue 11: one card near the top, the best fit (when and how it was made, what it used, a link to reset
    it in Settings - no reset button on the Model page) beside the ranges (the verdict, which run on what data, its
    checks, the next refresh, the Run button), the backtest under both; Fitted to and Backtest leave the Status tiles;
    the fit's parameters folded below the sampler's details. Settings says Rebuild everything doesn't reset the model
    and calls the fresh fit Reset the model."""
    model = (JS / "pages" / "model.js").read_text(encoding="utf-8")
    page = model.split("\n  html() {", 1)[1]
    assert page.index("${this.fitsCard()}") < page.index('<p class="mdgroup">What the model says about you</p>')
    assert page.index("${this.samplerSection()}") < page.index("${this.parametersSection()}")
    card = model.split("  fitsCard() {", 1)[1].split("\n  }\n", 1)[0]
    assert "One model, two fits" in card and '<div class="grid g2">${best}${ranges}</div>' in card
    best, ranges = card.split("const best", 1)[1].split("const ranges", 1)   # simple first: one line each (Vincent,
    ranges, more = ranges.split("const bestMore", 1)                          # 2026-11-29), the rest under Details
    assert "${this.inputsCard()}" not in best and "${this.runCard.inner(D, V.state)}" in ranges and "V.short" in ranges
    assert "${this.inputsCard()}" in more and "${this.nextRefresh()}" in more and "${V.say}" in more
    assert '<details class="mdmore" id="mdFitsMore"${this.fitsMore.value ? " open" : ""}><summary>Details</summary>' in card
    assert '<div class="grid g2">${bestMore}${rangesMore}</div>' in card and 'new Pref("md_fits_more", false)' in model
    assert '$("#mdFitsMore")?.addEventListener("toggle", (e) => this.fitsMore.set(e.target.open));' in model
    assert all("short:" in model.split(f'state: "{s}"', 1)[1][:30] or "short:" in model.split(f'state: "{s}"', 1)[1][:120]
               for s in ("none", "kept", "ok", "rough"))
    assert 'href="#settings/data">Reset the model</a>' in card and "physio_fresh" not in model
    assert "F.made" in card and "F.kind" in card and "G?.kind" in card and "G?.inputs" in card and "behind the best fit" in card
    assert all(f"{k}:" in model.split("const FIT_KIND", 1)[1].split("};", 1)[0] for k in ("update", "full", "fresh", "refresh"))
    status = model.split("  statusHtml(D", 1)[1].split("\n  }\n", 1)[0]
    assert 'tile("Fitted to"' not in status and 'tile("Backtest"' not in status and 'tile("Version"' in status
    assert "R.due_on" in model and "R.last_tried" in model and "R.every_days" in model
    assert '<button class="btn sm${primary ? " primary" : ""}" id="mdRunGo"' in model and ">Rebuild ranges</button>" in model
    assert "Run sampling + backtest" not in model                # (Vincent, 2026-11-29: a small button, named for what it does)
    params = model.split("  parametersSection() {", 1)[1].split("\n  }\n", 1)[0]
    assert '<details class="fold" id="mdParams">' in params and "p.prior_sd" in params and "p.group" in params
    settings = (JS / "pages" / "settings.js").read_text(encoding="utf-8")
    assert ">Reset the model</button>" in settings and "Fit the model from scratch" not in settings
    assert "model isn't reset" in settings and 'a sampling run on the\n        <a href="#model">Model</a> page' in settings
    css = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    assert ".mdfit + .mdfit" in css and ".mdbt" in css

def test_the_power_curve_colours_ignore_the_theme():
    """2026-11-27: the power-over-time durations (Rider page) take one cividis range in light and dark mode, the
    highest power (shortest duration) yellow at the top of the ramp."""
    rider = (JS / "pages" / "rider.js").read_text(encoding="utf-8")
    body = rider.split("  powerColour(s) {", 1)[1].split("\n  }", 1)[0]
    assert "theme" not in body and "prefers-color-scheme" not in body
    assert "(1 - a) * j / (POWER_S.length - 1)" in body                         # the last duration ends on 1: yellow
    assert re.search(r'HEAT_RAMP = \[.*"#fee838"\]', rider)


def test_at_your_hours_goes_to_the_hours_setting():
    """2026-11-30: "at your hours" (the Calendar's week totals, the Plan page's weeks) is a link to Settings > Plan >
    Hours per week; #settings/<section>/<setting> opens the section, centres that setting, focuses it and lights it."""
    cal = (JS / "calendar" / "calendar.js").read_text(encoding="utf-8")
    plan = (JS / "pages" / "plan.js").read_text(encoding="utf-8")
    settings = (JS / "pages" / "settings.js").read_text(encoding="utf-8")
    assert 'export const HOURS_SETTING = "#settings/plan/hours_per_week";' in cal
    for js in (cal, plan):
        assert re.search(r'<a class="[^"]*hrlim[^"]*" href="\$\{HOURS_SETTING\}"', js)
        assert '<span class="hrlim"' not in js and '<div class="s hrlim"' not in js
    assert '!e.target.closest("a") && e.target.closest(".ws")' in cal          # the week's own click leaves the link be
    assert 'const want = router.routeArg(), [secId, key] = want.split("/");' in settings
    jump = settings.split("  jumpTo(section, key) {", 1)[1].split("\n  }\n", 1)[0]
    assert '.setting[data-key="${CSS.escape(key)}"]' in jump and ".focus(" in jump and '"lit"' in jump
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    assert ".setting.lit{" in css and "a.hrlim{" in css


def test_a_base_or_build_dropped_on_the_calendar_is_one_3_plus_1_block():
    """2026-11-30: a Base or Build chip dropped on the Calendar makes a 4-week phase (was 6): with its cadence of 3
    loading weeks (season.PHASE_TYPES), that's 3 weeks on, 1 recovery week."""
    from goodpush.planning.season import PHASE_TYPES, Phase
    js = (JS / "calendar" / "season.js").read_text(encoding="utf-8")
    weeks = dict(re.findall(r"(\w+): (\d+)", js.split("const NEW_WEEKS = ", 1)[1].split("};", 1)[0]))
    for kind in ("base", "build"):
        assert int(weeks[kind]) == PHASE_TYPES[kind][1] + 1 == 4
        assert Phase(type=kind, start="2026-11-30", weeks=4).recovery_weeks == [3]


def test_fitness_has_all_data_stacked_under_the_pinned_load_chart():
    """2026-11-30: Fitness > All data: sleep, sleep score, HRV, resting HR, hours on the bike, TSS and the model (CP, LT1,
    MAP), each a small chart in the load chart's group "pmc" (one zoom and crosshair), under the load chart, which stays
    pinned (sticky from md up) while they scroll by; the server sends the day's wellness numbers with the load's."""
    fit = (JS / "pages" / "fitness.js").read_text(encoding="utf-8")
    ids = re.findall(r'\["(ad\w+)", "', fit.split("const ALL_DATA = ", 1)[1].split("];", 1)[0])
    assert ids == ["adSleep", "adScore", "adHrv", "adRhr", "adHours", "adTss", "adModel"]
    charts = fit.split("  chartAllData() {", 1)[1].split("\n  }\n", 1)[0]
    assert all(f'EChart.draw("{i}"' in charts for i in ids) and charts.count('group: "pmc"') == 3   # base, the weeks, the model
    assert "this.chartAllData();" in fit.split("  chartPMC(", 1)[1].split("\n  }\n", 1)[0]
    page = fit.split("  html() {", 1)[1]
    assert page.index('<div id="pmc" class="chart h-[210px]">') < page.index("${this.allDataHtml()}")
    assert '<div class="card md:sticky md:top-[calc(var(--nav-h)+8px)] md:z-5">' in page
    assert '<div id="pmcForm" class="chart xs h-[105px]">' in page      # the pinned charts kept small
    # the load chart sits in a selgrid beside the selection panel: All data uses the same columns, so the days line up
    all_data = fit.split("  allDataHtml() {", 1)[1].split("\n  }\n", 1)[0]
    assert '<div class="card selgrid"><div>' in all_data and "</div><aside></aside></div>" in all_data
    server = (Path(__file__).parents[1] / "src" / "goodpush" / "app" / "server.py").read_text(encoding="utf-8")
    pmc = server.split('out["pmc"] = _series(daily, days=None, cols=(', 1)[1].split("))", 1)[0]
    assert all(f'"{c}"' in pmc for c in ("sleep_h", "sleep_score", "hrv", "hrv_base_low", "hrv_base_high", "rhr", "rhr_base"))
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    assert r".md\:sticky" in css and r".md\:z-5" in css and r".h-\[210px\]" in css and r".h-\[105px\]" in css


def test_fitness_click_on_the_line_opens_a_ride_in_a_band_its_numbers():
    """2026-11-30: a click on the load chart near the load / fatigue line opens that day's ride; away from it, inside
    a found climb / fall band, it selects the band and shows its numbers (headed by the band's label). charts.js hands
    onPick a second argument, away(v): pixels from the click to the value v; the form chart only opens rides."""
    charts = (JS / "charts.js").read_text(encoding="utf-8")
    fit = (JS / "pages" / "fitness.js").read_text(encoding="utf-8")
    assert "this.spec.onPick(x, away)" in charts and "convertToPixel({yAxisIndex: 0}, v) - py" in charts
    assert "select(range) {" in charts and "clear() { this.select(null); }" in charts
    assert "static LINE_PX = 12;" in fit
    assert "const onLine = !away || [s.ctl[k], s.atl[k]].some((v) => v != null && away(v) <= FitnessPage.LINE_PX);" in fit
    assert "dropMenu" not in fit and "Mark periods" not in fit and "label_period" not in fit   # no labelling (2026-12-01)
    assert "label: `${(CAUSE[q.cause] || [q.cause])[0]} in a ${q.days}-day break`" in fit   # a break: its numbers
    assert fit.count("this.panel().select(this.band.range);") == 2
    assert "onPick: (xv) => pick(xv)" in fit                       # the form chart: no band test, a click is a ride
    assert "const g = hits[(hits.indexOf(this.band?.src) + 1) % (hits.length || 1)];" in fit   # shortest first, then the next
    assert "const b = this.band?.range === r ? this.band : null;" in fit
    assert "<b style=\"color:var(${b.color})\">${esc(change)}</b>" in fit   # the change in the band's colour


def test_fitness_shows_the_load_trend_and_the_climb_review():
    """2026-11-30: the Trend toggle shades climbs / holds / falls (models.load_trend, via the server's LoadBands); a
    fold lists each climb with what it brought and the climb review's findings (models.climb_review)."""
    fit = (JS / "pages" / "fitness.js").read_text(encoding="utf-8")
    assert ">Trend</button>" in fit and "Load climbing" in fit
    assert "${this.climbsHtml(ins.climbs)}" in fit and "climbsHtml(c) {" in fit
    assert fit.count("r.end_jump == null") == 2 and fit.count("<th class=\"n\">Last wk</th>") == 2      # the end jump
    assert "${this.fallsHtml(ins.falls)}" in fit and "fallsHtml(f) {" in fit and "r.unplanned ?" in fit
    assert "${this.holdsHtml(ins.holds)}" in fit and "holdsHtml(h) {" in fit and "Sliding (stall)" in fit
    assert "fitGains" not in fit and "ins.progress" not in fit                    # Biggest gains: retired (2026-12-01)
    plan = (JS / "pages" / "plan.js").read_text(encoding="utf-8")
    cal = (JS / "calendar" / "calendar.js").read_text(encoding="utf-8")
    assert "push week" not in plan + cal and "PUSH_WEEK_TIP" not in plan + cal            # no push weeks (2026-12-01)
    assert "(c.findings || []).map((f) => `<p class=\"small\">${esc(f)}</p>`)" in fit


def test_covered_charts_show_no_tooltips():
    """2026-12-01: the charts under the sticky load chart follow its pointer (a group) but show their tooltip only
    where they're on screen and not covered (ECharts' tips sit above everything); scrolling clears the tips."""
    charts = (JS / "charts.js").read_text(encoding="utf-8")
    assert "if (px == null || !this.seen(px, py)) { this.chart.dispatchAction({type: \"hideTip\"}); return; }" in charts
    assert "return this.box.contains(document.elementFromPoint(r.left + px, r.top + py));" in charts
    assert 'window.addEventListener("scroll", () => EChart.hideTips(), {passive: true});' in charts


def test_every_module_parses():
    """2026-12-01: a line break inside a string in one module stopped the whole app from loading (0.6.0); the checks
    above read names, not syntax. Node parses each module (ES module syntax) where it's installed: on PATH, or
    GOODPUSH_NODE; skipped without it."""
    import os
    import shutil
    import subprocess
    import pytest
    node = os.environ.get("GOODPUSH_NODE") or shutil.which("node")
    if not node:
        pytest.skip("node not found: set GOODPUSH_NODE to check the modules' syntax")
    bad = []
    for f in sorted(JS.rglob("*.js")):
        r = subprocess.run([node, "--experimental-default-type=module", "--check", str(f)],
                           capture_output=True, text=True, encoding="utf-8")
        if r.returncode:
            bad.append(f"{f.relative_to(JS)}: {(r.stderr.strip().splitlines() or ['?'])[0]}")
    assert not bad, "\n".join(bad)


def test_fitness_breaks_follow_the_trend_and_all_data_is_smoothed():
    """2026-12-01: the training breaks shade the load chart only with Trend on (with the climbs, holds and falls); the
    All data charts' daily readings are faint, with a line smoothed over about a week (Hale's filter, expSmooth)."""
    fit = (JS / "pages" / "fitness.js").read_text(encoding="utf-8")
    charts = (JS / "charts.js").read_text(encoding="utf-8")
    assert "drops = this.showGains.value ? dips.drops.data?.dips || [] : [];" in fit
    assert 'id="pmcGainsKey"' in fit and "training breaks, by cause</span></div>" in fit   # in the trend's legend
    assert "expSmooth(s[k] || [], boxSigma(FitnessPage.SMOOTH_DAYS))" in fit and "static SMOOTH_DAYS = 7;" in fit
    assert fit.count("...daily(") == 2 and fit.count("series: daily(") == 2         # sleep, score, HRV, resting HR
    assert "opacity: s.opacity ?? 1}" in charts                                      # a faint line
    assert fit.count('class="chart xs h-[90px]"') == 1                               # narrow: more of them on screen
    assert fit.count("positive: true") == 3 and "min: spec.positive ? Math.max(0, min) : min" in charts   # HRV can't be < 0
    assert "yMax: 100" in fit and "Math.min(spec.yMax, max)" in charts             # a score tops out at 100


def test_hours_and_tss_are_weekly():
    """2026-12-01: All data's hours on the bike and TSS are a week's totals (Monday to Sunday) as lines, a point
    mid-week; the week under way is a dashed last step with its total so far in the tooltip, headed by the week."""
    fit = (JS / "pages" / "fitness.js").read_text(encoding="utf-8")
    charts = (JS / "charts.js").read_text(encoding="utf-8")
    assert "weekly(s) {" in fit and "const w = this.weekly(s)" in fit and "(new Date(t).getDay() + 6) % 7" in fit
    assert 'this.weekLine(w, w.hours, css("--s1")' in fit and 'this.weekLine(w, w.tss, css("--s4")' in fit
    assert "open && i >= last - 1 ? v : null" in fit and "so far (${w.n[i]} of 7 days)" in fit
    assert "s.hours || []" not in fit and "s.tss || []" not in fit                  # no daily bars left
    assert "spec.tipHead ? spec.tipHead(xx)" in charts


def test_the_load_line_is_drawn_over_fatigue():
    """2026-12-01: the load chart draws fatigue (ATL) first, so the load (CTL) line is in front; its tooltip still
    lists load first (tipReverse)."""
    fit = (JS / "pages" / "fitness.js").read_text(encoding="utf-8")
    assert fit.index('name: "Fatigue (ATL)"},') < fit.index('name: "Load (CTL)"},')
    assert fit.index('name: "Fatigue, planned"') < fit.index('name: "Load, planned"')
    assert "select: this.pmcSel, tipReverse: true," in fit
