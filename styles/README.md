# The app's stylesheet (Tailwind CSS v4 + daisyUI 5)

`styles/app.css` is the source; `python styles/build.py` compiles it into `src/goodpush/app/static/app.css`,
which is committed. The app, pip installs and the Mac / Windows packaging (`packaging/`) use the committed file and
never run a build. Node isn't needed.

```
python styles/build.py           # build once (minified): do this before committing a style change
python styles/build.py --watch   # rebuild on every change while you edit
```

Rebuild whenever you change `styles/app.css`, or add a Tailwind / daisyUI class to `index.html` or `js/`: Tailwind
only writes the classes it finds in those files.

## Pinned versions

| What | Version | Where |
|---|---|---|
| Tailwind CSS standalone CLI | 4.3.5 | `build.py` (`TailwindBuild.VERSION`, SHA-256 per platform); downloaded once into `styles/.bin/` (git-ignored) |
| daisyUI | 5.8.3 | `vendor/daisyui.mjs`, `vendor/daisyui-theme.mjs`: the release files, unchanged (`tests/test_app_static.py` checks their hashes) |

The Tailwind CLI is a ~100 MB binary per platform, so it isn't committed; `build.py` fetches the pinned release and
refuses it if its checksum differs. To upgrade either one: replace the files / version and checksums, rebuild,
update the hashes and banner check in `tests/test_app_static.py` and the versions in `packaging/notices.py`,
and check every page in light and dark at laptop and phone widths.

## How it fits together

* **Themes**: two daisyUI themes named `light` and `dark` in `app.css`. `<html data-theme="light|dark">` picks one
  (the top bar's theme button, `ThemeSwitch` in `js/main.js`); no attribute follows the system.
* **The app's colour names** (`--bg`, `--surface`, `--ink`, `--ink2`, `--muted`, `--line`, `--accent`, `--s1`...,
  `--good`, `--warn`, `--bad`, `--z1`...) are defined inside the same theme blocks, in hex. The charts read them
  with `css("--ink")` (`js/util.js`) when they draw, so ECharts follows the theme; ECharts can't parse `oklch`,
  so keep them hex.
* **Contrast**: text colours (`--muted`, `--warn`, `--good`, `--bad`, `--accent`) are at least 4.5:1 (WCAG AA) on the
  page and on cards in both themes. Check a new one before adding it.
* **No preflight**: Tailwind's reset isn't loaded, so the browser's base styles (paragraph margins, list bullets)
  stay as the pages expect. Where a daisyUI component holds plain buttons (`menu`), a small reset in `@layer base`
  clears their border and background, below daisyUI's layer so its hover and active colours still apply.
* **The cascade**, lowest first: daisyUI's components, then the app's own CSS (`@layer utilities.app`, everything
  after the theme blocks), then Tailwind's utility classes. So a utility in the markup (`mt-0`, `text-muted`,
  `md:grid-cols-2`) wins over the app's CSS, and the app's CSS still restyles daisyUI's (`.btn`).
* **daisyUI: only what `include:` names**: the base the themes need (`properties`, `rootcolor`, `scrollbar`, `svg`),
  the `radius` utilities and the components the app uses. A page that takes up another component adds it to the
  list. `card`, `stack`, `steps` and `tab` can't be added while the app has its own classes with those names.
* **The shared components are daisyUI's**, named in the markup, with the app's look set through daisyUI's own
  variables in `app.css` (this layer wins over daisyUI's, so a variant whose variables `.btn` sets is restated
  after it):

  | Component | Classes | Where |
  |---|---|---|
  | Buttons | `btn` + `btn-primary`, `btn-sm`, `btn-ghost`, `btn-circle`, `btn-error btn-outline` (a destructive one) | everywhere |
  | Segmented row | `join` of `btn join-item`, the one on `btn-active` | `Segmented` in `controls.js` |
  | Chips, status pills | `badge` in the verdict colours | `BADGE`, `PILL`, `tone()` in `widgets.js` |
  | Dots | `status` | the sync lights (`led()` in `status_bar.js`) |
  | Spinner | `loading loading-spinner loading-xs` | `SPINNER` in `util.js` |
  | Toast | `toast` holding an `alert` | `Toast` in `api.js` |
  | Dialogs | `modal` + `modal-box` (`modal-open` on a `<div>`; Ask's `<dialog class="modal">`) | `MODAL`, `MODAL_BOX`, `MODAL_X` in `controls.js` |
  | Fields | `input`, `select`, `textarea`, `checkbox checkbox-xs checkbox-primary`, `range range-xs` | every field |
  | Menu | `menu`, the picked item `menu-active` | the menu by the pointer (`dips.js`) |
  | Tables | `table` | every table (its look set by element: `table` is a Tailwind utility too) |
  | Top bar | `navbar`, its right end `navbar-end` | `index.html` (its layout in utilities) |
  | Page tabs | the app's pills on a laptop; `max-md:dock` on a phone (the bottom bar), labels `dock-label` | `#tabs` in `index.html`, `.on` from `main.js` |
  | Menus that open | `dropdown` (+ `dropdown-top` / `-bottom` / `-end`) with a `dropdown-content`, opened by code | `Dropdown` in `controls.js`: More (`main.js`), the athlete menu (`athlete_menu.js`), the sync / Setup popovers (`POP` in `status_bar.js`) |
  | Their lists | `menu`, a heading `menu-title`, the athlete shown `menu-active` | More's pages, the athletes |
  | Tip | `tooltip tooltip-bottom tooltip-end` + `tooltip-content` | the sync icon (`TIP` in `status_bar.js`); none on a touch screen |
  | Progress | `progress` | the job chip's bar (`JOB_BAR` in `api.js`) |

  Cards and tiles stay the app's own: daisyUI's `card` is a flex column, which would put each piece of inline text
  in a card on its own line. So do the level bars (`.bar`: a share or a level, not progress).

  Opened by code, a dropdown always has `dropdown-open` or `dropdown-close`: with neither, daisyUI opens it on focus
  alone, and a second click on its button would leave it open. A `menu` is often a `<ul>`: the base layer takes the
  browser's list margin off it. On a phone the dock's items keep the app's look (`.tabs` in `app.css`): one width
  each, no marker line under the page's item (it's in the accent colour) and no dimming on hover (the dimming would
  reach More's open menu). An element with a display utility (`flex`, `navbar-end`) and a
  `hidden` attribute needs `[&[hidden]]:hidden`: the utility wins over the browser's `[hidden]`.

  The top bar fits from a 320 px phone up, its parts never on top of each other. Short of room, the brand gives way
  (`min-w-0` on it and its `btn`, which daisyUI keeps from shrinking; the athlete's name `truncate`, the logo down to
  `min-w-16`); the tabs (`md:flex-none`) and the right end (`flex-none`) don't. Below `lg` the Guide link is left out
  (Help links to it; on a phone More does) and Quit is an icon (`max-lg:btn-circle`); below `sm` the right end's
  gaps are 4 px. The tightest widths are 761 px (the tabs' icons, Setup's count) and 1501 px (the tabs' names):
  something new in the bar, check it there and at 320 px, with Quit and a second athlete shown.
* **Tokens** (`@theme`): the utilities have the app's values and no others.
  * Breakpoints `sm` 441 px, `md` 761 px (the top bar's tabs; narrower is the phone's bottom bar), `lg` 1001 px.
  * Text `text-2xs` 11, `text-xs` 12, `text-sm` 13, `text-md` 14, `text-base` 15, `text-lg` 17, `text-xl` 20,
    `text-2xl` 24 px.
  * Colours: the theme blocks' names (`text-ink`, `text-ink2`, `text-muted`, `bg-surface`, `bg-surface2`,
    `border-line`, `border-grid`, `text-good`, `bg-warn-bg` ...), so utilities follow light and dark. Tailwind's own
    palette (`red-500` ...) is switched off.
  * Corners: daisyUI's `rounded-box` (cards), `rounded-field` (inputs, buttons), `rounded-selector`, and
    `rounded-full`. Shadows: `shadow-pop` (menus, popups), `shadow-modal` (dialogs).
* **Focus**: one `:focus-visible` ring (2 px, `--accent`) for everything keyboard-reachable. Don't remove outlines.
* **Pages are styled with utilities**: every page's layout, spacing, type and colour is in its markup. There's no
  page CSS and no inline `style="margin..."` / `"padding..."` (`tests/test_app_static.py` checks both); the old
  layout helpers (`.row`, `.spacer`, `.small`, `.muted`, `.g2`, `.g3`) are gone. Inline styles stay for values the
  code works out (a bar's width, a series colour).
* The rest of `app.css` is the app's own CSS, written with the theme variables: cards, tiles, charts and their
  tooltips, the page tabs' look, daisyUI's variables, and what follows states set from JS (the calendar's week
  grid and dragging, the workout builder's canvas, the sync icon's state, a model table that stacks on a phone).
