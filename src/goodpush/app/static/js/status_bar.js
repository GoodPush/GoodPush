// The top bar's two small status controls: the sync icon (state at a glance, a tooltip, a popover per data type,
// Update now, a link to the Sync page) and the setup checklist pill (connect your data, check it, plan your season, ride it),
// each task snoozed, dismissed or checked in this browser, with a bar at the bottom while you check a task's page
// (SyncStatus, SetupTasks, StatusBar).
import {Dropdown, Pref} from "./controls.js";
import {api, jobs, S} from "./api.js";
import {$, esc, fmt, LOCAL} from "./util.js";
import {niceDate, sessions, today} from "./widgets.js";
import {exportDrop} from "./export_drop.js";

// two arrows round the state's mark: the data on this computer brought up to date (not a cloud: nothing goes to one)
const ARROWS = '<path d="M19 9a7.5 7.5 0 0 0-13.2-1.8M5 15a7.5 7.5 0 0 0 13.2 1.8"/><path d="M19 4.5V9h-4.5M5 19.5V15h4.5"/>';
const MARK = {ok: '<path d="M9.5 12l1.8 1.8 3.2-3.3"/>', warn: '<path d="M12 9.5v3M12 14.8v.01"/>',
  bad: '<path d="M10 10l4 4M14 10l-4 4"/>', off: '<path d="M4 4l16 16"/>', run: ""};
export const syncIcon = (level) => `<svg viewBox="0 0 24 24" aria-hidden="true">${ARROWS}${MARK[level] || ""}</svg>`;
const LEVEL_LABEL = {ok: "Up to date", bad: "Last update had a problem", off: "No data source connected", run: "Updating…"};

// a Setup task's needed / optional mark (daisyUI's badge; whole class names here, so the build finds them)
const TAG = "ml-1.5 badge h-auto rounded-full border-0 px-1.75 py-px align-baseline text-2xs font-semibold";
// a light for a sync source (daisyUI's status dot): ok, warn, bad, or grey
const LED = {ok: "bg-good", warn: "bg-warn", bad: "bg-bad"};
// the popover under the sync icon or the Setup pill: the content of daisyUI's dropdown #statusbar (StatusBar opens and
// closes it), under the bar's right end; on a narrow phone across the screen. stpop: today.js's keys skip it.
// POP_ROW a data type's light, name and newest; TASK one setup task (TASK_LINE between two), CHK its round mark
const POP = "stpop dropdown-content mt-2.5 flex max-h-[calc(100vh-90px)] w-92.5 max-w-[calc(100vw-24px)] flex-col gap-2.5 overflow-auto rounded-box border border-line bg-surface p-3.5 text-md text-ink shadow-pop max-sm:fixed max-sm:inset-x-2 max-sm:top-14.5 max-sm:mt-0 max-sm:w-auto max-sm:max-w-none";
const POP_HEAD = "m-0 text-base";
const POP_ROW = "grid grid-cols-[12px_minmax(0,1fr)_auto] items-center gap-2 border-t border-grid py-1.75 text-sm first:border-t-0";
const TASK = "grid grid-cols-[22px_minmax(0,1fr)] gap-2.5 py-2.25";
const TASK_LINE = "border-t border-grid";
const CHK = {open: "border-line", done: "border-good bg-good text-bg"};
// the Setup pill (daisyUI's button, 32 px tall; on a narrow phone only its ring, round) and the sync icon's tooltip
// (daisyUI's, under the icon at its right end; none while its popover is open, none on a touch screen: app.css)
const PILL = "setuppill btn btn-sm h-8 gap-1.5 rounded-full pr-2.75 pl-1 text-sm font-semibold max-sm:w-8 max-sm:p-0";
const TIP = "tooltip-content max-w-none whitespace-nowrap rounded-selector px-2.5 py-1.5 text-sm text-bg";
export const led = (s, cls = "") => `<span class="status size-2.25 flex-none ${LED[s] || "bg-muted"}${cls ? " " + cls : ""}"></span>`;
const dayDiff = (a, b) => Math.round((new Date(a + "T12:00:00") - new Date(b + "T12:00:00")) / 864e5);
// days between today and the newest morning (sleep / HRV) goodpush has; null: none at all
export function wellnessAge() {
  const t = S.today || {}, td = today();
  return t.wellness_date && td ? dayDiff(td, t.wellness_date) : null;
}
// "this morning", "yesterday", "Tue, 24 Nov"
export function morningLabel(ds) {
  const td = today(), d = ds && td ? dayDiff(td, ds) : null;
  return d == null ? "–" : d <= 0 ? "this morning" : d === 1 ? "yesterday" : niceDate(ds);
}
// an ISO time ("2026-11-27T07:52:10") as "07:52", "yesterday 07:52", "Nov 25 07:52"
export function whenLabel(iso) {
  if (!iso) return "never";
  const ds = iso.slice(0, 10), hm = iso.slice(11, 16), td = today(), d = td ? dayDiff(td, ds) : null;
  if (d === 0) return hm || "today";
  if (d === 1) return `yesterday${hm ? " " + hm : ""}`;
  return `${niceDate(ds, {day: "numeric", month: "short"})}${hm ? " " + hm : ""}`;
}

// Bring in from: Garmin, intervals.icu or both (sync.DataSource; [garmin] pull and [intervals_icu] pull in
// goodpush.toml), a choice only once both keys are set. The same control in the sync popover, the Sync page and
// Settings; a pick is saved and the state loaded again, which redraws them all.
const SOURCE_NAME = {garmin: "Garmin", intervals_icu: "intervals.icu", both: "Garmin and intervals.icu"};
class SourceChoice {
  OPTIONS = [["garmin", "Garmin"], ["intervals_icu", "intervals.icu"], ["both", "Both"]];

  shown() { return !!S.garmin_api?.configured && !!S.intervals_icu?.configured; }

  html() {
    if (!this.shown()) return "";
    return `<div class="flex flex-wrap items-center gap-2.5"><span class="text-sm text-muted">Bring in from</span>
      <div class="join" role="group" aria-label="Bring in your rides, sleep and HRV from">${this.OPTIONS.map(([v, t]) =>
        `<button type="button" class="btn btn-sm join-item${S.data_source === v ? " btn-active" : ""}" data-source="${v}" aria-pressed="${S.data_source === v}">${t}</button>`).join("")}</div></div>`;
  }

  wire(root) {
    root.querySelectorAll("[data-source]").forEach((b) => b.addEventListener("click", () => this.pick(b.dataset.source)));
  }

  pick(v) {
    if (v === S.data_source) return;
    const first = v !== "garmin" && !S.intervals_icu?.last_pull?.at;       // intervals.icu's whole history comes first
    api.saveOnly({action: "data_source", value: v},
      `Rides, sleep and HRV now come from ${SOURCE_NAME[v]}${first ? " – press Update now to bring in your history" : ""}`);
  }
}
export const sourceChoice = new SourceChoice();

class SyncStatus {
  // where the data comes from (sync.DataSource): Garmin, intervals.icu, both or none ("")
  source() {
    const g = !!S.garmin_api?.pull, i = !!S.intervals_icu?.pull;
    return g && i ? SOURCE_NAME.both : g ? SOURCE_NAME.garmin : i ? SOURCE_NAME.intervals_icu : "";
  }

  // the last update of each source Update now uses: [{at, stopped, skipped, retry}]
  lastSyncs() {
    const G = S.garmin_api || {}, I = S.intervals_icu || {};
    return [G.pull ? G.last_sync || {} : null, I.pull ? I.last_pull || {} : null].filter(Boolean);
  }

  // one state for the icon: run (a job is going), off (no source and no mornings), bad (the last update stopped or
  // failed), warn (the newest morning is older than today), ok
  level() {
    const J = jobs.JOB || {}, age = wellnessAge();
    if (J.running) return "run";
    if (!this.source() && age == null) return "off";
    const failedJob = J.ok === false && J.t && Date.now() / 1000 - J.t < 12 * 3600;
    if (failedJob || this.lastSyncs().some((l) => l.stopped)) return "bad";
    return age === 0 ? "ok" : "warn";
  }

  label(level) { return level === "warn" ? `${this.source() || "Your data"} is behind` : LEVEL_LABEL[level]; }

  tip(level) {
    const J = jobs.JOB || {}, age = wellnessAge(), at = this.lastSyncs().map((l) => l.at).filter(Boolean).sort().at(-1);
    if (level === "run") return `${J.name || "Updating"}…`;
    if (level === "off") return "Garmin or intervals.icu not connected · no sleep or HRV yet";
    const morning = age == null ? "no sleep or HRV yet" : `sleep & HRV from ${morningLabel(S.today.wellness_date)}`;
    if (level === "bad") return `Last update had a problem · ${morning}`;
    return `${level === "ok" ? "Up to date" : this.label(level)} · ${morning}${at ? ` · checked ${whenLabel(at)}` : ""}`;
  }

  // [state, what, newest] for each kind of data goodpush brings in or sends out
  rows() {
    const age = wellnessAge(), R = S.rides?.[0], out = [], L = this.lastSyncs();
    out.push([age == null ? "off" : age === 0 ? "ok" : L.some((l) => l.stopped) ? "bad" : "warn", "Sleep, HRV, resting HR",
      age == null ? "no data yet" : morningLabel(S.today.wellness_date)]);
    out.push([R ? (L.some((l) => l.retry?.length) ? "warn" : "ok") : "off", "Rides", R ? whenLabel(R.start || R.date) : "no rides yet"]);
    const I = S.intervals_icu || {}, inc = S.incyclist || {}, gh = S.google_health || {};
    if (I.pull) out.push([I.last_pull?.at ? (I.last_pull.stopped ? "bad" : "ok") : "warn", "intervals.icu → rides, mornings",
      I.last_pull?.at ? whenLabel(I.last_pull.at) : "not brought in yet"]);
    if (I.configured) out.push([I.last_push?.at ? "ok" : "warn", "Plan → intervals.icu", I.last_push?.at ? whenLabel(I.last_push.at) : "not sent yet"]);
    if (inc.sync) out.push([inc.written ? "ok" : "warn", "Plan → Incyclist", inc.written ? whenLabel(inc.written) : "not written yet"]);
    if (gh.connected) out.push([gh.last_sync?.at ? "ok" : "warn", "Fitbit (Google Health)", gh.last_sync?.at ? whenLabel(gh.last_sync.at) : "not synced yet"]);
    for (const c of this.peers()) out.push([c.last ? "ok" : "warn", `Other computer: ${c.label || c.name}`, c.last ? whenLabel(c.last) : "not synced yet"]);
    return out;
  }

  peers() { return (S.peers?.computers || []).filter((c) => c.can_start); }

  note() {
    const G = S.garmin_api || {}, ls = G.last_sync || {}, src = this.source();
    if (!src) return "Add your Garmin Personal API key or your intervals.icu key in Settings once. After that goodpush brings in your data by itself.";
    const stopped = this.lastSyncs().find((l) => l.stopped);
    if (stopped) return esc(stopped.stopped);
    const parts = [G.auto_hours > 0 ? `Checks ${src} every ${fmt(G.auto_hours)} h while the app runs` : "Automatic checks are off"];
    if (ls.skipped) parts.push(`Garmin didn't answer ${ls.skipped} request${ls.skipped > 1 ? "s" : ""}: fetched again next update`);
    return parts.join(" · ");
  }

  popover() {
    const lv = this.level(), peers = this.peers();
    return `<div class="${POP}" role="dialog" aria-label="Sync status"><h4 class="${POP_HEAD}">${esc(this.label(lv))}</h4>
      <div class="flex flex-col">${this.rows().map(([s, k, w]) => `<div class="${POP_ROW}">${led(s)}<span>${esc(k)}</span><span class="text-right tabular-nums text-muted">${esc(w)}</span></div>`).join("")}</div>
      <div class="text-sm text-muted">${this.note()}</div>
      ${sourceChoice.html()}
      <div class="flex flex-wrap items-center gap-2.5">${this.source()
        ? `<button class="btn btn-sm btn-primary" data-st="garmin_sync"${lv === "run" ? " disabled" : ""}>Update now</button>`
        : '<a class="btn btn-sm btn-primary" href="#settings/keys">Connect your data</a>'}
        ${peers.length && LOCAL ? `<button class="btn btn-sm" data-st="peer_sync_all">Sync other computer</button>` : ""}
        <span class="flex-1"></span><a class="text-sm" href="#sync">All sync details →</a></div></div>`;
  }
}
export const syncStatus = new SyncStatus();

// the setup checklist in three stages: connect your data, check it, plan your season. A task is {key, stage, title,
// text (what it gives), done, act (its buttons), required / optional}. A task you check by eye also has look (what to
// look at, in the bar at the bottom while you do) and ok (its button's word), and is done once you press that.
const STAGES = [["connect", "Connect your data"], ["check", "Check your data"], ["season", "Plan your season"],
  ["ride", "Ride your plan"]];
// the bar at the bottom while you check a task's page: bottom left, clear of the job chip in the middle; on a phone
// across the screen above its bottom bar
const CHECK_BAR = "fixed bottom-4 left-4 z-40 flex w-110 flex-col gap-1.5 rounded-box border border-line bg-surface px-3.5 py-2.5 text-sm text-ink shadow-pop max-md:inset-x-2 max-md:bottom-20 max-md:w-auto";
const STAGE_HEAD = "mt-1.5 mb-0 flex items-baseline gap-1.5 text-xs font-semibold uppercase tracking-wider text-muted";
const TITLE_BTN = "cursor-pointer border-0 bg-transparent p-0 text-left font-semibold text-ink hover:underline";

class SetupTasks {
  later = new Pref("setup_later", "{}");       // key -> the day it shows again
  hidden = new Pref("setup_hidden", "{}");     // key -> true: don't show
  checked = new Pref("setup_checked", "{}");   // key -> true: you looked and it's right
  checking = new Pref("setup_checking", "");   // the task whose page you're checking: its bar follows you
  expanded = "";                               // the task open in the checklist ("": the first not done)

  read(p) { try { return JSON.parse(p.value) || {}; } catch (e) { return {}; } }

  // a button to the page a task is checked on; it starts the bar at the bottom
  look(key, href, label) { return `<a class="btn btn-sm" href="${href}" data-look="${key}">${label}</a>`; }

  all() {
    const G = S.garmin_api || {}, P = S.physio, C = P?.full_run_cores, I = S.intervals_icu || {}, inc = S.incyclist || {};
    const ok = this.read(this.checked), A = S.settings?.values?.athlete || {}, races = S.season?.events || [];
    return [
      {key: "garmin", stage: "connect", title: "Connect your data",
        text: "Where are your rides, sleep and HRV? <b>Garmin</b>: its Personal API key, once. <b>intervals.icu</b>: if your watch and apps send everything there (Wahoo, Coros, Zwift, Oura, …), its API key brings in your whole history. Then new data comes in by itself.",
        done: G.configured || !!I.pull || wellnessAge() != null, required: true,
        act: '<a class="btn btn-sm" href="#settings/keys/garmin">Garmin</a><a class="btn btn-sm" href="#settings/keys/icu">intervals.icu</a>'},
      {key: "history", stage: "connect", title: "Bring in your whole history",
        text: `goodpush started with your last 90 days${S.import_guide?.first ? ` (rides from ${esc(niceDate(S.import_guide.first))})` : ""}. Your account export makes fitness, thresholds and the plan much better: <a href="https://www.garmin.com/account/datamanagement/exportdata/" target="_blank" rel="noopener">ask Garmin for it</a> (or Strava: Settings → My Account → Download your archive), then drop the .zip anywhere in the app.`,
        done: !S.import_guide?.show, act: '<label class="btn btn-sm">Choose the .zip<input type="file" id="setupzip" accept=".zip,application/zip" hidden></label>'},
      {key: "sync", stage: "check", title: "Is everything coming in?",
        text: "The Sync page has a light for each kind of data: rides, sleep, HRV, resting HR. Green is up to date; amber or grey is behind or never came.",
        look: "Every light green, with your latest ride and morning? If not, check that source in Settings.",
        done: !!ok.sync, ok: "Looks right", act: this.look("sync", "#sync", "Sync page")},
      {key: "spikes", stage: "check", title: "Look for spikes and bad readings",
        text: "A power meter glitch can leave a best effort that never happened, and lift your thresholds and the plan with it. goodpush sets aside power that doesn't fit the ride's heart rate: check those rides.",
        look: "Real or a glitch? On each ride, <b>They're real</b> keeps its power and <b>All its power is wrong</b> sets it aside. Doubt another ride? Open it: <b>Power is wrong</b>.",
        done: !!ok.spikes, ok: "Looks right", act: this.look("spikes", "#rides/flagged", "Rides set aside")},
      {key: "curve", stage: "check", title: "Does your power curve look like you?",
        text: "Rider shows your best efforts, the power–duration model drawn through them, and the thresholds it gives.",
        look: "Do your 1-, 5- and 20-minute bests match what you can do? Too high: click it on the curve for its ride, then <b>Power is wrong</b>. Too low: it hasn't seen you go all out yet; a hard effort or a ramp test teaches it.",
        done: !!ok.curve, ok: "Looks right", act: this.look("curve", "#rider", "Rider page")},
      {key: "athlete", stage: "check", title: "Tell it about you",
        text: "Weight gives your W/kg. Heart rates you know (max, threshold) beat its estimates; 0 lets it estimate.",
        look: "Weight and birth year; your heart rates if you know them. Save, then come back here.",
        done: !!ok.athlete || (A.birth_year > 0 && A.weight_kg > 0), ok: "Looks right",
        act: this.look("athlete", "#settings/athlete", "Settings")},
      {key: "model", stage: "check", title: "Run the full model",
        text: `Best once your data looks right. Your thresholds and the plan's sessions come from a quick best fit with no ranges. The full run takes about an hour (2 h at most)${C ? ` and keeps ${C.chains} of ${C.all} cores busy` : ""} at low priority: best started overnight.`,
        done: !P || !!P.cp_p05, act: '<a class="btn btn-sm" href="#model">Model page</a>'},
      {key: "races", stage: "season", title: "Add your races",
        text: "Each race with its priority: the season builds to your <b>A</b> races (about two weeks' taper), a <b>B</b> race gets a short taper, a <b>C</b> race is trained through. No races: the plan builds general fitness.",
        look: "Your races with their dates and priorities? The season's phases follow from them.",
        done: !!ok.races || races.length > 0, ok: "No races", act: this.look("races", "#plan", "Plan page")},
      {key: "week", stage: "season", title: "Fit the plan to your week",
        text: "Hours a week, rest days, and the days for key sessions and long rides are in Settings → Plan. Days you can't ride (travel, work) you mark on the Calendar.",
        look: "Hours, rest days, key and long-ride days right? Days away marked on the Calendar?",
        done: !!ok.week, ok: "Looks right",
        act: this.look("week", "#settings/plan", "Settings → Plan") + this.look("week", "#calendar", "Calendar")},
      {key: "planlook", stage: "ride", title: "Look over your plan",
        text: "The Calendar shows each day's session for the weeks ahead, the Plan page the season's phases leading to your races.",
        look: "Hard sessions on your key days, the long ride on your long-ride day, an easier week every few weeks? Drag a session to another day, or click it for an easier or harder one.",
        done: !!ok.planlook, ok: "Looks right",
        act: this.look("planlook", "#calendar", "Calendar") + this.look("planlook", "#plan", "Plan page")},
      {key: "rideapp", stage: "ride", title: "Send your plan to a ride app",
        text: "intervals.icu passes each planned session, with its steps, to your Garmin, Wahoo, Zwift or MyWhoosh; Incyclist gets them straight from goodpush.",
        done: !!I.configured || !!inc.sync, act: '<a class="btn btn-sm" href="#settings/icu">intervals.icu</a><a class="btn btn-sm" href="#settings/incyclist">Incyclist</a>', optional: true},
      {key: "firstride", stage: "ride", title: "Ride your first session",
        text: "Indoors on a smart trainer, which holds the session's watts for you, or outdoors with the session on your bike computer. Pick yours for the steps.",
        look: "Follow the steps for your way of riding, then ride today's session. Back here afterwards.",
        done: !!ok.firstride || sessions().some((s) => s.status === "done"), ok: "I rode it",
        act: this.look("firstride", "#help/indoor", "Indoors") + this.look("firstride", "#help/outdoor", "Outdoors")},
      {key: "learn", stage: "ride", title: "After your ride",
        text: "With the next update your ride comes in and is matched to that day's session. What to look at in it, and in the next session before you ride it.",
        look: "Today shows what you rode against the session. A ride: its load, intervals and heart rate. A session: why it's there, and how to make it easier or harder.",
        done: !!ok.learn, ok: "Got it", act: this.look("learn", "#help/read", "How to read them")},
    ];
  }

  // the tasks the checklist counts: not dismissed; open ones not snoozed
  shown() {
    const later = this.read(this.later), hidden = this.read(this.hidden), td = today() || "";
    return this.all().filter((t) => t.required || (!hidden[t.key] && !(later[t.key] && later[t.key] > td && !t.done)));
  }

  snooze(key, days) {
    const later = this.read(this.later), d = new Date(); d.setDate(d.getDate() + days);
    later[key] = d.toISOString().slice(0, 10);
    this.later.set(JSON.stringify(later));
    this.stopChecking(key);
  }

  dismiss(key) {
    const hidden = this.read(this.hidden); hidden[key] = true;
    this.hidden.set(JSON.stringify(hidden));
    this.stopChecking(key);
  }

  // you looked and it's right: the task is done, its bar goes, the checklist opens on the next one
  markChecked(key) {
    const ok = this.read(this.checked); ok[key] = true;
    this.checked.set(JSON.stringify(ok));
    this.stopChecking(key);
    this.expanded = "";
  }

  startChecking(key) { this.checking.set(key); this.expanded = key; }

  stopChecking(key) { if (!key || this.checking.value === key) this.checking.set(""); }

  // the task being checked, while it's shown and not done
  current() { return this.shown().find((t) => t.key === this.checking.value && !t.done) || null; }

  // the bar at the bottom while you check a task's page: what to look at, its ok button, back to the checklist
  bar() {
    const t = this.current();
    if (!t) return "";
    return `<div class="${CHECK_BAR}" role="region" aria-label="Setup: ${esc(t.title)}"><b>${esc(t.title)}</b>
      <span class="text-ink2">${t.look}</span>
      <span class="flex flex-wrap gap-1.5"><button class="btn btn-sm btn-primary" type="button" data-ok="${t.key}">${esc(t.ok)}</button>
      <button class="btn btn-sm btn-ghost" type="button" data-setup-back>Checklist</button>
      <button class="btn btn-sm btn-ghost btn-circle" type="button" data-stop-check aria-label="Close">✕</button></span></div>`;
  }

  // one task: its round mark and title; its text and buttons when it's the one open
  task(t, i, open, first) {
    const title = t.done ? `<b class="font-medium text-muted line-through">${esc(t.title)}</b>`
      : open ? `<b>${esc(t.title)}</b>` : `<button class="${TITLE_BTN}" type="button" data-expand="${t.key}">${esc(t.title)}</button>`;
    const tag = t.done ? "" : t.required ? `<span class="${TAG} bg-warn-bg text-warn">needed</span>`
      : t.optional ? `<span class="${TAG} bg-surface2 text-muted">optional</span>` : "";
    const act = t === first ? t.act.replace('class="btn btn-sm"', 'class="btn btn-sm btn-primary"') : t.act;
    const body = t.done || !open ? "" : `<p class="mt-0.75 mb-1.75 text-sm text-ink2">${t.text}</p><div class="flex flex-wrap gap-1.5">${act}
      ${t.ok ? `<button class="btn btn-sm" type="button" data-ok="${t.key}">${esc(t.ok)}</button>` : ""}
      ${t.required ? "" : `<button class="btn btn-sm btn-ghost" data-later="${t.key}">Later</button><button class="btn btn-sm btn-ghost" data-hide="${t.key}">Don't show</button>`}</div>`;
    return `<div class="${TASK}${i ? " " + TASK_LINE : ""}"><span class="mt-px grid size-5 place-items-center rounded-full border-2 text-xs ${CHK[t.done ? "done" : "open"]}">${t.done ? "✓" : ""}</span><div>
      ${title}${tag}${body}</div></div>`;
  }

  // the checklist by stage, each with its count; one task open at a time
  popover() {
    const T = this.shown(), first = T.find((t) => !t.done);
    const open = T.find((t) => t.key === this.expanded && !t.done) || first;
    const stages = STAGES.map(([id, name]) => [name, T.filter((t) => t.stage === id)]).filter(([, ts]) => ts.length);
    return `<div class="${POP}" role="dialog" aria-label="Setup"><h4 class="${POP_HEAD}">Finish setting up</h4>
      ${stages.map(([name, ts]) => `<h5 class="${STAGE_HEAD}">${name}<span class="font-normal normal-case tracking-normal">${ts.filter((t) => t.done).length}/${ts.length}</span></h5>
      <div class="flex flex-col">${ts.map((t, i) => this.task(t, i, t === open, first)).join("")}</div>`).join("")}</div>`;
  }
}
export const setupTasks = new SetupTasks();

class StatusBar {
  open = null;                 // "sync" | "setup" | null
  key = "";
  drop = new Dropdown("#statusbar");

  ring(done, total) {
    const c = 2 * Math.PI * 9, f = total ? c * done / total : 0;
    return `<svg class="setupring" viewBox="0 0 24 24" aria-hidden="true"><circle class="bgc" cx="12" cy="12" r="9"/>${done ? `<circle class="fgc" cx="12" cy="12" r="9" stroke-dasharray="${f.toFixed(1)} ${c.toFixed(1)}"/>` : ""}</svg>`;
  }

  render() {
    const box = $("#statusbar");
    if (!box || !S) return;
    const lv = syncStatus.level(), tip = syncStatus.tip(lv);
    const T = setupTasks.shown(), done = T.filter((t) => t.done).length, showSetup = done < T.length;
    if (this.open === "setup" && !showSetup) this.open = null;
    this.drop.set(!!this.open);
    box.innerHTML = `${showSetup ? `<button class="${PILL}" id="setupbtn" type="button" aria-haspopup="dialog" aria-expanded="${this.open === "setup"}"
        title="Setup: ${done} of ${T.length} done">${this.ring(done, T.length)}<span class="lbl">Setup</span><span class="max-md:text-xs max-sm:hidden">${done}/${T.length}</span></button>` : ""}
      <span class="tooltip tooltip-bottom tooltip-end inline-flex">
        <button class="btn btn-sm btn-ghost btn-circle syncicon s-${lv}" id="syncicon" type="button" aria-haspopup="dialog" aria-expanded="${this.open === "sync"}"
          aria-label="Sync status: ${esc(tip)}">${syncIcon(lv)}<i class="dot"></i></button>
        ${this.open === "sync" ? "" : `<span class="${TIP}" role="tooltip">${esc(tip)}</span>`}</span>
      ${this.open === "sync" ? syncStatus.popover() : this.open === "setup" ? setupTasks.popover() : ""}`;
    this.key = this.stateKey();
    this.wirePanel(box);
    const bar = $("#setupcheck");
    if (bar) { bar.innerHTML = setupTasks.bar(); this.wireSetup(bar); }
  }

  stateKey() { const J = jobs.JOB || {}; return [J.running, J.ok, J.t].join("|"); }

  // from the job poll: redraw only when the job state changed (not every 0.3 s)
  refresh() { if (this.stateKey() !== this.key) this.render(); }

  toggle(which) { this.open = this.open === which ? null : which; this.render(); }

  wirePanel(box) {
    $("#syncicon", box)?.addEventListener("click", () => this.toggle("sync"));
    $("#setupbtn", box)?.addEventListener("click", () => this.toggle("setup"));
    sourceChoice.wire(box);
    box.querySelectorAll("[data-st]").forEach((b) => b.addEventListener("click", () => {
      api.action({action: b.dataset.st}, b.dataset.st === "garmin_sync" ? `Checking ${syncStatus.source() || "Garmin"}…` : "Syncing…");
    }));
    box.querySelectorAll("[data-later]").forEach((b) => b.addEventListener("click", () => { setupTasks.snooze(b.dataset.later, 7); this.render(); }));
    box.querySelectorAll("[data-hide]").forEach((b) => b.addEventListener("click", () => { setupTasks.dismiss(b.dataset.hide); this.render(); }));
    box.querySelectorAll("[data-expand]").forEach((b) => b.addEventListener("click", () => { setupTasks.expanded = b.dataset.expand; this.render(); }));
    box.querySelectorAll("[data-look]").forEach((a) => a.addEventListener("click", () => setupTasks.startChecking(a.dataset.look)));
    this.wireSetup(box);
    $("#setupzip", box)?.addEventListener("change", (e) => { if (e.target.files[0]) { exportDrop.uploadExport(e.target.files[0]); this.toggle(null); } });
    box.querySelectorAll(".stpop a[href^='#']").forEach((a) => a.addEventListener("click", () => { this.open = null; setTimeout(() => this.render()); }));
  }

  // a setup task's ok button (in the checklist or the bar at the bottom), and the bar's Checklist and close
  wireSetup(root) {
    root.querySelectorAll("[data-ok]").forEach((b) => b.addEventListener("click", () => {
      const fromBar = !b.closest(".stpop");
      setupTasks.markChecked(b.dataset.ok);
      if (fromBar) this.open = "setup";      // on to the next task
      this.render();
    }));
    $("[data-setup-back]", root)?.addEventListener("click", () => { this.open = "setup"; this.render(); });
    $("[data-stop-check]", root)?.addEventListener("click", () => { setupTasks.stopChecking(); this.render(); });
  }

  wire() {
    window.addEventListener("hashchange", () => { if (this.open) { this.open = null; this.render(); } });   // a new page
    document.addEventListener("click", (e) => {
      if (this.open && !e.composedPath().some((n) => n.id === "statusbar" || n.id === "setupcheck")) { this.open = null; this.render(); }
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && this.open) { const w = this.open; this.open = null; this.render(); $(w === "sync" ? "#syncicon" : "#setupbtn")?.focus(); }
    });
  }
}
export const statusBar = new StatusBar();
