// Sync (#sync): what came in and went out, per kind of data, and the last update's log (SyncPage). The top bar's
// sync icon links here.
import {Page} from "./page.js";
import {jobs, S} from "../api.js";
import {$, esc, fmt, LOCAL} from "../util.js";
import {niceDate} from "../widgets.js";
import {led, morningLabel, sourceChoice, syncStatus, whenLabel, wellnessAge, syncIcon} from "../status_bar.js";

const STATE = {ok: "Up to date", warn: "Behind", bad: "Problem", off: "Not connected", run: "Updating"};
// The page is styled with Tailwind utilities (styles/README.md): whole class names here, so the build finds them.
const ROW = "flex flex-wrap items-center gap-2.5";                      // a line of things, wrapping
// the table of what came in and went out: its column heads, its cells (the dates in theirs unbroken)
const HEAD = "px-3.5 py-2.5 text-xs font-semibold uppercase tracking-wider text-muted";
const CELL = "border-t border-grid px-3.5 py-2.5";
const DATE_CELL = "border-t border-grid px-3.5 py-2.5 whitespace-nowrap tabular-nums";

class SyncPage extends Page {
  rows() {
    const G = S.garmin_api || {}, ls = G.last_sync || {}, age = wellnessAge(), R = S.rides?.[0], H = S.import_guide || {};
    const I = S.intervals_icu || {}, inc = S.incyclist || {}, gh = S.google_health || {};
    const garmin = G.pull ? (I.pull ? "Garmin (Personal API), intervals.icu" : "Garmin (Personal API)")
      : I.pull ? "intervals.icu" : S.garmin_import ? "Garmin" : "Garmin (not connected)";
    const at = syncStatus.lastSyncs().map((l) => l.at).filter(Boolean).sort().at(-1), checked = at ? whenLabel(at) : "–";
    const L = (s, t) => `<span class="inline-flex items-baseline gap-1.75">${led(s, "-translate-y-px")}${esc(t)}</span>`;
    const out = [
      ["Sleep, HRV, resting HR, body battery", garmin, age == null ? "–" : `${morningLabel(S.today.wellness_date)} (${S.today.wellness_date})`, checked,
        age == null ? L("off", "No data yet") : ls.stopped ? L("bad", "Stopped: Garmin limits requests") : age === 0 ? L("ok", "Up to date")
          : L("warn", `${age} day${age > 1 ? "s" : ""} behind: your watch may not have synced to Garmin Connect yet`)],
      ["Rides (activities and FIT files)", garmin, R ? `${niceDate(R.date)}: ${R.name || "ride"}` : "–", checked,
        !R ? L("off", "No rides yet") : ls.retry?.length ? L("warn", `${ls.retry.length} day${ls.retry.length > 1 ? "s" : ""} to fetch again next update`) : L("ok", "Up to date")],
      ["Your whole history", "Garmin or Strava export (.zip)", H.first ? `rides from ${niceDate(H.first)}` : "–", "–",
        H.show ? L("warn", "Only recent rides: drop your export anywhere in the app") : L("ok", "Imported")],
    ];
    const P = I.last_pull || {};
    if (I.pull) out.push(["Rides and mornings in", "intervals.icu", P.total ? `${fmt(P.total)} activities` : "–", P.at ? whenLabel(P.at) : "–",
      !P.at ? L("warn", "Not brought in yet") : P.stopped ? L("bad", "Stopped early: the rest comes next update")
        : P.strava_only ? L("warn", `${fmt(P.strava_only)} from Strava not passed on: drop your Strava export`) : L("ok", "Up to date")]);
    out.push(["Planned sessions out", "intervals.icu", I.configured ? `next ${I.days || 14} days` : "–",
      I.last_push?.at ? whenLabel(I.last_push.at) : "–", I.configured ? (I.last_push?.at ? L("ok", `Sent ${fmt(I.last_push.sent || 0)}`) : L("warn", "Not sent yet")) : L("off", "Not connected")]);
    out.push(["Planned sessions out", "Incyclist", inc.entries ? `${inc.entries} sessions` : "–", inc.written ? whenLabel(inc.written) : "–",
      inc.sync ? (inc.written ? L("ok", "Written") : L("warn", "Not written yet")) : L("off", "Off")]);
    if (gh.client || gh.connected) out.push(["Sleep, HRV, resting HR", "Fitbit (Google Health)", "–", gh.last_sync?.at ? whenLabel(gh.last_sync.at) : "–",
      gh.connected ? L("ok", "Connected") : L("off", "Not connected")]);
    for (const c of syncStatus.peers()) out.push(["Everything", `Other computer: ${c.label || c.name}`, "–", c.last ? whenLabel(c.last) : "never", c.last ? L("ok", "Synced") : L("warn", "Not synced yet")]);
    return out;
  }

  html() {
    const G = S.garmin_api || {}, ls = G.last_sync || {}, lv = syncStatus.level();
    const last = ls.at ? `Last check ${esc(whenLabel(ls.at))}: ${fmt(ls.days || 0)} day${ls.days === 1 ? "" : "s"} and ${fmt(ls.activities || 0)} ride${ls.activities === 1 ? "" : "s"} updated${ls.calls ? ` (${ls.calls} requests)` : ""}.` : "";
    return `<h1>Sync</h1>
    <p class="sub">What goodpush has brought in from Garmin and the others, and what it sends out. Everything stays on this computer.</p>
    <div class="card syncsum"><div class="${ROW}"><span class="syncicon big s-${lv}">${syncIcon(lv)}</span>
      <div class="min-w-0 flex-[1_1_240px]"><b>${esc(syncStatus.tip(lv))}</b><div class="text-sm text-muted">${syncStatus.note()}${last ? `<br>${last}` : ""}</div></div>
      ${syncStatus.source() ? `<button class="btn btn-primary" data-act="garmin_sync"${lv === "run" ? " disabled" : ""}>Update now</button>` : '<a class="btn btn-primary" href="#settings/keys">Connect your data</a>'}
      ${syncStatus.peers().length && LOCAL ? '<button class="btn" data-act="peer_sync_all">Sync other computer</button>' : ""}</div>
      ${sourceChoice.shown() ? `<div class="mt-3">${sourceChoice.html()}</div>` : ""}</div>
    <div class="card my-3 overflow-x-auto p-0"><table class="table w-full min-w-170 border-collapse text-md">
      <thead><tr>${["Data", "From / to", "Newest", "Last checked", "State"].map((h) => `<th class="${HEAD}">${h}</th>`).join("")}</tr></thead>
      <tbody>${this.rows().map((r) => `<tr>${r.map((c, i) => `<td class="${i === 2 || i === 3 ? DATE_CELL : CELL}">${i < 4 ? esc(c) : c}</td>`).join("")}</tr>`).join("")}</tbody>
    </table></div>
    <p class="text-sm text-muted">Keys, automatic checks and the ride apps are set in Settings: <a href="#settings/keys">API keys</a>, <a href="#settings/garmin">Garmin connection</a>, <a href="#settings/icu">intervals.icu</a>, <a href="#settings/incyclist">Incyclist</a>.</p>
    <h2>Last update log</h2>
    ${(jobs.JOB?.log || []).length ? "" : '<p class="text-sm text-muted">Nothing has run since the app started.</p>'}
    ${jobs.jobLog()}`;
  }

  wire() { sourceChoice.wire($("#main") || document); }
}
export const syncPage = new SyncPage();
