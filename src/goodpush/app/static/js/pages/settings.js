// Settings: Garmin / Google Health, other computers, Incyclist, the goodpush.toml sections, Diagnostics (SettingsPage).
import {Page} from "./page.js";
import {api, jobs, S, toast} from "../api.js";
import {$, esc, fmt, LOCAL} from "../util.js";
import {hint, niceDate} from "../widgets.js";
import {router} from "../main.js";
import {DAYS, SAVE_LABEL, WIDE_KINDS} from "./plan.js";
import {markers} from "../markers.js";
import {el} from "../charts.js";
import {ask, Pref} from "../controls.js";
import {diagnostics} from "../diagnostics.js";
import {sourceChoice} from "../status_bar.js";

// what each goodpush.toml section holds, shown beside its title while it is closed
const SECTION_NOTE = {
  plan: "Hours, rest, key and long-ride days, how hard days are chosen",
  athlete: "Name, weight, heart rates, birth year",
  ftp: "Where your FTP comes from",
  load: "CTL / ATL and TSS without power",
  physio: "How often the model's ranges are refreshed",
  analysis: "Windows for progress and detection",
  ride: "The trainer overlay",
  ingest: "Reading ride files",
  paths: "Where your data lives",
};

const PEERS_TIP = "Pair your computers once; goodpush keeps rides, health data, plan and settings the same.\n" +
  "• Changes on both survive; the same thing changed on both: home wins\n" +
  "• Your own network only, encrypted, paired with a code\n" +
  "• Sign-ins stay on each computer, unless you share the Garmin / intervals.icu keys (encrypted)";

// bringing data in from intervals.icu, under its key
const ICU_PULL_NOTE = "For a rider whose watch and apps send everything to intervals.icu instead of Garmin: your rides " +
  "with their files, sleep, HRV, resting HR and weight. Rides intervals.icu got from Strava can't be passed on: " +
  "drop your Strava export (.zip) into the app for those. With Garmin connected too, Garmin's copy of a ride wins.";

// Settings > Phone on a phone (the computer shows the switch and the QR code instead: phoneLink)
const PHONE_HOW = "To connect another phone, open this section on the computer and scan its QR code.";

const BACKUP_TIP ="Everything of this athlete in one file, to keep or to take to a new computer.\n" +
  "• Rides, health data, plan, model fits and settings\n" +
  "• Sign-ins too when you give a passphrase (sealed with it)\n" +
  "• Restoring adds the athlete on that computer; pair your computers again afterwards\n" +
  "• Share: a cleaned copy to send someone looking into a problem";

// The page is styled with Tailwind utilities (styles/README.md): whole class names here, so the build finds them.
const ROW = "flex flex-wrap items-center gap-2.5";                      // a line of things, wrapping
const NOTE = "text-sm text-muted";                                       // a small grey line
const G2 = "grid items-start gap-3 md:grid-cols-2 *:mt-0";               // two columns, one on a phone
const G3 = "grid gap-3 md:grid-cols-3 *:mt-0";                           // three columns, one on a phone
// a group of sections' heading (Connections, Training and analysis, App and data)
const GROUP = "mt-7 mb-2 text-sm font-semibold uppercase tracking-wider text-muted";
// one collapsible section (a card), its title row and the card inside it (its own border and background dropped).
// Open, the title row gets a line under it and the chevron on its right turns from down to up.
const SECTION = "group mt-2 rounded-box border border-line bg-surface";
const SUMMARY = "relative flex min-h-13 cursor-pointer list-none flex-wrap items-center gap-x-3 gap-y-1 rounded-box py-3 " +
  "pr-11 pl-4 text-ink hover:bg-surface2/60 group-open:rounded-b-none group-open:border-b group-open:border-grid " +
  "[&::-webkit-details-marker]:hidden";
const CHEVRON = "after:absolute after:top-1/2 after:right-4.5 after:-mt-1.5 after:size-2 after:rotate-45 after:border-r-2 " +
  "after:border-b-2 after:border-muted after:transition-transform after:duration-150 group-open:after:-mt-0.5 " +
  "group-open:after:-rotate-135";
const SECTION_BODY = "*:rounded-none *:border-0 *:bg-transparent";
// numbered steps in a line (one under the other on a phone), and a step's number in its circle
const STEPS = "mt-2 grid grid-cols-[auto_1.6fr_auto] items-center gap-x-4 gap-y-2.5 *:flex *:items-center *:gap-2 " +
  "max-md:grid-cols-1";
const STEP_NUM = "inline-flex size-5.5 flex-none items-center justify-center rounded-full bg-surface2 text-xs font-bold";
const HOW = "ml-4.5 p-0 text-sm leading-[1.6]";                          // a numbered how-to list
const WEEK = "mt-1 grid grid-cols-7 gap-1.5";                            // a field for each day of the week
const MAINT_NOTE = "m-0 text-sm text-muted max-md:mb-2.5";               // Data and model: what a button does, beside it

class SettingsPage extends Page {
  restoreFile = "";            // a backup dropped on the app, waiting in the Restore form (offerRestore)

  html() {
    const G = S.garmin_api || {}, st = S.settings || {}, I = S.intervals_icu || {}, GH = S.google_health || {};
    const last = G.last_sync?.at ? G.last_sync.at.slice(0, 16).replace("T", " ") : null;
    const ls = G.last_sync || {};
    const garmin = G.configured ? `
      <div class="${ROW}">${markers.chipFor("done", "Connected")}<span class="${NOTE}">${last ? `last check ${esc(last)}: ${fmt(ls.days)} day(s), ${fmt(ls.activities)} activit${ls.activities === 1 ? "y" : "ies"}${ls.stopped ? " – " + esc(ls.stopped) : ""}` : "no check yet"}</span></div>
      <div class="${ROW} mt-3"><button class="btn btn-primary" data-act="garmin_sync">Update now</button></div>`
      : `<p class="${NOTE} m-0">Add your Garmin key under ${this.jump("keys", "API keys")}.</p>`;
    const peers = (S.peers?.computers || []).length, inc = S.incyclist || {};
    const lastRun = S.generated ? new Date(S.generated).toLocaleString(undefined, {weekday: "short", day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit"}) : "";
    const toml = (secs) => secs.map((sec) => this.settingsCard(sec)).join("");
    this.firstOpen = G.configured || I.pull ? [] : ["keys"];     // nothing set up yet: start at the keys
    return `
  <h1>Settings</h1>
  <div class="flex flex-wrap items-start justify-between gap-3">
    <p class="sub min-w-60 flex-1">Saved in <code>goodpush.toml</code> in ${esc(st.root || "your project folder")}; your API keys in your user folder.</p>
    <button class="btn btn-sm" id="setall" type="button">Expand all</button></div>

  <h2 class="${GROUP}">Connections</h2>
  ${this.section("keys", "API keys", `${this.state(G.configured, "Garmin ✓", "Garmin: not set")} ${this.state(I.configured, "intervals.icu ✓", "intervals.icu: not set")}`, this.keysCard())}
  ${this.section("garmin", "Garmin connection", G.configured ? (last ? `last check ${esc(last)}` : "Connected") : this.state(false, "", "Not connected"), `<div class="card">
    ${garmin}
    <div class="${ROW} mt-4">
      <label class="f max-w-60">Also check Garmin by itself every (hours; 24 = daily, 0 = off: only when you press Update now)
        <input class="input" type="number" id="autoh" min="0" max="48" step="1" value="${esc(st.auto_sync_hours ?? 0)}"></label>
      <button class="btn btn-sm self-end" id="saveauto">Save</button></div>
    <p class="${NOTE} mt-2 mb-0">Off by default. When on, it runs once the last update is that many hours old (24 = daily), only while <code>goodpush app</code> is open and not in its first 10 minutes. Pulls sleep, resting HR, HRV, stress, Body Battery, weight and new rides with their .fit files.</p>
    ${LOCAL ? `<details class="mt-3"><summary class="text-sm">Browser script (fallback; also gets Garmin's Training Readiness score)</summary>
      <div class="${STEPS}">
        <div><span class="${STEP_NUM}">1</span><button class="btn btn-sm" id="copysnip">Copy Garmin script</button></div>
        <div><span class="${STEP_NUM}">2</span><span class="text-sm">Open <a href="https://connect.garmin.com" target="_blank" rel="noopener">connect.garmin.com</a> → F12 → Console → paste → Enter</span></div>
        <div><span class="${STEP_NUM}">3</span><button class="btn btn-sm" data-act="garmin_import">Import latest download</button></div>
      </div>
      <textarea class="textarea snip" id="snip" hidden readonly></textarea>
      <p class="${NOTE}">Downloads folder: ${esc(st.downloads || "")}</p></details>` : ""}
    ${jobs.jobLog()}
  </div>`)}
  ${GH.client || GH.connected ? this.section("fitbit", "Fitbit (Google Health)", this.state(GH.connected, "Connected", "Not connected"), this.googleHealthCard()) : ""}
  ${this.section("icu", "intervals.icu", I.configured ? (I.last_push?.at ? `last sent ${esc(I.last_push.at.slice(0, 10))}` : "Nothing sent yet") : this.state(false, "", "No key yet"), this.icuCard())}
  ${this.section("incyclist", "Incyclist", !inc.found ? "Not found on this computer" : inc.sync ? "Writing your plan" : "Off", this.incyclistCard())}
  ${this.section("peers", `Other computers ${hint(PEERS_TIP)}`, peers ? `${peers} paired` : "None paired", this.peersCard())}
  ${this.section("phone", "Phone", "Open the app on your phone", `<div class="card text-sm" id="phonelink">${PHONE_HOW}</div>`)}

  <h2 class="${GROUP}">Training and analysis</h2>
  ${toml(["plan", "athlete", "ftp", "load", "physio", "analysis"])}

  <h2 class="${GROUP}">App and data</h2>
  ${toml(["ride", "updates", "ingest", "paths"])}
  ${LOCAL ? this.section("backup", `Backup and sharing ${hint(BACKUP_TIP)}`, "Everything in one file for another computer, or a cleaned copy to send", this.backupCard(st)) : ""}
  ${this.section("data", "Data and model", lastRun ? `last analysis ${esc(lastRun)}` : "Not analysed yet", `<div class="card">
    <div class="grid grid-cols-[max-content_1fr] items-center gap-x-4 gap-y-2.5 max-md:grid-cols-1 max-md:gap-1">
      <div><button class="btn w-full" data-act="rebuild">Rebuild everything</button></div>
      <p class="${MAINT_NOTE}">Re-read every ride file and re-analyse, then update the model's best fit as after any sync (the
        model isn't reset). Use it after importing a Strava or Garmin export.</p>
      <div><button class="btn w-full" id="physiofresh">Reset the model</button></div>
      <p class="${MAINT_NOTE}">Fit the physiological model again from its starting assumptions instead of the last fit, then
        update the analysis and plan (the same as <code>goodpush physio --fresh</code>). Use it after a model update or when
        its numbers look implausible. Takes a few minutes. It also clears the 5–95 % ranges until a sampling run on the
        <a href="#model">Model</a> page.</p>
      ${LOCAL ? `<div><button class="btn btn-error btn-outline w-full" id="startover">Start over</button></div>
      <p class="${MAINT_NOTE}">Delete everything worked out from your data (tables, model fits, reports) and work it all out
        again from your downloads and ride files, which stay, as do your settings. Optionally your plan and races go too.
        Takes a while; the model's 5–95 % ranges need a sampling run again.</p>` : ""}
    </div>
    <p class="${NOTE} mt-3 mb-0">Last analysis: ${lastRun ? esc(lastRun) : "never"}</p>
    ${(S.notes || []).length ? `<h3 class="mt-3.5 mb-1">Data notes</h3><ul class="${NOTE} m-0">${S.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>` : ""}
  </div>`)}
  ${this.section("diagnostics", "Diagnostics", `GoodPush ${esc(S.about?.version || "")} · versions, folders and logs`, diagnostics.card())}
  <p class="${NOTE} mt-4">GoodPush ${esc(S.about?.version || "")} (beta) · <a href="#help">Help &amp; feedback</a> · where the methods come from: <a href="#sources">Sources</a>.</p>`;
  }

  // Data > Start over (athletes.FolderReset, then a full rebuild): the box also clears the plan and races
  async startOver() {
    const plan = await ask.confirmCheck({title: "Start over from your raw data?", yes: "Start over", danger: true,
      text: "Everything worked out from your data goes: the tables, the model's fits and checks, the reports. Then it's all "
        + "worked out again from your downloads and ride files (they stay, as do your settings and sign-ins).\n\n"
        + "This takes a while. The model's 5–95 % ranges come back only after a sampling run on the Model page.",
      check: "Also clear my plan and races (interval levels, days away, races)"});
    if (plan === null) return;
    api.action({action: "athlete_start_over", plan}, "Starting over – working it all out again…");
  }

  // Phone: the switch and, while phones can connect, the QR code that opens the app there (app/phone.py). Only on the
  // computer: the link holds the access key. link: what the server just answered, else it's asked
  async phoneLink(link = null) {
    link ??= await fetch("/api/phone").then((r) => r.json()).catch(() => null);
    const card = $("#phonelink");
    if (!link || !card) return;
    card.innerHTML = `<label class="block text-sm"><input class="checkbox checkbox-xs checkbox-primary" type="checkbox"
        id="phoneallow" ${link.on || link.allowed ? "checked" : ""} ${link.fixed ? "disabled" : ""}> Allow my phone</label>
      <p class="${NOTE} mt-1 mb-0">${link.fixed ? "On until you quit: the app was started with <code>--lan</code>."
        : "Phones on the same network can open the app, only with this code's key. Your computer may ask once to let GoodPush "
          + "through its firewall: allow it on private networks. The connection isn't encrypted, so switch it off on Wi-Fi "
          + "you share with strangers. This computer only."}</p>
      ${link.error ? `<p class="mt-2 mb-0 text-warn">${esc(link.error)}</p>` : ""}
      ${link.on ? `<div class="mt-3.5 flex flex-wrap items-center gap-4">
        <div class="size-48 flex-none" role="img" aria-label="QR code that opens GoodPush on your phone">${link.svg}</div>
        <div class="min-w-0 flex-1 basis-60"><p class="mt-0">Scan this with your phone's camera (same Wi-Fi). The phone remembers it
          for a year.</p>
          <p class="${NOTE}">Or open this link on it: <span class="break-all">${esc(link.url)}</span></p>
          <p class="${NOTE} mb-0">Keep both private: they open your training and health data.</p></div></div>` : ""}`;
    $("#phoneallow").addEventListener("change", async (e) => {
      e.stopPropagation();
      e.target.disabled = true;
      this.phoneLink(await api.query({action: "phone_access", on: e.target.checked}));
    });
  }

  // one collapsible section: its title, a one-line status that stays visible when closed, and the card
  section(id, title, status, body) {
    const open = SettingsPage.opened.value !== null ? SettingsPage.openSet().has(id) : this.firstOpen.includes(id);
    return `<details class="${SECTION}" id="set-${id}" data-sec-id="${id}"${open ? " open" : ""}>
    <summary class="${SUMMARY} ${CHEVRON}"><span class="flex items-center gap-1.5 text-base font-semibold">${title}</span>
      <span class="flex flex-wrap items-center gap-1.5 ${NOTE}">${status || ""}</span>
      <span class="rounded-full bg-warn-bg px-2 py-px text-sm font-semibold text-warn" data-dirty hidden>Unsaved changes</span></summary>
    <div class="${SECTION_BODY}" data-body>${body}</div></details>`;
  }

  state(ok, yes, no) { return markers.chipFor(ok ? "done" : "amber", ok ? yes : no); }

  jump(id, text) { return `<a href="#settings/${id}">${esc(text)}</a>`; }

  // scroll to an open section, or to its setting `key` (centred, focused and briefly lit) when it has one, or to
  // a block marked data-jump="key" (the API keys' Garmin / intervals.icu, from the setup checklist)
  jumpTo(section, key) {
    const k = key && CSS.escape(key);
    const field = k && section.querySelector(`.setting[data-key="${k}"], [data-jump="${k}"]`);
    if (!field) { section.scrollIntoView({block: "start"}); return; }
    field.scrollIntoView({block: "center"});
    field.querySelector("input, select")?.focus({preventScroll: true});
    field.classList.add("lit");
    setTimeout(() => field.classList.remove("lit"), 1600);
  }

  static opened = new Pref("settings.open", null);    // the sections you left open (comma-separated ids)

  static openSet() { return new Set((SettingsPage.opened.value || "").split(",").filter(Boolean)); }

  rememberOpen() {
    SettingsPage.opened.set([...document.querySelectorAll("details[data-sec-id][open]")].map((d) => d.dataset.secId).join(","));
  }

  // back up this athlete into one .zip in Downloads, or restore one made elsewhere (backup.Backup / Restore)
  backupCard(st) {
    return `<div class="card">
    <h3 class="mt-0 mb-1">Back up</h3>
    <p class="${NOTE} mt-0 mb-2">Rides, health data, plan, model fits and settings in one .zip in
      ${esc(st.downloads || "your Downloads folder")}. A passphrase seals your sign-ins in it as well; without one, you
      connect Garmin and the others again on the new computer.</p>
    <div class="${ROW}">
      <label class="f">Passphrase (optional) <input class="input" type="password" id="bkpass" autocomplete="new-password"></label>
      <label class="f">Again <input class="input" type="password" id="bkpass2" autocomplete="new-password"></label>
      <button class="btn btn-sm self-end" id="bkgo" type="button">Back up</button></div>
    <h3 class="mt-4.5 mb-1">Restore</h3>
    <p class="${NOTE} mt-0 mb-2">A backup made on another computer: its athlete is added here, with
      their sign-ins, and the app switches to them.</p>
    <div class="${ROW}">
      <label class="f flex-2">Backup file (its whole path, or drop it on the app) <input class="input" type="text" id="rsfile" spellcheck="false" value="${esc(this.restoreFile)}"></label>
      <label class="f">Its passphrase <input class="input" type="password" id="rspass" autocomplete="off"></label></div>
    <div class="${ROW}">
      <label class="f">Name here (optional) <input class="input" type="text" id="rsname" spellcheck="false"></label>
      <label class="f flex-2">Folder (optional: a new or empty one) <input class="input" type="text" id="rsfolder" spellcheck="false"></label>
      <button class="btn btn-sm self-end" id="rsgo" type="button">Restore</button></div>
    <h3 class="mt-4.5 mb-1">Send to someone</h3>
    <p class="${NOTE} mt-0 mb-2">A cleaned copy of your analysed data in one .zip in
      ${esc(st.downloads || "your Downloads folder")}, for someone looking into a problem with your numbers. Ride names,
      notes, gear, your name, ride ids, where you live and your sign-ins are taken out, and no ride files go in. Dates and
      your power and heart-rate data stay in: send it only to someone you trust with them.</p>
    <div class="${ROW}"><button class="btn btn-sm" id="shgo" type="button">Share</button></div>
    <p class="${NOTE} mt-2 mb-0">Progress shows at the top; the log is on the <a href="#sync">Sync</a> page.</p>
  </div>`;
  }

  async backup() {
    const a = $("#bkpass").value;
    if (a !== $("#bkpass2").value) { toast.show("The two passphrases differ"); return; }
    if (await api.action({action: "athlete_backup", passphrase: a}, "Backing up…")) $("#bkpass").value = $("#bkpass2").value = "";
  }

  share() { api.action({action: "athlete_share"}, "Packing a copy to share…"); }

  async restore() {
    const file = $("#rsfile").value.trim();
    if (!file) { toast.show("Give the backup file's path"); return; }
    if (await api.action({action: "athlete_restore", file, passphrase: $("#rspass").value, name: $("#rsname").value.trim(),
      folder: $("#rsfolder").value.trim()}, "Restoring…")) { $("#rspass").value = ""; this.restoreFile = ""; }
  }

  // a backup dropped on the app (ExportDrop): its copy here in the Restore form, the section open
  offerRestore(file) {
    this.restoreFile = file;
    const box = $("#rsfile");
    if (box) {
      box.value = file;
      $("#set-backup").open = true;
      $("#set-backup").scrollIntoView({block: "start"});
    } else location.hash = "#settings/backup";
    toast.show("A GoodPush backup: give its passphrase, then Restore");
  }

  peersCard() {
    const P = S.peers || {};
    const when = (t) => t ? esc(t.replace("T", " ")) : "not yet";
    // what you call it here, its own computer name under it once renamed
    const named = (x) => `<b>${esc(x.label || x.name)}</b>${x.label && x.label !== x.name ? `<div class="${NOTE}">${esc(x.name)}</div>` : ""}`;
    const rename = (x) => `<button class="btn btn-sm" data-peer-rename="${esc(x.name)}" data-label="${esc(x.label || x.name)}">Rename</button>`;
    // one row per paired computer: send to it, get from it, or both ways (a pairing from before both-ways linking
    // only lets the other one start)
    const rows = (P.computers || []).map((c) => `<tr><td>${named(c)}${c.home ? ` <span class="${NOTE}">home</span>` : ""}</td>
      <td class="${NOTE}">${esc(c.address || "")}</td>
      <td class="text-sm">${c.can_start ? `Last sync ${when(c.last)}${c.result && c.result !== "ok" ? `<div class="${NOTE}">${esc(c.result)}</div>` : ""}`
          : "Syncs with this one; pair again to start syncs from here too"}</td>
      <td>${LOCAL ? `${c.can_start ? `<button class="btn btn-sm" data-peer-sync="${esc(c.name)}" data-dir="send" title="Your rides and data from here to ${esc(c.label)}">Send to</button>
        <button class="btn btn-sm" data-peer-sync="${esc(c.name)}" data-dir="get" title="Its rides, data and analysis to here">Get from</button>
        <button class="btn btn-sm" data-peer-sync="${esc(c.name)}" data-dir="both">Both ways</button>
        <button class="btn btn-sm" data-peer-address="${esc(c.name)}" data-address="${esc(c.address || "")}">Address</button> ` : ""}${rename(c)}
        <button class="btn btn-sm" data-peer-forget="${esc(c.name)}">Forget</button>` : ""}</td></tr>`).join("");
    const joined = (P.computers || []).some((c) => c.can_start), devices = (P.computers || []).some((c) => c.lets_in);
    const home = P.home_here
      ? (P.home ? "This computer is the home machine: it downloads from Garmin and does the analysis; the others get the results from it." : "")
      : `The home machine is <b>${esc(P.home_label || P.home)}</b>: it downloads from Garmin and does the analysis; this one gets the results from it.
       ${LOCAL ? `<button class="btn btn-sm" data-peer-home="${esc(P.name)}">Make this one home</button>` : ""}`;
    const code = P.code ? `<div class="adj">On the other computer: Settings → Other computers → Join, and enter<br>
      address <b>${(P.addresses || []).map(esc).join("</b> or <b>")}</b><br>
      code <b class="text-lg tracking-widest">${esc(P.code)}</b> <span class="${NOTE}">(until ${esc(P.until)})</span><br>
      <span class="text-sm">This computer then asks you to allow it.</span></div>` : "";
    return `<div class="card">
    ${home ? `<p class="m-0 text-sm">${home}</p>` : ""}
    ${P.error ? `<div class="adj">${esc(P.error)}</div>` : ""}
    ${router.peerAsk("adj")}
    ${rows ? `<div class="tw mt-2.5"><table class="table"><tbody>${rows}</tbody></table></div>
      <p class="${NOTE} mt-1.5 mb-0">Send / Get move rides, health data and the analysis one way; your plan,
        settings and other choices always merge both ways (nothing of yours is lost).</p>` : ""}
    ${joined ? `<p class="${NOTE} mt-2.5 mb-0">Syncs only when you press <b>Sync</b> at the top, never by itself.</p>` : ""}
    ${devices && LOCAL ? `<label class="mt-2.5 block text-sm"><input class="checkbox checkbox-xs checkbox-primary" type="checkbox" id="peerserve" ${P.serve ? "checked" : ""}>
      Let the computers paired with this one sync with it</label>
      <p class="${NOTE} mt-1 mb-0">${P.listening ? `Listening on ${esc((P.addresses || [])[0] || "")} – your home network and Tailscale only, never the open internet.`
          : "Not listening: the paired computers can't reach this one."}</p>` : ""}
    ${rows && LOCAL ? `<label class="mt-2.5 block text-sm"><input class="checkbox checkbox-xs checkbox-primary" type="checkbox" id="peershare" ${P.share_sign_ins ? "checked" : ""}>
      Give the paired computers this computer's Garmin and intervals.icu keys</label>
      <p class="${NOTE} mt-1 mb-0">Then they can download from Garmin and send the plan to intervals.icu themselves while the home computer is off.
        Handed over encrypted at each sync, kept with their other sign-ins, never in your synced folder. This computer only.</p>` : ""}
    ${LOCAL ? `<div class="${G2} mt-3.5">
      <div><h3>Pair a computer with this one</h3>
        <p class="${NOTE} mt-0 mb-2">Best on the computer that's on most: the others sync with it.</p>
        <button class="btn btn-primary" id="peerpair">Show a code</button>${code}</div>
      <div><h3>Join another computer</h3>
        <label class="f">Address it shows<input class="input" type="text" id="peeraddr" placeholder="192.168.1.20:8865" autocomplete="off"></label>
        <label class="f">Code<input class="input" type="text" id="peercode" placeholder="ABCDE-FGHJK" autocomplete="off"></label>
        <button class="btn btn-primary mt-2" id="peerjoin">Join</button></div></div>
      <p class="${NOTE} mt-3 mb-0">The home computer passes on whatever it gets (from another computer or from Garmin) to the others it can reach; the others sync when you press Sync, after each ride, and every 2 hours (change it there).
        Windows may ask to let goodpush through its firewall: allow it on private networks.</p>`
      : `<p class="${NOTE} m-0">Pair computers from the app on each computer.</p>`}
  </div>`;
  }

  incyclistCard() {
    const I = S.incyclist || {};
    const custom = I.folder !== I.default_folder;
    const chip = !I.found ? markers.chipFor("missed", "Incyclist not found") : I.sync ? markers.chipFor("done", "Writing your plan") : markers.chipFor("amber", "Off");
    const days = I.days || [];
    const now = I.entries ? `${fmt(I.entries)} goodpush workouts in its calendar (${esc(niceDate(days[0], {day: "numeric", month: "short"}))} – ${esc(niceDate(days[days.length - 1], {day: "numeric", month: "short"}))})${I.written ? `, file written ${esc(I.written.slice(0, 16).replace("T", " "))}` : ""}.` : "No goodpush workouts in its calendar yet.";
    return `<div class="card">
    <div class="${ROW}">${chip}<span class="${NOTE}">${esc(I.calendar || "")}</span></div>
    <p class="mt-2.5 mb-0 text-sm">After every plan update goodpush writes your sessions into Incyclist's own workout calendar on this PC
      (no account, nothing online). They show up in Incyclist under <i>Workouts → Scheduled Workouts</i> for this week and the next 7 days.</p>
    <p class="${NOTE} mt-1.5 mb-0">${now}</p>
    ${I.running ? `<div class="adj">Incyclist is open: it reads its calendar when it starts, so restart it to see changes.</div>` : ""}
    ${LOCAL ? `
    <div class="${G2} mt-3.5">
      <label class="f">Incyclist data folder (empty = the usual place)
        <input class="input" type="text" id="incfolder" value="${esc(custom ? I.folder : "")}" placeholder="${esc(I.default_folder || "")}" spellcheck="false"></label>
      <label class="f min-h-10 flex-row items-center gap-2 self-end">
        <input type="checkbox" id="incsync" ${I.sync ? "checked" : ""} class="checkbox checkbox-xs checkbox-primary"> Write my plan into Incyclist</label>
    </div>
    <div class="${ROW} mt-3">
      <button class="btn btn-primary" id="saveinc">Save</button>
      ${I.sync ? '<button class="btn" data-act="incyclist_sync">Send plan now</button>' : ""}</div>` :
      `<p class="${NOTE} mt-2.5 mb-0">Change these on the PC running goodpush.</p>`}
    <ul class="reasons mt-3 text-sm">
      <li>Targets are % of FTP: set your FTP in Incyclist too (${fmt(S.plan?.ftp)} W here).</li>
      <li>Only goodpush's own entries are replaced; past days of the last two weeks stay.</li>
      <li>If you connect an online calendar for workout downloads inside Incyclist, its sync replaces this list.</li>
      <li>The same workouts are also in <code>reports/plan/workouts</code> as .zwo files to import by hand.</li></ul>
  </div>`;
  }

  icuCard() {
    const I = S.intervals_icu || {}, lp = I.last_push || {}, pl = I.last_pull || {};
    const sent = lp.at ? `Last sent ${esc(lp.at.slice(0, 16).replace("T", " "))}: ${fmt(lp.sent)} workout(s)${lp.deleted ? `, ${fmt(lp.deleted)} removed` : ""}.` : "Nothing sent yet.";
    const body = I.configured ? `
    <div class="${ROW}"><button class="btn btn-primary" data-act="icu_push">Send plan now</button><span class="${NOTE}">${esc(sent)}</span></div>`
      : `<p class="${NOTE} m-0">Add your intervals.icu key under ${this.jump("keys", "API keys")}.</p>`;
    const pulled = !I.pull ? "" : `<div class="${ROW} mt-3"><button class="btn" data-act="garmin_sync">Update now</button>
      <span class="${NOTE}">${pl.at ? `Rides and mornings: last update ${esc(pl.at.slice(0, 16).replace("T", " "))}, ${fmt(pl.total)} activities${pl.strava_only ? `; ${fmt(pl.strava_only)} from Strava not passed on` : ""}${pl.stopped ? ` – ${esc(pl.stopped)}` : ""}` : "Rides and mornings: not brought in yet"}</span></div>
    <div class="${ROW} mt-3">
      <label class="f max-w-65">Also check intervals.icu by itself every (hours; 24 = daily, 0 = off)
        <input class="input" type="number" id="icuautoh" min="0" max="48" step="1" value="${esc(S.settings?.auto_sync_hours ?? 0)}"></label>
      <button class="btn btn-sm self-end" id="icusaveauto">Save</button></div>
    <p class="${NOTE} mt-2 mb-0">New rides and each morning's sleep, HRV and resting HR, once the last update is that old, while the app is open.
      The same setting checks Garmin when that is connected too.</p>`;
    return `<div class="card">
    ${body}${pulled}
    <p class="mt-3 mb-0 text-sm">This is how your workouts get to your watch, bike computer and training apps: goodpush sends the next
      ${fmt(I.days || 14)} days of your plan to your intervals.icu calendar, and intervals.icu passes them on.</p>
    <ol class="${HOW} mt-2 mb-0">
      <li>Make a free account at <a href="https://intervals.icu" target="_blank" rel="noopener">intervals.icu</a> and add its API key under ${this.jump("keys", "API keys")}.</li>
      <li>In intervals.icu → <a href="https://intervals.icu/settings" target="_blank" rel="noopener">Settings</a> → <i>Connections</i>, connect your
        Garmin, Wahoo, Zwift or MyWhoosh account and switch on sending planned workouts to it.</li>
      <li>Press <b>Send plan now</b> here, and again after the plan changes.</li></ol>
    <ul class="reasons mt-2 text-sm">
      <li>Sending again updates goodpush's workouts there; ones the plan dropped are removed.</li>
      <li>Past days and workouts you made in intervals.icu yourself are left alone.</li>
      <li>MyWhoosh: connect it in intervals.icu; it takes the next 7 days (ramps ride as a steady average, no cadence targets).</li>
      <li>Targets are % of FTP: keep your FTP in intervals.icu at ${fmt(S.plan?.ftp)} W too.</li></ul>
    <p class="${NOTE} mt-2 mb-0">intervals.icu is free to use and is paid for by the riders who support it. If it gets your plan to
      your watch, please consider <a href="https://intervals.icu" target="_blank" rel="noopener">becoming a supporter</a>.</p>
  </div>`;
  }

  googleHealthCard() {
    const G = S.google_health || {}, ls = G.last_sync || {};
    const body = G.connected ? `
    <div class="${ROW}">${markers.chipFor("done", "Connected")}<span class="${NOTE}">${ls.at ? `last update ${esc(ls.at.slice(0, 16).replace("T", " "))}: ${fmt(ls.new)} new data point(s)` : "first update running"}</span></div>
    <div class="${ROW} mt-3"><button class="btn btn-primary" data-act="gh_sync">Update now</button>
      ${LOCAL ? '<button class="btn" id="ghforget">Disconnect</button>' : ""}</div>`
      : LOCAL ? `
    <ol class="${HOW} mt-0 mb-2.5">
      <li>In the <b>Google Health</b> app, sign in with a personal Google account (move the Fitbit account to it when asked).</li>
      <li>At <a href="https://console.cloud.google.com" target="_blank" rel="noopener">console.cloud.google.com</a> (free): create a project and enable the <b>Google Health API</b>.
        Set up the OAuth consent screen (External, add yourself as a test user), then <b>Publish app</b> – left in Testing, Google signs you out every 7 days; under 100 users it needs no review.
        Then Credentials → <b>OAuth client ID</b>, type <b>Desktop app</b>.</li>
      <li>Paste its ID and secret here and connect. They stay on this PC, in goodpush's own folder (not the project).</li></ol>
    <div class="${ROW}"><input id="ghid" class="input min-w-55 flex-2" placeholder="Client ID (…apps.googleusercontent.com)" autocomplete="off" spellcheck="false">
      <input type="password" id="ghsecret" class="input min-w-35 flex-1" placeholder="Client secret" autocomplete="off" spellcheck="false">
      <button class="btn btn-primary" id="ghconnect">Connect</button></div>
    ${G.client ? `<p class="${NOTE} mt-2 mb-0">A client is saved: <a href="/oauth/google/start">connect with it</a>.</p>` : ""}`
      : `<p class="${NOTE} m-0">Connect from the app on your PC.</p>`;
    return `<div class="card">${body}
    <p class="${NOTE} mt-2.5 mb-0">For a Fitbit (the Fitbit API itself shuts down on 2 Nov 2026). Sleep and stages, resting HR, HRV,
      breathing rate, SpO2 and skin temperature, updated with the Garmin check. Where Garmin has a value it wins; Fitbit fills the gaps
      and adds deep-sleep HRV, SpO2 and skin temperature.</p></div>`;
  }

  keysCard() {
    const G = S.garmin_api || {}, I = S.intervals_icu || {};
    const saved = (k) => `${markers.chipFor("done", "Saved")}<span class="${NOTE}">${esc((k.saved || "").slice(0, 10))}</span>`;
    const missing = markers.chipFor("amber", "Not set");
    if (!LOCAL) return `<div class="card"><p class="${NOTE} m-0">Garmin ${G.configured ? "✓" : "–"} · intervals.icu ${I.configured ? "✓" : "–"}.
      Add or change keys from the app on your PC (they never travel over Wi-Fi).</p>
      ${sourceChoice.shown() ? `<div class="mt-3">${sourceChoice.html()}</div>` : ""}</div>`;
    // both keys: where Update now brings your data in from (sourceChoice); intervals.icu's key only: its switch
    const pull = sourceChoice.shown() ? `<div class="mt-2">${sourceChoice.html()}</div>`
      : `<label class="mt-2 block text-sm"><input class="checkbox checkbox-xs checkbox-primary" type="checkbox" id="icupullon" ${I.pull ? "checked" : ""}>
        Also bring in my rides, sleep and HRV from intervals.icu</label>`;
    return `<div class="card">
    <p class="${NOTE} mt-0 mb-3">Stored only on this PC, in goodpush's own folder, never in the project or sent to other computers.</p>
    <div data-jump="garmin"><h3 class="mt-0 mb-1.5">Garmin Personal API</h3>
    <div class="${ROW}">${G.configured ? `${saved(G)}<span class="${NOTE}">· Garmin emails you before it expires</span>` : missing}</div>
    ${G.configured ? `<div class="${ROW} mt-2"><button class="btn btn-sm" id="testkey">Test key</button><button class="btn btn-sm" id="forgetkey">Remove key</button></div>
      <details class="mt-2"><summary class="text-sm">Replace the key</summary>${this.keyInput("Save new key")}</details>` : `
      <ol class="${HOW} mt-2 mb-2.5">
        <li>Open <a href="https://connect.garmin.com/app/settings/personalApiToken" target="_blank" rel="noopener">Garmin Connect → Settings → Personal API Key</a> (signed in).</li>
        <li>Create a key (pick 365 days) and copy it – Garmin shows it only once.</li>
        <li>Paste it below.</li></ol>
      ${this.keyInput("Save &amp; update")}`}</div>
    <div data-jump="icu"><h3 class="mt-4.5 mb-1.5">intervals.icu</h3>
    <div class="${ROW}">${I.configured ? saved(I) : missing}</div>
    ${I.configured ? `${pull}
      <div class="${ROW} mt-2"><button class="btn btn-sm" id="icuforget">Remove key</button></div>
      <details class="mt-2"><summary class="text-sm">Replace the key</summary>${this.icuKeyInput(false)}</details>` : `
      <ol class="${HOW} mt-2 mb-2.5">
        <li>Open <a href="https://intervals.icu/settings" target="_blank" rel="noopener">intervals.icu → Settings</a> (signed in), scroll to <i>Developer Settings</i>.</li>
        <li>Click <i>API key</i>, even if it says (none), then generate the key and copy it.</li>
        <li>Paste it below.</li></ol>
      ${this.icuKeyInput(!G.configured)}`}
    <p class="${NOTE} mt-2 mb-0">${ICU_PULL_NOTE}</p></div>
  </div>`;
  }

  // the key's field; `pull` (no key yet): the box "my data is there" starts ticked (no Garmin key either)
  icuKeyInput(pull) {
    return `<div class="${ROW}"><input type="password" id="icukey" class="input min-w-50 flex-1" placeholder="intervals.icu API key" autocomplete="off" spellcheck="false">
    <button class="btn btn-primary" id="icusave">Save key</button></div>
    ${S.intervals_icu?.configured ? "" : `<label class="mt-2 block text-sm"><input class="checkbox checkbox-xs checkbox-primary" type="checkbox" id="icupull" ${pull ? "checked" : ""}>
      My rides, sleep and HRV are in intervals.icu: bring them in (my whole history, the first time)</label>`}`;
  }

  keyInput(label) {
    return `<div class="${ROW}"><input type="password" id="gkey" class="input min-w-50 flex-1" placeholder="Garmin Personal API key" autocomplete="off" spellcheck="false">
    <button class="btn btn-primary" id="savekey">${label}</button></div>`;
  }

  settingsCard(sec) {
    const spec = S.settings?.schema?.[sec]; if (!spec) return "";
    const vals = S.settings.values?.[sec] || {};
    return this.section(sec, esc(spec.title), esc(SECTION_NOTE[sec] || ""), `<div class="card">
    <div class="${G3}">${spec.fields.map((f) => this.settingField(sec, f, vals[f.key])).join("")}</div>
    <div class="${ROW} mt-3.5"><button class="btn btn-primary" data-save="${sec}">${SAVE_LABEL[spec.then]}</button>
      ${spec.then === "nothing" ? `<span class="${NOTE}">Used from the next import / ride</span>` : ""}</div></div>`);
  }

  settingField(sec, f, v) {
    const attrs = `data-sec="${sec}" data-key="${f.key}" data-kind="${f.kind}"`;
    const help = f.help ? `<span class="${NOTE}">${esc(f.help)}</span>` : "";
    const num = (val, extra = "") => `<input class="input" type="number" min="${f.zero ? 0 : f.lo ?? ""}" max="${f.hi ?? ""}" step="${f.step ?? 1}" value="${esc(val ?? "")}" ${extra}>`;
    const wide = WIDE_KINDS.includes(f.kind);
    let input;
    if (f.kind === "bool") return `<div class="setting" ${attrs}><label><input class="checkbox checkbox-xs checkbox-primary" type="checkbox" ${v ? "checked" : ""}> ${esc(f.label)}</label>${help}</div>`;
    if (["int", "float"].includes(f.kind)) input = num(v);
    else if (f.kind === "choice" || f.kind === "day") {
      const opts = f.kind === "day" ? DAYS.map((d) => [d, d]) : f.choices;
      input = `<select class="select">${opts.map(([k, l]) => `<option value="${esc(k)}" ${k === v ? "selected" : ""}>${esc(l)}</option>`).join("")}</select>`;
    } else if (f.kind === "days") input = `<div class="flex flex-wrap gap-1" data-days>${DAYS.map((d) =>
      `<button type="button" data-d="${d}" class="btn min-w-10.5 px-2.5${(v || []).includes(d) ? " btn-primary" : ""}">${d[0].toUpperCase() + d.slice(1)}</button>`).join("")}</div>`;
    else if (f.kind === "week") input = `<div class="${WEEK}">${DAYS.map((d, i) =>
      `<label class="f">${d[0].toUpperCase() + d.slice(1)}${num((v || [])[i])}</label>`).join("")}</div>`;
    else if (f.kind === "numbers") input = `<div class="${WEEK}">${f.keys.map((k) =>
      `<label class="f">${esc(k)}${num((v || {})[k], `data-n="${k}"`)}</label>`).join("")}</div>`;
    else if (f.kind === "history") input = `<textarea class="textarea snip" rows="4">${esc(Object.entries(v || {}).map(([d, w]) => `${d} ${w}`).join("\n"))}</textarea>`;
    else if (f.kind === "lines") input = `<textarea class="textarea snip" rows="3">${esc((v || []).join("\n"))}</textarea>`;
    else if (f.kind === "events") input = `<textarea class="textarea snip" rows="4">${esc((v || []).map((e) =>
      [e.date, e.end || e.date, e.type, e.note || ""].join(", ")).join("\n"))}</textarea>`;
    else input = `<input class="input" type="text" value="${esc(v ?? "")}" ${f.hi ? `maxlength="${f.hi}"` : ""}>`;
    return wide ? `<div class="setting col-span-full" ${attrs}><span>${esc(f.label)}</span>${input}${help}</div>`
      : `<div class="setting" ${attrs}><label class="f">${esc(f.label)}${input}</label>${help}</div>`;
  }

  settingValues(sec) {          // what the card's inputs hold, in the shapes the server checks
    const out = {};
    document.querySelectorAll(`[data-sec="${sec}"]`).forEach((el) => {
      const kind = el.dataset.kind, inputs = [...el.querySelectorAll("input, select, textarea")];
      out[el.dataset.key] =
        kind === "bool" ? inputs[0].checked
        : kind === "days" ? [...el.querySelectorAll("button.btn-primary")].map((b) => b.dataset.d)
        : kind === "week" ? (inputs.every((x) => x.value === "") ? [] : inputs.map((x) => Number(x.value || 0)))
        : kind === "numbers" ? Object.fromEntries(inputs.map((x) => [x.dataset.n, Number(x.value || 0)]))
        : ["int", "float"].includes(kind) ? Number(inputs[0].value || 0)
        : inputs[0].value;
    });
    return out;
  }

  wire() {
    sourceChoice.wire($("#main"));
    const secs = [...document.querySelectorAll("details[data-sec-id]")];
    const allBtn = $("#setall");
    const label = () => { allBtn.textContent = secs.every((d) => d.open) ? "Collapse all" : "Expand all"; };
    secs.forEach((d) => d.addEventListener("toggle", () => { this.rememberOpen(); label(); }));
    allBtn.addEventListener("click", () => {
      const open = !secs.every((d) => d.open);
      secs.forEach((d) => { d.open = open; });
    });
    label();
    // an edit not saved yet shows on the section's title, so closing it doesn't hide it (Backup, Diagnostics
    // and Phone have nothing to save)
    secs.forEach((d) => {
      if (d.id === "set-backup" || d.id === "set-diagnostics" || d.id === "set-phone") return;
      const mark = () => { d.querySelector("[data-dirty]").hidden = false; };
      d.querySelector("[data-body]").addEventListener("input", mark);
      d.querySelectorAll("[data-days] button").forEach((b) => b.addEventListener("click", mark));
    });
    // #settings/<section>[/<setting>]: open that section and scroll to it, or to one of its settings, which gets
    // the focus (links from Today, Plan, the Calendar's "at your hours" and this page)
    const want = router.routeArg(), [secId, key] = want.split("/");
    const target = secId && $(`#set-${CSS.escape(secId)}`);
    if (target && this.jumped !== location.hash) {
      this.jumped = location.hash;
      target.open = true;
      requestAnimationFrame(() => this.jumpTo(target, key));
    }
    if (!want) this.jumped = "";
    diagnostics.wire($("#set-diagnostics"));
    if (LOCAL) this.phoneLink();
    $("#physiofresh")?.addEventListener("click", async () => {
      if (!await ask.confirm({title: "Reset the model?", yes: "Reset the model", danger: true,
        text: "It starts from the model's priors instead of the last fit (the same as goodpush physio --fresh), then "
          + "updates the analysis and plan.\n\nA stopped sampling run's checkpoint is dropped, and the 5–95 % ranges "
          + "are cleared until a sampling run on the Model page (about an hour)."})) return;
      api.action({action: "physio_fresh"}, "Resetting the model…");
    });
    $("#startover")?.addEventListener("click", () => this.startOver());
    const sk = $("#savekey");
    if (sk) sk.addEventListener("click", async () => {
      const k = $("#gkey").value.trim();
      if (!k) { toast.show("Paste your key first"); return; }
      sk.disabled = true;
      await api.action({action: "garmin_key", key: k}, "Key accepted – fetching your Garmin data…");
      sk.disabled = false; $("#gkey").value = "";
      api.load();
    });
    const ghc = $("#ghconnect");
    if (ghc) ghc.addEventListener("click", async () => {
      const r = await fetch("/api/action", {method: "POST", headers: {"Content-Type": "application/json", "X-GoodPush": "1"},
        body: JSON.stringify({action: "gh_client", values: {client_id: $("#ghid").value, client_secret: $("#ghsecret").value}})});
      const j = await r.json().catch(() => ({}));
      if (!r.ok || j.error) { toast.show(j.error || "Something went wrong"); return; }
      location.href = j.go;                       // Google's consent page, then back to Settings
    });
    $("#ghforget")?.addEventListener("click", async () => {
      await api.action({action: "gh_forget"}, "Disconnected from Google Health");
      api.load();
    });
    const fk = $("#forgetkey");
    if (fk) fk.addEventListener("click", async () => {
      await api.action({action: "garmin_forget"}, "Garmin key removed from this PC");
      api.load();
    });
    const cp = $("#copysnip");
    if (cp) {
      let snip = null;
      fetch("/api/snippet").then((r) => r.text()).then((t) => { snip = t; }).catch(() => {});
      cp.addEventListener("click", async () => {
        // 1) browser clipboard, synchronously inside the click (needs the text preloaded)
        let ok = false;
        if (snip) {
          const t = $("#snip"); t.hidden = false; t.value = snip; t.select();
          try { ok = document.execCommand("copy"); } catch { ok = false; }
          if (!ok && navigator.clipboard) { try { await navigator.clipboard.writeText(snip); ok = true; } catch { ok = false; } }
          if (ok) t.hidden = true;
        }
        // 2) let the goodpush server put it on the PC clipboard
        if (!ok) {
          try {
            const r = await fetch("/api/action", {method: "POST", headers: {"Content-Type": "application/json", "X-GoodPush": "1"},
              body: JSON.stringify({action: "copy_snippet"})});
            ok = !!(await r.json()).copied;
            if (ok) $("#snip").hidden = true;
          } catch { ok = false; }
        }
        toast.show(ok ? "Script copied – paste it in the Garmin Connect console" : "Couldn't copy – select the text below and press Ctrl+C");
        if (!ok) { const t = $("#snip"); t.hidden = false; t.value = snip || ""; t.focus(); t.select(); }
      });
    }
    $("#icusave")?.addEventListener("click", async () => {
      const k = $("#icukey").value.trim(), pull = !!$("#icupull")?.checked;
      if (!k) { toast.show("Paste your key first"); return; }
      await api.action({action: "icu_key", key: k, pull},
        pull ? "Key accepted – bringing in your history from intervals.icu…" : "Key accepted by intervals.icu");
      api.load();
    });
    $("#icupullon")?.addEventListener("change", async (e) => {
      const on = e.target.checked;
      await api.saveOnly({action: "settings", section: "intervals_icu", values: {pull: on}},
        on ? "On – press Update now to bring in your history" : "Off – rides and mornings no longer come from intervals.icu");
    });
    $("#icuforget")?.addEventListener("click", async () => {
      await api.action({action: "icu_forget"}, "intervals.icu key removed from this PC");
      api.load();
    });
    $("#saveinc")?.addEventListener("click", () => {
      const on = $("#incsync").checked;
      const body = {action: "incyclist_settings", values: {sync: on, folder: $("#incfolder").value.trim()}};
      if (on) api.action(body, "Saved – writing your plan into Incyclist…");
      else api.saveOnly(body, "Saved – the plan isn't written into Incyclist any more");
    });
    $("#peerserve")?.addEventListener("change", (e) => api.saveOnly({action: "peer_serve", on: e.target.checked},
      e.target.checked ? "Paired computers can sync with this one" : "Not listening for other computers any more"));
    $("#peershare")?.addEventListener("change", (e) => api.saveOnly({action: "peer_share", on: e.target.checked},
      e.target.checked ? "The paired computers get the keys at the next sync" : "The keys aren't given to other computers any more"));
    $("#peerpair")?.addEventListener("click", () => api.saveOnly({action: "peer_pair"}, "Enter the code on the other computer"));
    $("#peerjoin")?.addEventListener("click", async () => {
      const b = $("#peerjoin"); b.disabled = true; b.textContent = "Allow it on the other computer…";
      await api.action({action: "peer_join", address: $("#peeraddr").value.trim(), code: $("#peercode").value.trim()},
        "Paired – syncing now");
      api.load();
    });
    document.querySelectorAll("[data-peer-sync]").forEach((b) => b.addEventListener("click", () =>
      api.action({action: "peer_sync", name: b.dataset.peerSync, direction: b.dataset.dir || "both"},
        {send: "Sending…", get: "Getting…", both: "Syncing…"}[b.dataset.dir || "both"])));
    document.querySelectorAll("[data-peer-rename]").forEach((b) => b.addEventListener("click", async () => {
      const label = await ask.prompt({title: `Rename ${b.dataset.peerRename}`, label: "Its name on this computer",
        text: "Leave it empty to use its own name.", value: b.dataset.label, yes: "Rename"});
      if (label !== null) api.saveOnly({action: "peer_rename", name: b.dataset.peerRename, label: label.trim()}, "Renamed");
    }));
    document.querySelectorAll("[data-peer-address]").forEach((b) => b.addEventListener("click", async () => {
      const address = await ask.prompt({title: `Address of ${b.dataset.peerAddress}`, label: "Address (IP or name)",
        text: "Its new IP, or a name that doesn't change, like name.local. The port stays unless you type one.",
        value: b.dataset.address, yes: "Save"});
      if (address !== null) api.saveOnly({action: "peer_address", name: b.dataset.peerAddress, address: address.trim()}, "Address saved");
    }));
    document.querySelectorAll("[data-peer-forget]").forEach((b) => b.addEventListener("click", async () => {
      if (await ask.confirm({title: `Stop syncing with ${b.dataset.peerForget}?`, yes: "Stop syncing", danger: true,
        text: "Nothing is deleted. Pair the computers again to sync again."}))
        api.saveOnly({action: "peer_forget", name: b.dataset.peerForget}, "Done");
    }));
    document.querySelectorAll("[data-peer-home]").forEach((b) => b.addEventListener("click", () =>
      api.saveOnly({action: "peer_home", name: b.dataset.peerHome}, "This computer is home now")));
    document.querySelectorAll("[data-days] button").forEach((b) => b.addEventListener("click", () => b.classList.toggle("btn-primary")));
    $("#testkey")?.addEventListener("click", async () => {
      const r = await fetch("/api/action", {method: "POST", headers: {"Content-Type": "application/json", "X-GoodPush": "1"},
        body: JSON.stringify({action: "garmin_test"})});
      const j = await r.json().catch(() => ({}));
      toast.show(j.error || j.message || "Checked");
    });
    $("#bkgo")?.addEventListener("click", () => this.backup());
    $("#rsgo")?.addEventListener("click", () => this.restore());
    $("#shgo")?.addEventListener("click", () => this.share());
    $("#saveauto").addEventListener("click", () => api.saveOnly({action: "settings", section: "garmin",
      values: {auto_sync_hours: Number($("#autoh").value || 0)}}, "Saved"));
    $("#icusaveauto")?.addEventListener("click", () => api.saveOnly({action: "settings", section: "garmin",
      values: {auto_sync_hours: Number($("#icuautoh").value || 0)}}, "Saved"));
    document.querySelectorAll("[data-save]").forEach((b) => b.addEventListener("click", () => {
      const sec = b.dataset.save, body = {action: "settings", section: sec, values: this.settingValues(sec)};
      if (["reanalyse", "replan"].includes(S.settings.schema[sec].then)) api.action(body, "Saved – updating…");
      else api.saveOnly(body, "Saved");
    }));
  }
}
export const settingsPage = new SettingsPage();
