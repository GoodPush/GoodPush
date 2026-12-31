// Picking days on the calendar and saying what they are: a trip (you ride: a zone, hours a day), days you can't ride,
// or the plan's again (DayPicker, DayPlans).
import {api, toast} from "../api.js";
import {$, addDays, esc, fmt} from "../util.js";
import {MODAL, MODAL_BOX, MODAL_X, Segmented} from "../controls.js";
import {hint, niceDate} from "../widgets.js";
import {router} from "../main.js";
import {calendarPage} from "./calendar.js";
import {sessionMoves} from "./moves.js";

const HOLD_MS = 380;                 // a finger held this long on a day starts picking (sooner it's a scroll)
const DEEP = -40;                     // form at the end of a trip below this: the dialog suggests an easier one
const SESSION = ".pl[data-ds], .ac"; // a session or ride: a click opens it, a drag moves it

const span = (a, b) => a === b ? niceDate(a) : `${niceDate(a)} – ${niceDate(b)}`;
const count = (n) => `${n} day${n === 1 ? "" : "s"}`;
const range = (a, b) => {            // every day from a to b, whichever is first
  const out = [];
  for (let d = a < b ? a : b, end = a < b ? b : a; d <= end; d = addDays(d, 1)) out.push(d);
  return out;
};

// The days picked: click a day's free space, then the last one; or drag across them (phone: hold first); Ctrl / Cmd +
// click adds or takes out one, Shift + click goes on to that day. A click on a ✈ / 🚴 tag picks its whole stretch.
class DayPicker {
  days = new Set();
  anchor = null;                     // where a range starts
  drag = null;                       // {from, base, hold, on, x, y}: a press that may become a range

  get sorted() { return [...this.days].sort(); }

  pickable(ds) { return ds >= calendarPage.CAL.today || dayPlans.of(ds) != null; }

  set(days) { this.days = new Set([...days].filter((d) => this.pickable(d))); this.show(); }

  clear() { this.anchor = null; this.set([]); }

  show() {                           // the days' marks and the bar, without re-drawing the calendar
    document.querySelectorAll("#cal .cd[data-day]").forEach((c) => c.classList.toggle("picked", this.days.has(c.dataset.day)));
    const bar = $("#daybar"), ds = this.sorted;
    if (!bar) return;
    bar.hidden = !ds.length;
    if (!ds.length) return;
    $("#daysel").innerHTML = `<b>${esc(this.words())}</b> <span class="text-muted">${ds.length === 1 ? "click the last day of a longer stretch" : count(ds.length)}</span>`;
    $("#dayback").hidden = !ds.some((d) => dayPlans.of(d));
  }

  words() {                          // "3 Jan – 16 Jan", or the first and last with how many
    const ds = this.sorted, whole = range(ds[0], ds[ds.length - 1]).length === ds.length;
    return whole ? span(ds[0], ds[ds.length - 1]) : `${count(ds.length)} between ${niceDate(ds[0])} and ${niceDate(ds[ds.length - 1])}`;
  }

  // a click on the calendar: true when it was about picking days
  click(e) {
    if (this.swallow) { this.swallow = false; return true; }       // the click that ends a drag
    const cd = e.target.closest(".cd[data-day]");
    if (!cd || sessionMoves.CLIP) return false;
    const ds = cd.dataset.day, tag = e.target.closest("[data-plan-day]");
    if (e.shiftKey && this.anchor) this.set([...this.days, ...range(this.anchor, ds)]);
    else if (e.ctrlKey || e.metaKey) {
      const days = new Set(this.days);
      if (!days.delete(ds)) { days.add(ds); this.anchor = ds; }
      this.set(days);
    } else if (tag) { this.anchor = ds; this.set(dayPlans.stretch(ds)); }
    else if (e.target.closest(`${SESSION}, a, button`)) return false;
    else if (!this.pickable(ds)) { if (this.days.size) this.clear(); }
    else if (this.days.size === 1 && this.days.has(ds)) this.clear();
    else if (this.days.size === 1) this.set(range(this.anchor, ds));      // the second click: up to there
    else { this.anchor = ds; this.set([ds]); }
    return true;
  }

  press(e) {
    this.swallow = false;
    const cd = e.target.closest(".cd[data-day]"), mods = e.shiftKey || e.ctrlKey || e.metaKey;
    if (!cd || e.button || sessionMoves.CLIP || e.target.closest(`${SESSION}, a, button`) && !mods) return;
    const touch = e.pointerType !== "mouse";
    if (!touch) e.preventDefault();                                  // no text selected while dragging or Shift + clicking
    if (mods || !this.pickable(cd.dataset.day)) return;
    this.drag = {from: cd.dataset.day, x: e.clientX, y: e.clientY, touch, on: false};
    if (touch) this.drag.hold = setTimeout(() => { if (this.drag) { this.begin(); navigator.vibrate?.(15); } }, HOLD_MS);
  }

  begin() {
    this.drag.on = true;
    this.anchor = this.drag.from;
    this.set([this.drag.from]);
  }

  move(x, y) {
    const d = this.drag;
    if (!d) return;
    const cd = document.elementFromPoint(x, y)?.closest("#cal .cd[data-day]");
    if (!d.on) {
      if (d.touch) { if (Math.hypot(x - d.x, y - d.y) > 6) this.release(); return; }     // a scroll
      if (!cd || cd.dataset.day === d.from) return;
      this.begin();
    }
    if (cd) this.set(range(d.from, cd.dataset.day));
  }

  release() {
    if (!this.drag) return;
    clearTimeout(this.drag.hold);
    this.swallow = this.drag.on;
    this.drag = null;
  }

  wire(cal) {
    cal.addEventListener("pointerdown", (e) => this.press(e));
    cal.addEventListener("contextmenu", (e) => { if (this.drag?.touch) e.preventDefault(); });   // long-press menu
    $("#dayplan").addEventListener("click", () => dayPlans.open(this.sorted));
    $("#dayback").addEventListener("click", () => dayPlans.save(this.sorted, "plan"));
    $("#daynone").addEventListener("click", () => this.clear());
    this.set(this.days);
  }

  key(e) {                           // Esc: nothing picked; Delete: the picked trips and days away back to the plan
    if (!this.days.size) return false;
    if (e.key === "Escape") { this.clear(); return true; }
    const planned = this.sorted.filter((d) => dayPlans.of(d));
    if ((e.key !== "Delete" && e.key !== "Backspace") || !planned.length) return false;
    dayPlans.save(planned, "plan");
    return true;
  }
}

// What the picked days are: the trips and days away you have, the dialog that sets them, and saving it.
class DayPlans {
  last = {what: "ride", zone: "z2", hours: 3};            // the dialog starts from what you chose last

  of(ds) {                           // a day's own plan: {what, zone, minutes, note}, or null (the plan's)
    const {camp = {}, away = {}} = calendarPage.CAL;
    return camp[ds] ? {what: "ride", ...camp[ds]} : away[ds] != null ? {what: "away", note: away[ds]} : null;
  }

  same(a, b) {
    const x = this.of(a), y = this.of(b);
    return !!x && !!y && x.what === y.what && x.note === y.note && (x.what === "away" || x.zone === y.zone);
  }

  stretch(ds) {                      // the days around ds with the same plan
    let a = ds, b = ds;
    while (this.same(addDays(a, -1), ds)) a = addDays(a, -1);
    while (this.same(addDays(b, 1), ds)) b = addDays(b, 1);
    return range(a, b);
  }

  tag(ds) {                          // the day's ✈ / 🚴 in the calendar
    const p = this.of(ds);
    if (!p) return "";
    const what = p.what === "ride" ? "🚴" : "✈";
    const tip = p.what === "ride" ? "A riding day of yours: the plan keeps it and works around it." : "You can't ride this day.";
    return `<button class="awaytag" data-plan-day="${ds}" title="${tip} Click to pick the whole stretch, then change it or give it back to the plan">${what}<span class="max-md:hidden"> ${p.what === "ride" ? "Trip" : "Away"}${p.note ? ` · ${esc(p.note)}` : ""}</span></button>`;
  }

  coming() {                         // [[first, last, plan], ...] of the stretches from today on
    const {camp = {}, away = {}, today} = calendarPage.CAL, out = [];
    for (const ds of [...new Set([...Object.keys(camp), ...Object.keys(away)])].filter((d) => d >= today).sort()) {
      const at = out[out.length - 1];
      if (at && addDays(at[1], 1) === ds && this.same(at[1], ds)) at[1] = ds; else out.push([ds, ds, this.of(ds)]);
    }
    return out;
  }

  zones() { return calendarPage.CAL.camp_zones || {}; }

  describe(p) {
    return (p.what === "ride" ? `🚴 ${this.zones()[p.zone]?.label || "Riding"}, ${fmt(p.minutes / 60, p.minutes % 60 ? 1 : 0)} h a day` : "✈ Can't ride")
      + (p.note ? ` · ${p.note}` : "");
  }

  async save(days, what, v = {}) {
    if (!days.length) { toast.show("Pick the days first"); return; }
    const CAL = calendarPage.CAL;
    CAL.camp ||= {}; CAL.away ||= {};
    for (const d of days) {          // shown at once; the re-plan brings the sessions
      delete CAL.camp[d]; delete CAL.away[d];
      if (what === "ride") CAL.camp[d] = {zone: v.zone, minutes: v.hours * 60, note: v.note};
      if (what === "away") CAL.away[d] = v.note;
    }
    dayPicker.clear();
    CAL._m = null;
    router.render();
    const said = {ride: `Trip saved: ${count(days.length)} of riding`, away: `${count(days.length)} away saved`,
      plan: `${count(days.length)} back to the plan`}[what];
    if (!await api.action({action: "plan_days", days, what, ...v}, `${said} – updating the plan…`)) calendarPage.loadCal();
  }

  open(days = []) {                  // days: picked on the calendar; without: from / to in the dialog
    const picked = days.length > 0, today = calendarPage.CAL.today, had = picked && days.map((d) => this.of(d)).find(Boolean);
    const now = {...this.last, note: "", ...(had ? {...had, ...(had.minutes ? {hours: had.minutes / 60} : {})} : {})};
    const list = picked ? [] : this.coming();
    const box = document.createElement("div");
    box.className = MODAL;
    box.innerHTML = `<form class="${MODAL_BOX} max-w-140" role="dialog" aria-modal="true" aria-label="Trips and days away" novalidate>
    ${MODAL_X.replace("<button ", '<button type="button" ')}
    <div class="sess-head"><div class="sess-title">${picked ? esc(dayPicker.words()) : "Trips and days away"}</div>${hint("Tell the plan about a stretch of days.\n• I'm riding: a cycling holiday or camp. Every day gets a ride in that zone; no intervals, no rest day of the plan's\n• After it: days off, then easy riding, as long as the trip was hard; you gain from it by resting\n• Leave a day out in the middle: it becomes a rest day\n• A race on one of the days stays\n• Resize or delete a single day's ride like any session\n• I can't ride: nothing on these days, key sessions move around them")}</div>
    ${list.map(([a, b, p]) => `<div class="flex items-center gap-2.5 border-b border-grid py-1.25"><span class="mr-auto min-w-0 text-sm">${esc(span(a, b))} · <span class="text-muted">${esc(this.describe(p))}</span></span>
      <button type="button" class="btn btn-sm shrink-0" data-from="${a}" data-to="${b}">Back to the plan</button></div>`).join("")}
    <div class="join mt-3" id="dp-what">${[["ride", "🚴 I'm riding"], ["away", "✈ I can't ride"]].map(([k, l]) => `<button type="button" class="btn btn-sm join-item${k === now.what ? " btn-active" : ""}" data-what="${k}">${l}</button>`).join("")}</div>
    <div class="mt-3 grid grid-cols-2 gap-2.5">
      ${picked ? "" : `<label class="f">First day<input class="input" type="date" id="dp-from" min="${today}" value="${today}"></label>
      <label class="f">Last day<input class="input" type="date" id="dp-to" min="${today}" value="${today}"></label>`}
      <label class="f [&[hidden]]:hidden" data-ride>Zone<select class="select" id="dp-zone">${Object.entries(this.zones()).map(([k, z]) => `<option value="${k}"${k === now.zone ? " selected" : ""}>${esc(z.label)}</option>`).join("")}</select></label>
      <label class="f [&[hidden]]:hidden" data-ride>Hours a day<input class="input" type="number" id="dp-hours" min="0.5" max="8" step="0.5" value="${now.hours}"></label>
      <label class="f col-span-2">Note<input class="input" type="text" id="dp-note" maxlength="80" placeholder="e.g. a week in the mountains" value="${esc(now.note)}"></label>
    </div>
    <p class="mt-2.5 mb-0 text-sm text-ink2" id="dp-sum"></p>
    <p class="mt-1 mb-0 text-sm text-ink2" id="dp-after" aria-live="polite"></p>
    <div class="modal-action mt-4"><button type="button" class="btn" data-close>Cancel</button><button class="btn btn-primary">Save</button></div></form>`;
    const f = (id) => box.querySelector(id);
    const close = () => { box.remove(); document.removeEventListener("keydown", onKey); };
    const onKey = (e) => { if (e.key === "Escape") close(); };
    const chosen = () => picked ? days : f("#dp-from").value && f("#dp-to").value >= f("#dp-from").value ? range(f("#dp-from").value, f("#dp-to").value) : [];
    const sum = () => {
      const n = chosen().length, h = Number(f("#dp-hours").value), z = this.zones()[f("#dp-zone").value];
      box.querySelectorAll("[data-ride]").forEach((x) => { x.hidden = now.what !== "ride"; });
      f("#dp-sum").textContent = !n ? "Pick the first and last day." : now.what === "ride"
        ? `${count(n)} · ${fmt(n * h, n * h % 1 ? 1 : 0)} h · about ${fmt(n * h * (z?.tss_h || 0))} TSS in all` : `${count(n)} without riding`;
      clearTimeout(timer);
      f("#dp-after").textContent = "";
      if (n && now.what === "ride" && h >= 0.5 && h <= 8) timer = setTimeout(() => after(chosen(), f("#dp-zone").value, h), 250);
    };
    let timer = 0, asked = 0;
    const after = async (ds, zone, hours) => {               // what it does to your form, and the recovery after it
      const mine = ++asked, r = await api.query({action: "trip_preview", days: ds, zone, hours});
      if (!r || r.form == null || mine !== asked || !box.isConnected || now.what !== "ride") return;
      const easy = r.easy ? ` and ${r.easy} easy one${r.easy === 1 ? "" : "s"}` : "";
      f("#dp-after").textContent = `You come home with a form of about ${r.form}. After it: ${r.rest ? count(r.rest) + " off" : "no days off"}${easy}, then hard sessions again.`
        + (r.form < DEEP ? " That is very deep: fewer hours, a lower zone or a day left out in the middle (it becomes a rest day) makes it safer." : "");
    };
    box.addEventListener("click", (e) => { if (e.target === box || e.target.closest("[data-close]")) close(); });
    box.addEventListener("input", (e) => {
      if (e.target.id === "dp-from" && f("#dp-to").value < e.target.value) f("#dp-to").value = e.target.value;
      sum();
    });
    box.querySelectorAll("[data-from]").forEach((b) => b.addEventListener("click", () => { close(); this.save(range(b.dataset.from, b.dataset.to), "plan"); }));
    box.querySelector("form").addEventListener("submit", (e) => {
      e.preventDefault();
      const ds = chosen(), hours = Number(f("#dp-hours").value), v = {note: f("#dp-note").value.trim()};
      if (!ds.length) { toast.show("Pick the first and last day"); return; }
      if (now.what === "ride") {
        if (!(hours >= 0.5 && hours <= 8)) { toast.show("Hours a day: 0.5 to 8"); f("#dp-hours").focus(); return; }
        Object.assign(v, {zone: f("#dp-zone").value, hours});
        Object.assign(this.last, {zone: v.zone, hours});
      }
      this.last.what = now.what;
      close();
      this.save(ds, now.what, v);
    });
    document.addEventListener("keydown", onKey);
    document.body.appendChild(box);
    new Segmented("#dp-what", (b) => { now.what = b.dataset.what; sum(); });
    sum();
    f(picked ? "#dp-zone" : "#dp-from").focus();
  }
}
export const dayPicker = new DayPicker();
export const dayPlans = new DayPlans();

// once: a range follows the pointer anywhere on the page (as SessionMoves' drags do)
window.addEventListener("pointermove", (e) => dayPicker.move(e.clientX, e.clientY));
window.addEventListener("pointerup", () => dayPicker.release());
window.addEventListener("pointercancel", () => { if (!dayPicker.drag?.on) dayPicker.release(); });
document.addEventListener("touchmove", (e) => {
  if (!dayPicker.drag?.on) return;
  e.preventDefault();                // the page stays still under the finger
  dayPicker.move(e.touches[0].clientX, e.touches[0].clientY);
}, {passive: false});
document.addEventListener("touchend", () => dayPicker.release());
