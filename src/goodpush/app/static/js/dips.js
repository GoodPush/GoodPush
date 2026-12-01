// Training breaks (DipsSection): the list, causes, profiles; shown on Recovery (folded) and shaded on Fitness.
import {Lazy} from "./controls.js";
import {api, S} from "./api.js";
import {boxSigma, css, esc, expSmooth, fmt} from "./util.js";
import {niceDate} from "./widgets.js";
import {router} from "./main.js";
import {fitnessPage} from "./pages/fitness.js";
import {EChart} from "./charts.js";

// training breaks: cause -> [label, colour] (models.dips CAUSES)
export const CAUSE = {illness: ["Illness", "--s2"], overreaching: ["Overreaching / burnout", "--s7"], travel: ["Travel", "--s1"],
  life: ["Life / holiday", "--muted"], injury: ["Injury", "--s4"], planned: ["Planned recovery", "--ink2"], unclear: ["Unclear", "--line"]};
// what a period you mark on the load chart can be (models.dips BreakLabels.KINDS, "unclear" left out)
export const PERIOD = {...Object.fromEntries(Object.entries(CAUSE).filter(([k]) => k !== "unclear")), gain: ["Gain", "--good"]};
// illness markers
export const LEVEL = {clear: ["green", "Clear"], watch: ["amber", "Watch"], warning: ["red", "Illness warning"]};

// Styled with Tailwind utilities (styles/README.md): whole class names here, so the build finds them.
const ROW = "flex flex-wrap items-center gap-2.5";                 // a line of things, wrapping
const G2 = "grid items-start gap-3 md:grid-cols-2 *:mt-0";         // two columns from md, one on a phone
const SWATCH = "inline-block size-2.5 flex-none rounded-[3px]";    // a cause's colour, in the chip and the menu
// the menu by the pointer: daisyUI's menu, and its title and note lines lined up with its items
const MENU = "menu fixed z-40 min-w-55 gap-0.5 rounded-box border border-line bg-surface p-2.5 text-base shadow-pop";
const MENU_TEXT = "px-3";
const NOTE = "mt-1.5 mb-0 text-sm text-muted";                     // a line under the charts
// a break in the list: a card that opens; its summary a row of the date, what it was, and an empty end column
const BREAK = "dip overflow-hidden rounded-xl border border-line bg-surface";
const BREAK_HEAD = "grid cursor-pointer list-none grid-cols-[52px_1fr_auto] items-center gap-2.5 px-3.25 py-2.75 text-ink " +
  "[&::-webkit-details-marker]:hidden";

class DipsSection {
  drops = new Lazy("/api/dips", () => { if (["recovery", "fitness"].includes(router.route())) router.render(); });
  dipFilter = "";
  dipsOpen = false;   // the list of breaks starts folded

  // a training break clicked on the load chart: pick what it was (your label wins and is what the markers learn from)
  lastPointer = {x: 0, y: 0};

  // a small menu at the last pointer: `pick(button)` on a click; a click outside or Escape closes it
  // title and note: HTML; items: [value, words, colour (a --variable; none: grey), on]; a click picks one
  menu(title, note, items, pick) {
    document.querySelector("#popmenu")?.remove();
    const box = document.body.appendChild(document.createElement("ul"));
    box.id = "popmenu"; box.className = MENU;
    box.innerHTML = `<li class="${MENU_TEXT} font-semibold">${title}</li><li class="${MENU_TEXT} mb-1.5 text-sm text-muted">${note}</li>` +
      items.map(([v, lab, col, on]) => `<li><button data-v="${v}"${on ? ' class="menu-active font-semibold"' : ""}><i class="${SWATCH}${col ? "" : " bg-line"}"${
        col ? ` style="background:var(${col})"` : ""}></i>${esc(lab)}</button></li>`).join("");
    box.style.left = Math.min(this.lastPointer.x + 8, innerWidth - box.offsetWidth - 8) + "px";
    box.style.top = Math.min(this.lastPointer.y + 8, innerHeight - box.offsetHeight - 8) + "px";
    const close = (e) => { if (!e || e.key === "Escape" || (e.type === "pointerdown" && !box.contains(e.target))) {
      box.remove(); document.removeEventListener("pointerdown", close, true); document.removeEventListener("keydown", close); } };
    setTimeout(() => { document.addEventListener("pointerdown", close, true); document.addEventListener("keydown", close); });
    box.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { close(); pick(b); }));
  }

  dropMenu(q) {
    const auto = (CAUSE[q.auto_cause] || [q.auto_cause])[0];
    this.menu(`Training break · ${esc(niceDate(q.start, {day: "numeric", month: "short", year: "numeric"}))} – ${esc(niceDate(q.end, {day: "numeric", month: "short", year: "numeric"}))}`,
      `${q.days} days off · load −${fmt(q.ctl_drop_pct)} %. What was it?`,
      [...Object.entries(CAUSE).map(([k, [lab, col]]) => [k, lab, col, q.label === k]), ["", `Automatic guess: ${auto}`, null, !q.label]], (b) => {
      q.label = b.dataset.v || null; q.cause = q.label || q.auto_cause;      // shown straight away; the server re-learns
      api.action({action: "label_dip", start: q.start, value: b.dataset.v}, "Saved – re-learning your markers…");
      fitnessPage.chartPMC(null);
    });
  }

  causeChip(c, conf) {
    const [lab, col] = CAUSE[c] || [c, "--line"];
    return `<span class="inline-flex items-center gap-1.5 font-semibold"><i class="${SWATCH}" style="background:var(${col})"></i>${esc(lab)}${conf ? ` <span class="text-muted">· ${esc(conf)}</span>` : ""}</span>`;
  }

  html() {
    if (!S.markers) return "";
    if (!this.drops.data) { this.drops.load(); return `<div class="card text-sm text-muted">Loading…</div>`; }
    const list = (this.drops.data.dips || []).slice().reverse();
    if (!list.length) return `<div class="card text-sm">No breaks long enough to cost fitness were found. Press "Analyze again" under "How your markers were chosen" after new data.</div>`;
    const P = this.drops.data.profile || {}, causes = Object.keys(P.causes || {});
    const counts = list.reduce((o, d) => ((o[d.cause] = (o[d.cause] || 0) + 1), o), {});
    const legend = causes.map((c) => `<span><i style="background:var(${(CAUSE[c] || ["", "--line"])[1]})"></i>${esc((CAUSE[c] || [c])[0])} (${P.causes[c].n})</span>`).join("");
    const opts = (d) => `<select class="select max-w-65" data-dip="${esc(d.start)}"><option value="">${d.label ? "Use automatic guess" : "Automatic: " + esc((CAUSE[d.auto_cause] || [d.auto_cause])[0])}</option>${
      Object.entries(CAUSE).map(([k, [lab]]) => `<option value="${k}" ${d.label === k ? "selected" : ""}>${esc(lab)}</option>`).join("")}</select>`;
    const shown = list.filter((d) => !this.dipFilter || d.cause === this.dipFilter);
    const rows = shown.map((d) => `
    <details class="${BREAK}" data-start="${esc(d.start)}">
      <summary class="${BREAK_HEAD}">
        <div class="text-center leading-[1.1]"><span class="text-xs text-ink2 uppercase">${new Date(d.start + "T12:00:00").toLocaleDateString(undefined, {month: "short"})}</span><b class="block text-lg">${new Date(d.start + "T12:00:00").getDate()}</b><span class="text-2xs text-ink2 uppercase">${d.start.slice(0, 4)}</span></div>
        <div class="min-w-0"><div class="font-semibold">${this.causeChip(d.cause, d.label ? "your label" : d.confidence + " confidence")}</div>
          <div class="meta">${d.days} days off · load ${fmt(d.ctl_before)} → ${fmt(d.ctl_min)} (−${fmt(d.ctl_drop_pct)} %)</div></div>
        <span></span>
      </summary>
      <div class="px-3.25 pb-3.25">
        <ul class="reasons mt-0">${(d.reasons || []).map((r) => `<li>${esc(r)}</li>`).join("")}</ul>
        <div class="${G2} mt-2.5">
          <div><div class="legend"><span><i class="bg-s2"></i>Resting HR vs baseline</span></div><div class="chart xs" id="dr_${esc(d.start)}"></div></div>
          <div><div class="legend"><span><i class="bg-s1"></i>HRV vs baseline</span></div><div class="chart xs" id="dh_${esc(d.start)}"></div></div>
          <div><div class="legend"><span><i class="bg-s7"></i>Sleep vs usual</span></div><div class="chart xs" id="ds_${esc(d.start)}"></div></div>
          <div><div class="legend"><span><i class="bg-s3"></i>Training load, last 7 days</span></div><div class="chart xs" id="dl_${esc(d.start)}"></div></div>
        </div>
        <p class="${NOTE}">Four weeks either side of the start (day 0); the shaded part is the break.</p>
        <div class="${ROW} mt-2.5"><span class="text-sm">What was it?</span>${opts(d)}</div>
      </div>
    </details>`).join("");
    const filt = `<div class="join flex-wrap" id="dipfilt"><button data-c="" class="btn btn-sm join-item${this.dipFilter ? "" : " btn-active"}">All ${list.length}</button>${Object.keys(counts).map((c) => `<button data-c="${c}" class="btn btn-sm join-item${this.dipFilter === c ? " btn-active" : ""}">${esc((CAUSE[c] || [c])[0].split(" /")[0])} ${counts[c]}</button>`).join("")}</div>`;
    return `<p class="text-sm text-muted" id="drops">Every break long enough to cost fitness, with the 4 weeks before and after it. What the app already knows comes first (days away, a planned recovery phase, a day you marked yourself sick); otherwise each gets an automatic guess from what your body and training did around it (resting HR / HRV / breathing rate as training stopped, heavy load with body signs before, sleep on another clock and lots of steps for travel), or "unclear" when there are no body readings. Correct any that are wrong: your labels are what the markers learn from.</p>
  <div class="card"><h3>What your breaks look like, by cause</h3>
    <div class="legend">${legend}</div>
    <div class="${G2} mt-1.5">
      <div><div class="text-sm text-muted">Resting HR vs baseline (bpm)</div><div class="chart xs" id="pf_rhr_d"></div></div>
      <div><div class="text-sm text-muted">HRV vs baseline (SD)</div><div class="chart xs" id="pf_hrv_z"></div></div>
      <div><div class="text-sm text-muted">Sleep vs usual (h)</div><div class="chart xs" id="pf_sleep_d"></div></div>
      <div><div class="text-sm text-muted">Training load, last 7 days (TSS)</div><div class="chart xs" id="pf_load7"></div></div>
    </div>
    <p class="${NOTE}">Average of all breaks of each cause (5-day smoothed), lined up on the day training stopped (0). Days before 0 are the warning signs; after 0, how you came back.</p>
  </div>
  <details class="card mt-3" id="dipslist" ${this.dipsOpen ? "open" : ""}>
    <summary><b>All ${list.length} training breaks</b> <span class="text-sm text-muted">${Object.entries(counts).map(([c, k]) => `${esc((CAUSE[c] || [c])[0].split(" /")[0])} ${k}`).join(" · ")}</span></summary>
    <div class="${ROW} mt-3 mb-2">${filt}</div>
    <div class="flex flex-col gap-2">${rows}</div>
  </details>`;
  }

  drawDipProfiles() {
    const P = this.drops.data && this.drops.data.profile; if (!P || !P.causes) return;
    const lab = (o) => (o === 0 ? "day 0" : `${o > 0 ? "+" : ""}${o} d`);
    for (const m of ["rhr_d", "hrv_z", "sleep_d", "load7"]) {
      EChart.draw("pf_" + m, {x: P.offset, xType: "num", xTickFmt: (v) => `${v > 0 ? "+" : ""}${v}`, xLabel: lab, vline: 0, hline: m === "load7" ? null : 0,
        group: "pf", yFmt: (v) => v, series: Object.entries(P.causes).map(([c, v]) => ({kind: "line", y: m === "load7" ? v[m] : expSmooth(v[m], boxSigma(5)), color: css((CAUSE[c] || ["", "--line"])[1]),
          name: (CAUSE[c] || [c])[0], fmt: (q) => fmt(q, m === "load7" ? 0 : 1), width: 2, connect: true}))});
    }
  }

  drawDip(start) {
    const d = (this.drops.data.dips || []).find((x) => x.start === start); if (!d || !d.around) return;
    const off = this.drops.data.profile.offset, lab = (o) => (o === 0 ? "day 0" : `${o > 0 ? "+" : ""}${o} d`);
    const common = {x: off, xType: "num", xTickFmt: (v) => `${v > 0 ? "+" : ""}${v}`, xLabel: lab, vline: 0, shade: [0, d.days - 1], group: "dip_" + start};
    EChart.draw("dr_" + start, {...common, hline: 0, series: [{kind: "line", y: d.around.rhr_d, color: css("--s2"), name: "Resting HR", fmt: (v) => (v > 0 ? "+" : "") + fmt(v, 1) + " bpm", markers: true}]});
    EChart.draw("dh_" + start, {...common, hline: 0, series: [{kind: "line", y: d.around.hrv_z, color: css("--s1"), name: "HRV", fmt: (v) => fmt(v, 1) + " SD", markers: true}]});
    EChart.draw("ds_" + start, {...common, hline: 0, series: [{kind: "bar", y: d.around.sleep_d, color: css("--s7"), name: "Sleep", fmt: (v) => (v > 0 ? "+" : "") + fmt(v, 1) + " h"}]});
    EChart.draw("dl_" + start, {...common, zero: true, series: [{kind: "line", y: d.around.load7, color: css("--s3"), name: "7-day load", fmt: (v) => fmt(v) + " TSS", area: true}]});
  }
}
export const dips = new DipsSection();

for (const t of ["pointerdown", "pointerup"])          // a menu opens where you clicked or ended a drag
  document.addEventListener(t, (e) => { dips.lastPointer = {x: e.clientX, y: e.clientY}; }, true);
