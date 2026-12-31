// Why fitness rose or fell over the stretch selected on the load chart (models/fitness_change.py): your training, what it
// doesn't explain, the slow drift. Asked from the server once the selection has settled; its own card under the load chart (in
// the chart's pinned card it would cover the charts below), hidden without a selection.
import {esc, fmt, SPINNER} from "./util.js";
import {hint} from "./widgets.js";

// part of the answer -> [label, its bar's colour]
const PARTS = {training: ["Your training", "--s1"], unexplained: ["Not explained by it", "--s2"], drift: ["Slow drift", "--muted"]};
const TIP = "What moved your fitness (the model's CP, LT1 and MAP together) over this stretch.\n• Your training: gains less detraining. Riding less shows here\n• Not explained by it: sleep, stress, illness, overreaching, or the model being off\n• Slow drift: changes over years\n• ±: how much the unexplained part usually varies by itself\nA hint from your own history, not a diagnosis. The plan doesn't use it.";
const NOTE = "text-sm text-muted";
const BAR = "relative h-2.5 rounded-sm bg-surface2";              // 0 in the middle, losses to the left

export class FitnessChangePanel {
  static WAIT_MS = 250;            // a drag asks once, when it rests
  constructor(id) { this.id = id; this.timer = 0; this.shown = ""; this.answers = new Map(); }

  html() { return `<div id="${this.id}" class="card mt-3" hidden></div>`; }

  show(start, end) {               // start, end: YYYY-MM-DD
    const key = `start=${start}&end=${end}`;
    clearTimeout(this.timer);
    this.shown = key;
    if (this.answers.has(key)) { this.draw(this.answers.get(key)); return; }
    this.put(SPINNER);
    this.timer = setTimeout(() => this.ask(key), FitnessChangePanel.WAIT_MS);
  }

  async ask(key) {
    try {
      const r = await fetch("/api/fitness_change?" + key, {cache: "no-store"});
      if (!r.ok) throw new Error(r.status);
      const j = await r.json();
      if (j.reading) this.answers.set(key, j);
      if (key === this.shown) this.draw(j);
    } catch {
      if (key === this.shown) this.put(`<p class="${NOTE}">Couldn't work out why fitness changed here.</p>`);
    }
  }

  forget() { this.answers.clear(); }                               // new data: ask again

  put(html) {
    const box = document.getElementById(this.id);
    if (box) { box.innerHTML = html; box.hidden = !html; }
  }

  hide() { clearTimeout(this.timer); this.shown = ""; this.put(""); }

  draw(c) {
    if (c.missing) { this.put(`<p class="${NOTE}">Why fitness changed: ready after the next update of the model.</p>`); return; }
    if (!c.reading) { this.put(`<p class="${NOTE}">Select ${fmt(c.min_days)} past days or more to see why fitness changed.</p>`); return; }
    const pct = (v) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${fmt(Math.abs(v), 1)} %`;
    const top = Math.max(...Object.keys(PARTS).map((k) => Math.abs(c[k])), 0.1);
    const rows = Object.entries(PARTS).map(([k, [label, col]]) => {
      const w = Math.abs(c[k]) / top * 50;
      return `<div><div class="flex justify-between gap-2 text-sm"><span>${label}</span><span>${pct(c[k])}${k === "unexplained" ? ` <span class="text-muted">±${fmt(c.give, 1)}</span>` : ""}</span></div>
      <div class="${BAR}"><i class="absolute inset-y-0 rounded-sm" style="left:${c[k] < 0 ? 50 - w : 50}%;width:${w}%;background:var(${col})"></i><i class="absolute inset-y-0 left-1/2 w-px bg-muted"></i></div></div>`;
    }).join("");
    this.put(`<h3 class="mb-0">Fitness ${pct(c.change)}: ${esc(c.title)}${hint(TIP)}</h3><div class="mt-1.5 grid gap-x-6 gap-y-1.5 md:grid-cols-3">${rows}</div>
      <ul class="reasons mt-2">${c.why.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>`);
  }
}
