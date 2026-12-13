// Model: can you trust the physio model - a verdict, today's numbers with their ranges, how its predictions sit next to
// what you rode and measured, the sampler's details, folded (ModelPage).
import {ask, Lazy, Pref, Segmented} from "../controls.js";
import {Page} from "./page.js";
import {api, S} from "../api.js";
import {$, css, esc, fmt, INTENSITY_COL, SPINNER} from "../util.js";
import {BADGE, hint, niceDate, PILL, tile, tone} from "../widgets.js";
import {router} from "../main.js";
import {DOMAIN, DOMAIN_ORDER, riderPage} from "./rider.js";
import {EChart, TimeWindow} from "../charts.js";
import {GUIDE} from "./help.js";

const MODEL_Q = {cp: ["CP", "W", INTENSITY_COL.cp], map: ["MAP (5 min)", "W", INTENSITY_COL.map], ftp: ["FTP (1-hour power)", "W", INTENSITY_COL.ftp], lt1: ["LT1", "W", INTENSITY_COL.lt1],
  w_prime: ["W′", "kJ", INTENSITY_COL.w_prime], pmax: ["Pmax (sprint)", "W", INTENSITY_COL.pmax], fade: ["Fade past 30 min", "% of CP", "--ink2"]};
const KIND_COL = {easy: ["Easy ride", "--line", "circle"], hard: ["Hard ride", "--s3", "circle"], test: ["Test", "--s1", "diamond"],
  maxed: ["Heart rate maxed", "--s2", "triangle"]};
const SHAPE_GLYPH = {circle: "●", diamond: "◆", triangle: "▲", rect: "■"};   // the legend's marks, as the chart draws them
const CHAIN_COL = ["--s1", "--s2", "--s3", "--s4", "--s7"];
const READ_LINE = {lt1: ["LT1", INTENSITY_COL.lt1], cp: ["CP", INTENSITY_COL.cp], map: ["MAP", INTENSITY_COL.map], ftp: ["FTP", INTENSITY_COL.ftp],
  pmax: ["Pmax", INTENSITY_COL.pmax], p5: ["5 s", INTENSITY_COL.pmax], p60: ["1 min", INTENSITY_COL.w_prime], p300: ["5 min", INTENSITY_COL.map], p1200: ["20 min", INTENSITY_COL.cp]};   // the zone colour map
const DOT_COL = ["--s1", "--s2", "--s3", "--s4", "--s7", "--ink2", "--muted"];
// threshold readings' sources (models.physio SOURCES) by the names people know
const READ_NAME = {my_ftp: "FTP you entered", alpha1_lt1: "alpha1 on rides (LT1)", ramp_lt1: "Ramp test, alpha1 (LT1)",
  ramp_lt2: "Ramp test, alpha1 (LT2)", ramp_hr_lt1: "Ramp test, heart rate (LT1)", ramp_hr_lt2: "Ramp test, heart rate (LT2)",
  best_5s: "Best sprint of 8 weeks (5 s)", all_time_5s: "Cap: best 5 s ever + 10 %", all_time_60s: "Cap: best 1 min ever + 10 %",
  all_time_300s: "Cap: best 5 min ever + 10 %", all_time_1200s: "Cap: best 20 min ever + 10 %",
  all_time_pmax: "Cap: best 1 s ever"};
const readName = (n) => READ_NAME[n] || n.replace(/_/g, " ");
const RUN_POLL_MS = 5000;
const TREND_DAYS = 42;        // today's numbers: their change over 6 weeks
const MOVED_BIG = 0.03;       // the latest rides moved a number more than this share: worth a look
const FRESH_DAYS = 42;        // a threshold reading older than this: a test would add a fresh one
const STATUS_TIP = "Where the model stands.\n"
  + "• Version: of the stored fit, the code this app runs, the code on disk (all alike = fine)\n"
  + "• Forecast error: from the last backtest\n"
  + "• Ranges checked: whether the 90 % ranges held on data the model hadn't seen";
// one model, two fits (ModelPage.fitsCard): what each is, how often it's re-made, and how a best fit was made
const FITS_TIP = "One model (the same assumptions, the same data), fitted two ways.\n"
  + "• Best fit: the single most likely set of numbers. Re-made after every sync, in about a second. It gives today's numbers and what training did for you\n"
  + "• Ranges: thousands of plausible sets of numbers drawn from the same model (sampling). How spread out they are says how sure it is of each number. About an hour for a full run; refreshed weekly in a few minutes\n"
  + "• Backtest: a separate check of how far off its 6-week forecasts were; it follows a full run";
const FIT_KIND = {update: "daily update", full: "full fit", fresh: "from scratch", refresh: "update, with the ranges refresh"};
// the ranges' verdict: its words and the status pill's tone (widgets.js tone: green, amber, or plain)
const RANGES_STATE = {none: ["Ranges: none yet", ""], rough: ["Ranges: rough", "amber"], ok: ["Ranges: trustworthy", "green"],
  kept: ["Ranges: from an earlier run", ""]};
const RUN_TIP = "Rebuild ranges: a full sampling run for new 5-95 % ranges, then the backtest of the forecast error.\n"
  + "• Needed after a model change, or when the ranges fail their checks (the weekly refresh does the rest)\n"
  + "• Time: sampling usually under an hour (9 h at most), then the backtest (a few minutes); at low priority, so longer while the computer is busy\n"
  + "• Saved as it goes: stop it, and the next run goes on from there\n"
  + "• The plan is re-made after the sampling";

// The page is styled with Tailwind utilities (styles/README.md): whole class names here, so the build finds them.
// Its tables that turn into one card per row on a phone keep their CSS (.stacktable, .kv in styles/app.css).
const ROW = "flex flex-wrap items-center gap-2.5";                  // a line of things, wrapping
// the two fits card: two columns (one on a phone), the second set off by a line beside it (above it on a phone)
const FITS = "grid items-start gap-x-7 gap-y-4.5 md:grid-cols-2";
const FIT = "flex min-w-0 flex-col gap-2";
const FIT_2ND = "flex min-w-0 flex-col gap-2 border-line max-md:border-t max-md:pt-4 md:border-l md:pl-7";
const FIT_HEAD = "m-0 text-sm font-semibold text-ink2";             // a column's name under Details
const FACTS = "m-0 list-none p-0 text-sm text-ink2 *:py-0.5 [&_b]:text-ink";   // a column's facts, one a line
const LINE = "border-t border-line";                                 // a hairline above
// the page's two groups of sections: What the model says about you, How far to trust it
const GROUP = "mt-8.5 -mb-1.5 border-t border-line pt-3 text-xs font-semibold uppercase tracking-wider text-ink2";

// the model's status (versions, fit, ranges, checks) and its full run: NUTS sampling, then the backtest (server
// FullModelRun). While it runs the card asks /api/model_run every few seconds and redraws only itself; done() when
// a run ends (the model's files changed)
class ModelRunCard {
  run = null;            // the last /api/model_run answer
  timer = null;

  constructor(done) { this.done = done; }

  // the status tiles: the model version (stored fit / this app / code on disk), then `extra` (the checks). When it's
  // fitted to and the backtest are in the two fits card (ModelPage.fitsCard)
  statusHtml(D, extra = "") {
    const V = D.versions || {};
    const alike = V.fit === V.running && V.running === V.on_disk;
    const differ = `app v${esc(String(V.running))} · disk v${esc(String(V.on_disk))}`;
    return `<div class="tiles">
    ${tile("Version", `v${esc(String(V.fit ?? V.running ?? "?"))}`, "", alike ? "app and code alike" : differ,
      alike ? "up" : "down")}
    ${extra}
  </div>`;
  }

  // the Rebuild ranges button and its progress, where the two fits card's Ranges column has it; on its own card before any fit
  inner(D, state = "none") {
    this.run = this.run || D.run || null;
    return `<div id="mdRunCard">${this.cardHtml(state)}</div>`;
  }

  html(D) { return `<div class="card">${this.inner(D)}</div>`; }

  cardHtml(state = this.state) {
    const R = this.run;
    this.state = state;
    if (!R) return "";
    if (R.stage) {
      return `<div class="${ROW}">${SPINNER}<b>Step ${R.step} of ${R.steps}: ${esc(R.label)}</b>
      <span class="text-sm text-muted">${this.span(R.stage_elapsed)} (all: ${this.span(R.elapsed)})</span>
      <span class="flex-1"></span><button class="btn btn-sm" id="mdRunStop">Stop</button></div>
      ${R.last ? `<div class="log">${esc(R.last)}</div>` : ""}`;
    }
    const end = R.result ? `<p class="mt-2 mb-0 text-sm${R.result.ok ? "" : " text-muted"}">`
      + `Last run: ${esc(R.result.say)}</p>` : "";
    const O = R.other;
    if (O) {             // a sampling run started elsewhere (a terminal's, the weekly refresh): its progress
      const what = O.kind === "refresh" ? "The weekly ranges refresh" : "A sampling run started outside the app";
      return `<div class="${ROW}">${SPINNER}<b>${what} is going on</b>
        <span class="text-sm text-muted">${this.span(O.elapsed)} so far${O.quiet > 600 ? ` · nothing new for ${this.span(O.quiet)}` : ""}</span></div>
        ${O.line ? `<div class="log">${esc(O.line)}</div>` : ""}
        <p class="mt-1.5 mb-0 text-sm text-muted">This page updates when it ends. Stop it where it was started.</p>`;
    }
    const primary = this.state !== "ok";        // the ranges need a run: coloured; else a quiet one. Small either way
    return `<div class="${ROW}">
      <button class="btn btn-sm${primary ? " btn-primary" : ""}" id="mdRunGo"${R.busy ? " disabled" : ""}>Rebuild ranges</button>
      ${hint(RUN_TIP)}
      <span class="text-sm text-muted">${esc(R.busy || "")}</span></div>${end}`;
  }

  span(s) {             // seconds as "12 min" / "2 h 5 min"
    if (s == null) return "";
    if (s < 3600) return `${Math.max(1, Math.round(s / 60))} min`;
    return `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`;
  }

  wire() {
    $("#mdRunGo")?.addEventListener("click", () => this.start());
    $("#mdRunStop")?.addEventListener("click", () => this.stop());
    this.poll();
  }

  async start() {
    if (!await ask.confirm({title: "Rebuild the ranges?", yes: "Rebuild ranges",
      text: "A full sampling run makes new 5–95 % ranges, then the backtest checks the forecast error. It usually takes about an hour at low priority "
        + "(9 hours at most), and you can stop it any time."})) return;
    if (await api.action({action: "model_run"}, "Started: sampling, then the backtest")) this.poll();
  }

  async stop() {
    if (!await ask.confirm({title: "Stop the run?", yes: "Stop the run", no: "Keep it running",
      text: "The sampling is saved up to its last checkpoint and goes on from there next time."})) return;
    if (await api.action({action: "model_run_stop"}, "Stopping…")) this.poll();
  }

  // the run now: the card redrawn; again in a few seconds while it runs and the Model page is open
  poll() {
    clearTimeout(this.timer);
    fetch("/api/model_run", {cache: "no-store"}).then((r) => r.json()).then((j) => {
      const was = this.run?.stage || this.run?.other;
      this.run = j;
      if (was && !j.stage && !j.other) { this.done(); return; }
      const card = $("#mdRunCard");
      if (!card) return;
      card.innerHTML = this.cardHtml();
      $("#mdRunGo")?.addEventListener("click", () => this.start());
      $("#mdRunStop")?.addEventListener("click", () => this.stop());
      if (j.stage || j.other) this.timer = setTimeout(() => this.poll(), RUN_POLL_MS);
    }).catch(() => { this.timer = setTimeout(() => this.poll(), RUN_POLL_MS); });
  }
}

class ModelPage extends Page {
  // the Model page: how the physio fit is doing
  // (processed/physio_diagnostics.json, models.physio.PhysioDiagnostics): convergence of the last NUTS run, today's
  // thresholds over the draws, the model next to what you measured, and its checks (goodpush.checks: forecast error,
  // ranges checked)
  model = new Lazy("/api/model", () => { if (router.route() === "model") router.render(); });
  runCard = new ModelRunCard(() => { this.model.forget(); if (router.route() === "model") router.render(); });
  modelDur = 300;
  showEasy = new Pref("md_easy", false);       // predicted vs measured: easy rides' best powers (many, rarely all-out)
  readQ = "";                                  // threshold readings: the quantity shown ("" = the first there is)
  readFair = new Pref("md_read_fair", true);   // threshold readings with each source's learned bias taken out
  fitsMore = new Pref("md_fits_more", false);  // the two fits card's Details: open or closed as you left it

  // the last NUTS run's checks: [all passed, what failed] (none: no run)
  samplerChecks() {
    const G = this.model.data.sampling;
    if (!G) return null;
    const div = G.divergences.reduce((a, b) => a + b, 0), n = G.chains * G.draws;
    const failed = [G.r_hat > 1.01 ? "chains disagree a little" : "", G.min_ess < 400 ? "too few effective draws" : "",
      div > 0.01 * n ? "many divergences" : ""].filter(Boolean);
    return [!failed.length, failed];
  }

  runDate(d) {         // "YYYY-MM-DD HH:MM" (the run's local time) as "Nov 27, 17:00"
    const [day, time] = String(d || "").split(" ");
    return day ? niceDate(day, {day: "numeric", month: "short"}) + (time ? `, ${time}` : "") : "";
  }

  // one model, two fits (GoodPush issue 11), simple first: one line each for the best fit (today's numbers: when it
  // was made, from which data) and the ranges (the verdict, the run behind them, the Rebuild ranges button), then everything else
  // folded under Details (open or closed as you left it): how the best fit was made, what it used, a Reset link to
  // Settings; which run made the ranges on what data, its checks, the next refresh; the backtest. Older diagnostics
  // files lack fit / kind / inputs: "–"
  fitsCard() {
    const D = this.model.data, F = D.fit, G = D.sampling, B = D.backtest, V = this.rangesVerdict();
    const [label, cls] = RANGES_STATE[V.state], ck = this.samplerChecks(), short = (d) => esc(niceDate(d, {day: "numeric", month: "short"}));
    const best = `<div class="${FIT}"><h3 class="m-0">Best fit <span class="text-sm font-normal text-muted">your numbers today</span></h3>
      <p class="m-0 text-md">Updated <b>${F ? esc(this.runDate(F.made)) : short(D.day)}</b>, from your data up to ${short(D.day)}.</p>
      <p class="m-0 text-sm text-muted">Automatic after every sync or ride, in about a second.</p></div>`;
    const ranges = `<div class="${FIT_2ND}"><h3 class="m-0">Ranges <span class="text-sm font-normal text-muted">how sure it is</span></h3>
      <div class="flex flex-wrap items-baseline gap-x-3 gap-y-2"><span class="${PILL} ${tone(cls)}">${label}</span><span class="text-sm text-muted">${V.short}</span></div>
      ${this.runCard.inner(D, V.state)}</div>`;
    const behind = D.draws_day && D.day ? Math.round((new Date(D.day) - new Date(D.draws_day)) / 864e5) : null;
    const kind = G?.kind === "refresh" ? "weekly refresh" : G?.kind === "full" ? "full run" : "–";
    const I = G?.inputs;
    const bestMore = `<div class="${FIT}"><h4 class="${FIT_HEAD}">Best fit</h4>
      <ul class="${FACTS}">
        <li>Made <b>${F ? esc(this.runDate(F.made)) : "–"}</b> · ${F ? esc(FIT_KIND[F.kind] || F.kind) : "–"}${F?.seconds != null ? ` · ${fmt(F.seconds, F.seconds < 10 ? 1 : 0)} s` : ""}</li>
        ${F ? `<li class="text-muted">${fmt(F.iterations)} optimiser steps, −log posterior ${fmt(F.neg_log_post, 1)}${F.message ? ` (${/^CONVERGENCE/.test(F.message) ? "converged" : esc(F.message)})` : ""}</li>` : ""}
      </ul>
      ${this.inputsCard()}
      <p class="mt-auto mb-0 text-sm"><a href="#settings/data">Reset the model</a> in Settings, if its numbers look implausible.</p></div>`;
    const rangesMore = `<div class="${FIT_2ND}"><h4 class="${FIT_HEAD}">Ranges</h4>
      <p class="m-0 min-w-0 text-md text-ink2">${V.say}</p>
      <ul class="${FACTS}">
        ${G ? `<li>Last run <b>${esc(this.runDate(G.date))}</b> · ${kind}</li>` : ""}
        ${D.draws_day ? `<li>Data up to <b>${short(D.draws_day)}</b>${behind > 0 ? `, ${fmt(behind)} day${behind === 1 ? "" : "s"} behind the best fit` : ", the same as the best fit"}</li>` : ""}
        ${I ? `<li>${fmt(I.days)} days: ${fmt(I.efforts)} best powers, ${fmt(I.readings)} threshold readings</li>` : ""}
        ${G ? `<li>${G.chains} chains × ${fmt(G.draws)} draws · checks ${ck && ck[0] ? "passed" : "not passed"} (R-hat ${fmt(G.r_hat, 3)}, ESS ${fmt(G.min_ess)})</li>` : ""}
        <li>${this.nextRefresh()}</li>
      </ul></div>`;
    const bt = B?.date ? `Backtest of ${short(B.date)}: its 6-week forecasts of your hard days were off by ${fmt(B.mae_pct, 1)} % on average${B.n ? ` (${fmt(B.n)} days)` : ""}.`
      : "Backtest: not run yet. It follows Rebuild ranges.";
    return `<div class="card mb-1.5"><div class="${ROW} mb-2.5"><b>One model, two fits</b>${hint(FITS_TIP)}</div>
      <div class="${FITS}">${best}${ranges}</div>
      <details class="group mt-3 pt-2 ${LINE}" id="mdFitsMore"${this.fitsMore.value ? " open" : ""}><summary class="w-max py-1 text-sm font-semibold group-open:mb-2.5">Details</summary>
        <div class="${FITS}">${bestMore}${rangesMore}</div><p class="mt-3.5 mb-0 pt-2.5 text-sm text-muted ${LINE}">${bt}</p></details></div>`;
  }

  // when the weekly ranges refresh is next due (server DailyRanges.schedule: /api/model's ranges_refresh)
  nextRefresh() {
    const D = this.model.data, R = D.ranges_refresh;
    if (!R) return "Next refresh: –";
    if (!R.every_days) return "Weekly refresh: off ([physio] ranges_every_days = 0)";
    if (!D.draws_day || !R.due_on) return "Weekly refresh: after the first full run";
    const day = esc(niceDate(R.due_on, {day: "numeric", month: "short"}));
    if (R.due_on > D.day) return `Next refresh due by <b>${day}</b> (sooner if a ride moves CP, LT1 or MAP out of its range)`;
    return R.last_tried === D.day ? "A refresh was tried for today's data and didn't settle: the ranges keep their date"
      : "Refresh due now: it starts when the app is idle on your home computer";
  }

  // can the ranges be believed: one verdict for the two fits card's Ranges column (fitsCard)
  rangesVerdict() {
    const D = this.model.data, ck = this.samplerChecks(), day = D.draws_day ? esc(niceDate(D.draws_day, {day: "numeric", month: "short"})) : "";
    if (!D.draws_day) {
      return {state: "none", short: "Rebuild ranges adds them (about an hour).",
        say: "Today's numbers come from the best fit only, with no 5–95 % ranges. A sampling run adds them (usually under an hour, at low priority)."};
    }
    if (!ck) return {state: "kept", short: `From the run of ${day}.`, say: `The 5–95 % ranges are from the sampling run of ${day}.`};
    if (ck[0]) return {state: "ok", short: `From the run of ${day}; refreshed weekly.`, say: `The 5–95 % ranges are from the sampling run of ${day}, and its chains agree. They're refreshed about weekly.`};
    const why = ck[1].join(", ");
    return {state: "rough", short: `The run of ${day} didn't pass its checks.`,
      say: `The sampling run of ${day} didn't pass its checks (${esc(why)}), so read the ranges below as rough. A longer run usually settles them.`};
  }

  // how far off its forecasts have been, and did its ranges hold on held-out data: tiles beside the status
  verdictSection() {
    const D = this.model.data, cov = D.coverage;
    const used = D.backtest;
    const err = used && used.mae_pct != null ? tile("Forecast error", fmt(used.mae_pct, 1), "%", "20-min power on your hard days, up to 6 weeks ahead", "",
      "Mean error predicting your near-maximal days (20-min equivalent) of the next 6 weeks.\n• Fitted up to many past cut-offs\n• Re-made with: goodpush physio --backtest") : "";
    const e = cov?.efforts;
    const held = e && e.n ? tile("Ranges checked", fmt(100 * e.inside_90), "%", `of ${fmt(e.n)} held-out best powers inside the 90 % range${cov.current ? "" : " (an older model version)"}`,
      Math.abs(e.inside_90 - 0.9) <= 0.05 ? "up" : "down",
      `At ${cov.folds} past cut-offs: sampled on the data before, then the next six weeks' best powers and readings placed in its forecast range.\n• About 90 % inside is right${cov.readings?.n ? `\n• Threshold readings: ${fmt(100 * cov.readings.inside_90)} % of ${fmt(cov.readings.n)}` : ""}`) : "";
    return `${err}${held}`;
  }

  // the last NUTS run, folded: its pass / fail on the summary line; the charts are drawn when it opens
  samplerSection() {
    const G = this.model.data.sampling;
    if (!G) return "";
    const [ok] = this.samplerChecks();
    const div = G.divergences.reduce((a, b) => a + b, 0), n = G.chains * G.draws;
    const rows = G.slowest.map((p) => `<tr><td><code>${esc(p.name)}</code>${p.judged ? "" : ' <span class="text-muted">(not judged)</span>'}</td><td class="n">${p.ess}</td><td class="n">${fmt(p.r_hat, 3)}</td><td class="n text-sm">${p.chain_means.map((v) => fmt(v, 2)).join(" · ")}</td></tr>`).join("");
    return `<details class="fold" id="mdSampler"><summary>Sampler details: ${ok ? "passed" : "not passed yet"} <span class="text-sm text-muted">(R-hat ${fmt(G.r_hat, 3)}, ESS ${fmt(G.min_ess)})</span></summary>
    ${hint("Is the sampler's picture of the uncertainty trustworthy? Several chains from different starts: if they agree, the ranges can be believed.\n• R-hat: how much chains disagree (1.00 none; above 1.01 worth a look)\n• ESS: independent draws they're worth (a few hundred is enough)\n• Divergences: a few harmless; many in one chain = it got stuck\n• Pmax's own parameters aren't judged (sprints are outside the plan)")}
    <p class="sub">Sampling run of ${esc(this.runDate(G.date))}: ${G.chains} chains × ${G.draws} draws after ${G.warmup} warm-up steps, ${G.parameters} parameters${this.model.data.draws_day && this.model.data.day !== this.model.data.draws_day ? ` · ranges as of ${esc(niceDate(this.model.data.draws_day, {day: "numeric", month: "short"}))} (re-made about weekly); best fit up to ${esc(niceDate(this.model.data.day, {day: "numeric", month: "short"}))}` : ""}</p>
    <div class="tiles">
      ${tile("Worst R-hat", fmt(G.r_hat, 3), "", G.r_hat <= 1.01 ? "chains agree" : "chains disagree a little", G.r_hat <= 1.01 ? "up" : "down", "The largest R-hat over the judged parameters.\n• 1.00 = chains agree; aim for 1.01 or less")}
      ${tile("Smallest ESS", fmt(G.min_ess), "", G.min_ess >= 400 ? "plenty for 5–95 % ranges" : "ranges still rough", G.min_ess >= 400 ? "up" : "down", "The fewest effective independent draws of any judged parameter.")}
      ${G.divergences.length ? tile("Divergences", fmt(div), "", `${G.divergences.join(" · ")} per chain`, div <= 0.01 * n ? "up" : "down", "Steps where the sampler couldn't follow the posterior.\n• Under 1 % of draws: fine\n• Many in one chain: it explored badly") : ""}
      ${G.steps.length ? tile("Steps a draw", G.steps.join(" · "), "", `step size ${fmt(G.step_size, 3)}`, "", "Leapfrog steps per draw, per chain.\n• Alike: the chains see the same shape\n• 1023: the tree's limit") : ""}
    </div>
    <div class="card"><div class="${ROW}"><div class="legend">${hint("Each chain along the run: its log posterior (how well it explains everything) and today's CP.\n• Well mixed: they overlap like fuzzy caterpillars\n• One apart: it hasn't found the same answer")}${Array.from({length: G.chains}, (_, c) => `<span><i style="background:var(${CHAIN_COL[c % 5]})"></i>Chain ${c + 1}</span>`).join("")}</div></div>
      <div class="mt-1.5 text-sm text-muted">Log posterior</div><div id="mdTraceLp" class="chart xs"></div>
      <div class="mt-1.5 text-sm text-muted">CP today</div><div id="mdTraceCp" class="chart xs"></div></div>
    <div class="card"><div class="${ROW}"><b>Slowest parameters</b>${hint("The parameters with the fewest effective draws, with each chain's mean: one apart = where they disagree.\n• x0: starting states\n• floor / log_tau / log_effect: how training builds and fades\n• eta: week-to-week changes nothing else explains\n• bias / log_sd: each reading kind's offset and spread")}</div>
      <div class="tw mt-2"><table class="table text-sm"><thead><tr><th>Parameter</th><th class="n">ESS</th><th class="n">R-hat</th><th class="n">Chain means</th></tr></thead><tbody>${rows}</tbody></table></div>
      <div class="mt-2.5 text-sm text-muted">Effective draws, all ${G.parameters} parameters</div>${this.essBands(G)}</div>
    </details>`;
  }

  chartSampler() {
    const G = this.model.data?.sampling;
    if (!G || !$("#mdTraceLp")) return;
    const tr = G.trace, chainSeries = (k, f) => tr[k].map((y, c) => ({kind: "line", y, color: css(CHAIN_COL[c % 5]), name: `Chain ${c + 1}`, fmt: f, width: 1.2}));
    EChart.draw("mdTraceLp", {x: tr.draw, xType: "num", xLabel: (v) => `draw ${v}`, xAxis: false, yFmt: (v) => fmt(v), series: chainSeries("log_post", (v) => fmt(v, 1))});
    EChart.draw("mdTraceCp", {x: tr.draw, xType: "num", xLabel: (v) => `draw ${v}`, yFmt: (v) => v + " W", series: chainSeries("cp", (v) => fmt(v) + " W")});
  }

  // how many parameters have how many effective draws, in plain bands (from the log10 histogram's bin centres)
  essBands(G) {
    const bands = [[0, 100, "under 100", "too few: ranges unreliable", "--bad"], [100, 400, "100–400", "rough ranges", "--warn"],
      [400, 1000, "400–1,000", "enough for 5–95 % ranges", "--good"], [1000, Infinity, "1,000 or more", "plenty", "--good"]];
    const n = bands.map(([lo, hi]) => G.ess_hist.x.reduce((s, x, i) => s + (10 ** x >= lo && 10 ** x < hi ? G.ess_hist.n[i] : 0), 0));
    const top = Math.max(1, ...n);
    return `<div class="zbars notes">${bands.map(([, , label, what, col], i) => `<div class="zrow"><span>${label}</span>
      <div class="zb"><i style="width:${n[i] ? Math.max(1, n[i] / top * 100).toFixed(1) : 0}%;background:var(${col})"></i></div>
      <span class="n">${fmt(n[i])}</span><span class="text-sm text-muted">${what}</span></div>`).join("")}</div>`;
  }

  // today over the draws: one row per quantity, its median, 5-95 % range and a bar of that range (around the median)
  uncertaintySection() {
    const P = this.model.data.posterior || {}, A = this.model.data.assumed || [], assumed = Object.fromEntries(A.map((a) => [a.name, a]));
    const rows = Object.entries(MODEL_Q).filter(([k]) => P[k]).map(([k, [name, unit]]) => {
      const q = P[k], d = ["w_prime", "fade"].includes(k) ? 1 : 0;
      const a = Math.min(q.p05, q.p50 * 0.85), b = Math.max(q.p95, q.p50 * 1.15), at = (v) => (100 * (v - a) / (b - a)).toFixed(1);
      return `<tr><td>${esc(name)}${assumed[k] ? ` <span class="${BADGE} ${tone()}">assumed</span>${hint(assumed[k].why)}` : ""}</td><td class="n">${fmt(q.p50, d)} ${unit}</td>
        <td class="n">${fmt(q.p05, d)}–${fmt(q.p95, d)} ${unit}</td>${this.trendCell(k)}
        <td class="min-w-30"><div class="relative h-2.5 rounded-full bg-surface2"><i class="absolute top-0 h-full rounded-full opacity-55" style="left:${at(q.p05)}%;width:${(at(q.p95) - at(q.p05)).toFixed(1)}%;background:var(${MODEL_Q[k][2]})"></i><b class="absolute -top-0.5 -ml-px h-3.5 w-0.5 bg-ink" style="left:${at(q.p50)}%"></b></div></td></tr>`;
    }).join("");
    const other = A.filter((x) => !MODEL_Q[x.name]), ck = this.samplerChecks();
    const rough = ck && !ck[0] ? `<p class="mt-0 mb-2 text-sm text-warn">Rough: the sampling run behind these ranges didn't pass its checks (see Sampler details).</p>` : "";
    if (!rows) return this.bestFitSection();
    return `<h2>Today, with its uncertainty${hint("Where the model puts you today: median and 5-95 % range over its draws.\n• Weeks: the best fit's change over that time\n• Bar: the range around the median (track ±15 %, wider if needed)\n• Narrow: the data pin it down · wide: anywhere in there")}</h2>
  <div class="card">${rough}<div class="tw"><table class="table"><thead><tr><th>Today</th><th class="n">Median</th><th class="n">5–95 %</th><th class="n">${TREND_DAYS / 7} weeks</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>${this.movedLine()}
    ${other.length ? `<p class="mt-2 mb-0 text-sm text-muted">Assumed, not learned: ${other.map((x) => `<b>${esc(x.what)}</b> (${esc(x.short)})${hint(x.why)}`).join(" · ")}</p>` : ""}</div>`;
  }

  // before a sampling run: today's numbers from the best fit (S.physio's last day), so the verdict's "best fit only" has
  // something to point at; the ranges column says what will fill it (W′ comes in J, shown in kJ as on the Rider page)
  bestFitSection() {
    const P = S.physio, i = P?.date ? P.date.length - 1 : -1;
    const rows = Object.entries(MODEL_Q).filter(([k]) => i >= 0 && P[k] && P[k][i] != null).map(([k, [name, unit]]) =>
      `<tr><td>${esc(name)}</td><td class="n" data-label="Best fit">${k === "w_prime" ? fmt(P[k][i] / 1000, 1) : fmt(P[k][i])} ${unit}</td>
        <td class="text-sm text-muted" data-label="5–95 %">after a sampling run</td>${this.trendCell(k)}</tr>`).join("");
    return rows ? `<h2>Today, from the best fit${hint("Where the model puts you today, from its single best fit.\n• No range yet: a sampling run adds how sure it is of each number\n• Weeks: the change over that time (the model's line, not one test)\n• The same numbers as the Rider page")}</h2>
  <div class="card"><div class="tw"><table class="table stacktable kv"><thead><tr><th>Today</th><th class="n">Best fit</th><th>5–95 %</th><th class="n">${TREND_DAYS / 7} weeks</th></tr></thead><tbody>${rows}</tbody></table></div>${this.movedLine()}</div>` : "";
  }

  // the best fit's change over the last TREND_DAYS (S.physio's daily line), "" where it has no line for k
  trendCell(k) {
    const P = S.physio, v = P?.[k], i = v ? v.length - 1 : -1;
    if (i < TREND_DAYS || v[i] == null || v[i - TREND_DAYS] == null) return `<td class="n text-muted" data-label="${TREND_DAYS / 7} weeks"></td>`;
    const kj = k === "w_prime", d = (v[i] - v[i - TREND_DAYS]) / (kj ? 1000 : 1), unit = MODEL_Q[k][1];
    const say = Math.abs(d) < (kj ? 0.05 : 0.5) ? `±0 ${unit}` : `${d > 0 ? "+" : "−"}${fmt(Math.abs(d), kj ? 1 : 0)} ${unit}`;
    return `<td class="n" data-label="${TREND_DAYS / 7} weeks">${say}</td>`;
  }

  // what the latest rides moved: today's best fit against the one before the newest data day (PhysioDiagnostics.previous)
  movedLine() {
    const B = this.model.data.best, prev = this.model.data.previous;
    if (!B || !prev?.best) return "";
    const ks = Object.keys(MODEL_Q).filter((k) => B[k] != null && prev.best[k] != null && k !== "pmax");
    if (!ks.length) return "";
    const big = ks.filter((k) => Math.abs(B[k] / prev.best[k] - 1) > MOVED_BIG);
    const one = (k) => { const d = B[k] - prev.best[k], kj = k === "w_prime";
      return `${esc(MODEL_Q[k][0].split(" (")[0])} ${Math.abs(d) < (kj ? 0.05 : 0.5) ? "±0" : (d > 0 ? "+" : "−") + fmt(Math.abs(d), kj ? 1 : 0)} ${MODEL_Q[k][1]}`; };
    return `<p class="mt-2 mb-0 text-sm text-muted">Since the fit of ${esc(niceDate(prev.day, {day: "numeric", month: "short"}))}, the latest rides moved: ${ks.map(one).join(" · ")}${hint("Today's best fit against the one before your newest rides.\n• A few watts: normal, each ride adds a little\n• More than " + MOVED_BIG * 100 + " % from a ride or two: worth checking that ride's power")}</p>`
      + (big.length ? `<p class="mt-1 mb-0 text-sm text-warn">${big.map((k) => esc(MODEL_Q[k][0].split(" (")[0])).join(" and ")} moved more than ${MOVED_BIG * 100} % on the latest rides: worth a look at their power (a wrong reading can be marked on the Ride page).</p>` : "");
  }

  // what the fit was given (PhysioDiagnostics.inputs; set_aside by the server from metrics.power_check)
  inputsCard() {
    const I = this.model.data.inputs;
    if (!I) return "";
    const A = I.set_aside || {}, aside = (A.marked || 0) + (A["heart rate"] || 0);
    const asideSay = aside ? `Power set aside on ${[A.marked ? `${A.marked} ride${A.marked > 1 ? "s" : ""} you marked` : "", A["heart rate"] ? `${A["heart rate"]} ride${A["heart rate"] > 1 ? "s" : ""} where heart rate didn't match it` : ""].filter(Boolean).join(" and ")}.`
      : "No ride's power was set aside.";
    return `<div class="pt-2 ${LINE}"><div class="${ROW}"><b class="text-sm">What it used</b>${hint("What the model was fitted to.\n• Best powers: each ride's best at several durations\n• Threshold readings: alpha1, ramp tests, an FTP you entered\n• Set aside: power the power check found wrong (yours to mark on the Ride page, or Settings > Importing); those rides still count for time and heart rate")}</div>
    <p class="mt-1 mb-0 text-sm">${fmt(I.days)} days from ${esc(niceDate(I.first_day, {day: "numeric", month: "short", year: "numeric"}))} (${fmt(I.ride_days)} with riding, ${fmt(I.hours)} h): ${fmt(I.efforts)} best powers and ${fmt(I.readings)} threshold readings. ${asideSay}</p></div>`;
  }

  // how fresh each threshold's readings are, and what would add one (the readings of the last two years)
  readingsFresh() {
    const R = this.model.data.readings, day = this.model.data.day;
    if (!R || !day) return "";
    const of = Object.fromEntries(R.sources.map((s) => [s.name, s.quantity])), ms = (v) => new Date(v + "T12:00:00").getTime();
    const ago = (n) => n < 14 ? `${n} day${n === 1 ? "" : "s"} ago` : n < 70 ? `${Math.round(n / 7)} weeks ago` : `${Math.round(n / 30.4)} months ago`;
    const last = this.readQuantities().filter((q) => q === "lt1" || q === "cp").map((q) => {
      const ix = R.source.map((n, i) => of[n] === q ? i : -1).filter((i) => i >= 0);
      if (!ix.length) return [q, null];
      const i = ix.reduce((a, b) => (R.date[b] > R.date[a] ? b : a));
      return [q, Math.round((ms(day) - ms(R.date[i])) / 864e5), R.source[i], R.date[i]];
    });
    if (!last.length) return "";
    const stale = last.filter(([, n]) => n == null || n > FRESH_DAYS).map(([q]) => READ_LINE[q][0]);
    return `<p class="mt-2.5 mb-0 text-sm text-muted">Latest: ${last.map(([q, n, src, d]) => n == null ? `${READ_LINE[q][0]} none in two years`
      : `${READ_LINE[q][0]} ${esc(niceDate(d, {day: "numeric", month: "short"}))} (${ago(n)}, ${esc(readName(src))})`).join(" · ")}</p>`
      + (stale.length ? `<p class="mt-1 mb-0 text-sm">No ${stale.join(" or ")} reading in the last ${FRESH_DAYS / 7} weeks: a ramp test would add a fresh one, and pins the model's ${stale.join(" and ")} more than rides do.</p>` : "");
  }

  // the fit's parameters bar the weekly noise (PhysioDiagnostics.parameters), folded, under plain group headings: the
  // best fit, its 5-95 % over the draws, the prior, and how far the data moved it from the prior (in prior sds)
  parametersSection() {
    const P = this.model.data.parameters;
    if (!P?.length) return "";
    const draws = P.some((p) => p.p05 != null);
    const moved = (p) => { const d = (p.value - p.prior) / p.prior_sd;
      return Math.abs(d) < 0.5 ? '<span class="text-muted">≈ prior</span>' : `${d > 0 ? "+" : "−"}${fmt(Math.abs(d), 1)} sd`; };
    let group = "";
    const rows = P.map((p) => {
      const head = p.group !== group ? `<tr><th class="pt-3 font-semibold" colspan="5">${esc(p.group)}</th></tr>` : "";
      group = p.group;
      return `${head}<tr><td><code>${esc(p.name)}</code>${p.of ? ` <span class="text-sm text-muted">${esc(readName(p.of))}</span>` : ""}</td>
        <td class="n" data-label="Best fit">${fmt(p.value, 2)}</td>
        <td class="n" data-label="5–95 %">${p.p05 == null ? "–" : `${fmt(p.p05, 2)} – ${fmt(p.p95, 2)}`}</td>
        <td class="n" data-label="Prior">${fmt(p.prior, 2)} ± ${fmt(p.prior_sd, 2)}</td>
        <td class="n" data-label="From the prior">${moved(p)}</td></tr>`;
    }).join("");
    return `<details class="fold" id="mdParams"><summary>Fit parameters <span class="text-sm text-muted">(${fmt(P.length)}, the weekly changes left out)</span></summary>
    ${hint("The model's own numbers, on its own scale (logs and log-odds, as the sampler works with them).\n• Best fit: the single most likely value\n• 5–95 %: over the sampling run's draws" + (draws ? "" : " (none yet)") + "\n• Prior: where the model starts (mean ± sd) before your data\n• From the prior: how far your data moved it, in prior sds (≈ prior: barely, so mostly an assumption)")}
    <div class="card"><div class="tw"><table class="table stacktable kv text-sm"><thead><tr><th>Parameter</th><th class="n">Best fit</th><th class="n">5–95 %</th><th class="n">Prior</th><th class="n">From the prior</th></tr></thead><tbody>${rows}</tbody></table></div></div>
    </details>`;
  }

  fatigueAssumed() {    // the fit couldn't learn what fatigue costs on the day (models.physio.PhysioDiagnostics.assumed)
    return (S.physio?.assumed || []).some((a) => a.name === "log_s_f");
  }

  fatigueSection() {
    const P = S.physio;
    if (!P || !P.fatigue) return "";
    return `<h2>Fatigue${hint("Your recent hours at CP, fading over ~10 days.\n• Lowers what you can do on the day, not your fitness\n• Slows how fast training turns into fitness\n" + (this.fatigueAssumed() ? "• Its cost on the day is assumed: you ride all-out efforts fresh, so rides can't show it\n" : "• Its cost on the day is learned from your history\n") + "• The plan backs off when more fatigue costs more than it gains, and stays within 10 % above your highest so far")}</h2>
  <div class="card"><div class="legend"><span><i class="bg-s2"></i>Model fatigue</span>${this.fatiguePlanned() ? '<span><i class="dash border-s2"></i>Planned</span>' : ""}${P.fatigue_cap ? '<span><i class="dash border-muted"></i>Your highest so far</span>' : ""}</div>
    <div id="mdFatigue" class="chart sm"></div></div>`;
  }

  fatiguePlanned() {    // the plan's forecast reaches past the model's last day (else the legend has no dashed line to name)
    const P = S.physio, last = P.date[P.date.length - 1];
    return (P.forecast?.date || []).some((x) => x > last);
  }

  chartFatigue() {      // the model's fatigue, then the plan's forecast (dashed); opens on the last year
    const P = S.physio;
    if (!P || !P.fatigue || !$("#mdFatigue")) return;
    const F = P.forecast || {date: []}, d = P.date, last = d[d.length - 1];
    const fut = F.date.map((x, i) => [x, i]).filter(([x]) => x > last);
    const x = d.concat(fut.map(([q]) => q)), ms = (q) => new Date(q + "T12:00:00").getTime(), f1 = (v) => fmt(v, 1);
    const ahead = d.map((_, i) => (i === d.length - 1 ? P.fatigue[i] : null)).concat(fut.map(([, i]) => F.fatigue[i]));
    TimeWindow.of("mdFatigue").showLast(365, ms(last), ms(x[x.length - 1]), 365);
    const now = P.fatigue[d.length - 1], top = Math.max(...P.fatigue.filter((v) => v != null));
    EChart.draw("mdFatigue", {x, xType: "date", yFmt: f1, scrollbar: true, yName: "Recent hours at CP",
      label: `Model fatigue over time, in recent hours at CP: ${fmt(now, 1)} now, ${fmt(top, 1)} at its highest.`, vline: fut.length ? ms(last) : null, planFrom: ms(last), hline: P.fatigue_cap, series: [
      {kind: "line", y: P.fatigue.concat(fut.map(() => null)), color: css("--s2"), name: "Fatigue", fmt: f1},
      {kind: "line", y: ahead, color: css("--s2"), dash: true, name: "Fatigue, planned", planned: true, fmt: f1}]});
  }

  // what each kind of riding did for you (models.physio.TrainingResponse; moved from the Rider page), folded
  ridingSection() {
    const R = S.response;
    if (!R || !R.workouts) return "";
    const E = R.effects || {}, src = R.sources || {}, hw = src.hours_week || {}, ex = R.experience || {}, dw = riderPage.domainWatts();
    const PARTS = [["f_e", "LT1, closer to 1-h power"], ["f_t", "CP, closer to MAP"], ["map", "MAP (5-min power)"]];   // threshold order
    const vs = (r) => r == null ? "" : `<div class="text-sm text-muted">${r >= 1.5 ? `${fmt(r, 1)}× assumed` : r <= 0.67 ? `${fmt(r, 2)}× assumed` : "≈ as assumed"}</div>`;
    const share = (d, k) => {
      const v = src[k]?.[d], r = E[d]?.trains?.[k];
      if (v == null && r == null) return `<td class="text-sm text-muted">doesn't train it</td>`;
      return `<td><div class="bar sm"><i style="width:${((v || 0) * 100).toFixed(0)}%;background:var(${DOMAIN[d][0]})"></i></div>
      <div class="text-sm"><b>${fmt((v || 0) * 100)} %</b> of the gain</div>${vs(r)}</td>`;
    };
    const rows = DOMAIN_ORDER.filter((d) => E[d]).map((d) => `<tr><td>${riderPage.swatch(d)}<b>${esc(DOMAIN[d][1])}</b>${dw[d] ? `<div class="text-sm text-muted">${dw[d]}</div>` : ""}</td>
      <td class="n" data-label="Hours a week">${fmt(hw[d], 1)} h<div class="text-sm text-muted">${fmt(ex[d])} h in 2 years</div></td>
      ${PARTS.map(([k, n]) => share(d, k).replace("<td", `<td data-label="${n}"`)).join("")}</tr>`).join("");
    return `<h3 class="mt-5.5">What each kind of riding did for you (last 12 months)${hint("Each kind of riding: your hours a week and its share of each gain (how much you rode × how well it trains that part). A column adds up to 100 %.\n• Below a share: how well it trains that part vs the model's prior\n• \"≈ as assumed\": your data barely changed it (an assumption, not a finding)\n• LT1 closer to 1-h power: how high easy riding reaches\n• CP closer to MAP: how much of it you can sustain\n• MAP: 5-minute power, the ceiling")}</h3>
  <div class="card"><div class="tw"><table class="table stacktable"><thead><tr><th>Riding</th><th class="n">Hours a week</th>${PARTS.map(([, n]) => `<th class="min-w-32.5">${n}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div></div>`;
  }

  html() {
    if (!this.model.data) { this.model.load(); return `<h1>The model</h1><p class="text-muted">Loading…</p>`; }
    if (!this.model.data.day) {
      return `<h1>The model</h1><div class="card">No model diagnostics yet: they're written with the next fit `
        + `(<code>goodpush physio</code>, or the app's next update).</div>${this.runCard.html(this.model.data)}`;
    }
    const R = this.model.data.readings || {sources: []};
    const src = R.sources.filter((s) => s.n).map((s) => `<tr><td>${esc(readName(s.name))}</td><td data-label="Measures">${esc(s.quantity.toUpperCase())}${s.bound ? " (cap)" : ""}</td><td class="n" data-label="Count">${s.n}</td><td class="n" data-label="Bias">${s.bias_pct > 0 ? "+" : ""}${fmt(s.bias_pct, 1)} %</td><td class="n" data-label="Spread">${s.sd_pct == null ? "–" : "±" + fmt(s.sd_pct, 1) + " %"}</td></tr>`).join("");
    const used = this.readQuantities(), q = used.includes(this.readQ) ? this.readQ : used[0];
    return `<h1>The model${hint("Can you trust the physiology model behind the Rider page and the plan?\n• Can its ranges be believed\n• How far off its forecasts have been\n• How sure it is of today's numbers\n• Its predictions next to what you rode and measured\nOne rider, observational: a check, not proof.")}</h1>
  <p class="sub">${this.versionLine()} · fitted to your data up to ${esc(niceDate(this.model.data.day, {day: "numeric", month: "short", year: "numeric"}))}. <a href="#rider">← Rider</a> · <a href="${GUIDE}model/overview.html" target="_blank" rel="noopener">How the model works ↗</a></p>
  ${this.versionWarning()}
  ${this.fitsCard()}
  <p class="${GROUP}">What the model says about you</p>
  ${this.uncertaintySection()}
  ${this.fatigueSection()}
  ${this.trainingSection()}
  ${this.ridingSection()}
  <p class="${GROUP}">How far to trust it</p>
  <h2>Status${hint(STATUS_TIP)}</h2>
  ${this.runCard.statusHtml(this.model.data, this.verdictSection())}
  ${this.samplerSection()}
  ${this.parametersSection()}
  <h2>Predicted vs observed${hint("The model's all-out power on the day (fatigue included) against each ride's best, last year.\n• All-out efforts: on the line · most rides: below it\n• Well above the line: efforts the model didn't think you could do\n• Easy rides hidden unless you show them")}</h2>
  <div class="card"><div class="${ROW}"><div class="legend" id="mdKindLegend">${this.kindLegend()}</div>
    <span class="flex-1"></span><div class="join"><button id="mdEasy" class="btn join-item${this.showEasy.value ? " btn-active" : ""}" title="Show easy rides' best powers too">Easy rides</button></div>
    <div class="join" id="mdDur">${[60, 300, 1200].map((d) => `<button data-s="${d}" class="btn join-item${d === this.modelDur ? " btn-active" : ""}">${d / 60} min</button>`).join("")}<button data-s="0" class="btn join-item${this.modelDur === 0 ? " btn-active" : ""}">All</button></div></div>
    <div id="mdEffort" class="chart"></div><p id="mdEffortSay" class="mt-1.5 mb-0 text-sm text-muted"></p></div>
  ${used.length ? `<h2>Threshold readings${hint("Each reading (alpha1, ramp tests, heart-rate estimates, FTP you entered) next to the model's line for what it measures.\n• Each kind has its own learned offset (bias) and spread\n• Bias removed: each reading divided by its kind's offset, so it can be compared with the line\n• As read: the raw numbers\n• Ramp-test readings are caps: the threshold can sit below, not above")}</h2>
  <div class="card"><div class="${ROW}"><div class="legend" id="mdReadLegend"></div><span class="flex-1"></span>
    <div class="join" id="mdReadFair"><button data-f="1" class="btn join-item${this.readFair.value ? " btn-active" : ""}">Bias removed</button><button data-f="0" class="btn join-item${this.readFair.value ? "" : " btn-active"}">As read</button></div>
    <div class="join" id="mdReadQ">${used.map((k) => `<button data-q="${k}" class="btn join-item${k === q ? " btn-active" : ""}">${READ_LINE[k][0]}</button>`).join("")}</div></div>
    <div id="mdRead" class="chart"></div>
    <div class="tw mt-2.5"><table class="table stacktable kv text-sm"><thead><tr><th>Reading</th><th>Measures</th><th class="n">Count</th><th class="n">Bias${hint("How far this kind of reading sits from the model on average (+ = reads high).")}</th><th class="n">Spread${hint("How noisy this kind of reading is: its typical difference from the model, after the bias.")}</th></tr></thead><tbody>${src}</tbody></table></div>${this.readingsFresh()}</div>` : ""}`;
  }

  // the model version: of the stored fit, of the code this app runs, of the code on disk (models.physio.PhysioRun)
  versionLine() {
    const V = this.model.data.versions || {};
    return `Model <b>v${esc(String(V.fit ?? V.running ?? "?"))}</b>`;
  }

  versionWarning() {   // they should all be one: an app on older code than the disk refits nothing until restarted
    const V = this.model.data.versions || {};
    const say = V.running != null && V.on_disk != null && V.running !== V.on_disk
      ? `This app runs model v${V.running}, the code on disk is v${V.on_disk}: restart the app. Until then it doesn't refit (a refit would write the old model over the fit).`
      : V.fit != null && V.running != null && V.fit !== V.running
        ? `The stored fit is model v${V.fit}, this app runs v${V.running}: the next update refits it; ranges need a new run (goodpush physio --nuts ...).`
        : "";
    return say ? `<div class="card bg-warn-bg text-warn">${esc(say)}</div>` : "";
  }

  kindLegend() {
    return Object.entries(KIND_COL).filter(([k]) => k !== "easy" || this.showEasy.value).map(([, [n, c, sh]]) => `<span><b class="mr-1.25 text-2xs leading-none" style="color:var(${c})" aria-hidden="true">${SHAPE_GLYPH[sh]}</b>${n}</span>`).join("")
      + '<span><i class="dash border-muted"></i>Observed = predicted</span>';
  }

  // the quantities with readings (LT1 | CP | MAP | FTP order), for the readings chart's buttons
  readQuantities() {
    const R = this.model.data.readings || {sources: []}, have = new Set(R.sources.filter((s) => s.n).map((s) => s.quantity));
    return Object.keys(READ_LINE).filter((k) => have.has(k));
  }

  trainingSection() {
    const T = this.model.data.training || {};
    const tiles = Object.entries(MODEL_Q).filter(([k]) => T[k] && T[k].share != null).map(([k, [name]]) => {
      const t = T[k], flat = t.training_change_pct < 0.6 * t.change_pct;
      const share = t.share_besides_level ?? t.share;        // the slow change over the years apart (model v18)
      const say = t.corr != null && t.corr >= 0.5 && flat ? "gains and losses at the right times, but too small"
        : share >= 0.5 ? "training accounts for most of the change" : share < 0.2 ? "training explains little of the change" : "training explains part of the change";
      const together = t.corr == null ? "" : ` The two rise and fall together ${fmt(t.corr, 2)} (1 = always).`;
      const level = t.level_pct >= 0.5 ? ` Apart from that, it changed slowly over the years by about ${fmt(t.level_pct, 1)} % `
        + "(typical size) in ways your training doesn't explain - age, health, life." : "";
      return tile(name, fmt(100 * Math.max(share, 0)), "% from training", say, share < 0.2 ? "down" : flat || share < 0.5 ? "mid" : "up",
        `Over ${T.days / 7}-week stretches your ${name} typically moved ${fmt(t.change_pct, 1)} % (from your rides `
        + `and tests). Predicted from your training alone it moves ${fmt(t.training_change_pct, 1)} %.${together}${level}`);
    }).join("");
    const tip = "How well your training alone predicts your thresholds.\n"
      + "• % from training: share of each threshold's ups and downs it predicts\n"
      + "• Slow change over the years: kept apart (age, health, life)\n"
      + "• The rest: changes seen in your rides and tests that training doesn't account for\n"
      + "• \"Right times, but too small\": it predicts when you gain or lose, but less than really happened\n"
      + "• Then the plan's forecast likely understates your change too\n"
      + "One rider, observational: a check on the model.";
    return tiles ? `<h2>What training explains${hint(tip)}</h2><div class="tiles">${tiles}</div>` : "";
  }

  chartEfforts() {
    const E = this.model.data.efforts;
    if (!E || !$("#mdEffort")) return;
    const pick = E.s.map((s, i) => (!this.modelDur || s === this.modelDur) ? i : -1).filter((i) => i >= 0)
      .filter((i) => this.showEasy.value || E.kind[i] !== "easy");
    $("#mdEffortSay").textContent = this.effortSay(pick);
    if (!pick.length) return;
    // both axes over one range (watts on both), so "observed = predicted" runs corner to corner
    const all = pick.flatMap((i) => [E.predicted[i], E.observed[i]]), pad = 0.04 * (Math.max(...all) - Math.min(...all) || 50);
    const span = Math.max(...all) - Math.min(...all) + 2 * pad, tick = [10, 20, 25, 50, 100, 200].find((t) => span / t <= 7) || 500;
    const lo = Math.floor((Math.min(...all) - pad) / tick) * tick, hi = Math.ceil((Math.max(...all) + pad) / tick) * tick;
    EChart.draw("mdEffort", {x: [lo, hi], xType: "num", xDomain: [lo, hi], yDomain: [lo, hi], tick,
      xName: "Predicted: the model's all-out power that day", yName: "Observed",
      xLabel: (v) => `model ${fmt(v)} W`, xTickFmt: (v) => fmt(v) + " W", yFmt: (v) => v + " W",
      label: `Each ride's best against the model's prediction, ${pick.length} efforts: ${pick.filter((i) => E.observed[i] > E.predicted[i] * 1.03).length} clearly above the prediction, ${pick.filter((i) => E.observed[i] >= E.predicted[i] * 0.97).length} at or above it.`,
      series: [...Object.entries(KIND_COL).map(([k, [n, c, sh]]) => {    // the dots first: hover follows the first series
          const ix = pick.filter((i) => E.kind[i] === k);
          return {kind: "dots", shape: sh, r: k === "easy" ? 2 : 3, x: ix.map((i) => E.predicted[i]), y: ix.map((i) => E.observed[i]), color: css(c), name: n, fmt: (v) => fmt(v) + " W"};
        }).filter((q) => q.x.length),
        {kind: "line", x: [lo, hi], y: [lo, hi], color: css("--muted"), dash: true, width: 1, range: false, name: ""}]});
  }

  // the scatter in one sentence: how many beat the prediction, and how close the closest-to-all-out efforts come
  effortSay(pick) {
    const E = this.model.data.efforts, at = this.modelDur ? `At ${this.modelDur / 60} min` : "At every length";
    if (!pick.length) return "";
    const r = pick.map((i) => E.observed[i] / E.predicted[i]).sort((a, b) => b - a);
    const above = r.filter((v) => v > 1.03).length, top = r.slice(0, Math.min(5, r.length)), mid = top[Math.floor(top.length / 2)] - 1;
    const near = Math.abs(mid) < 0.005 ? "right on the line" : `a median ${fmt(Math.abs(100 * mid))} % ${mid > 0 ? "above" : "below"} it`;
    return `${at}, last year: ${above} of ${pick.length} efforts beat the prediction by more than 3 %. Your ${top.length} closest to all-out sit ${near}.`;
  }

  // one quantity: its model line and the readings of the sources that measure it (dots never in the line's colour)
  chartReadings() {
    const R = this.model.data.readings, used = this.readQuantities();
    if (!R || !used.length || !$("#mdRead")) return;
    const q = used.includes(this.readQ) ? this.readQ : used[0], [qName, qCol] = READ_LINE[q];
    const of = Object.fromEntries(R.sources.map((s) => [s.name, s.quantity]));
    const names = [...new Set(R.source)].filter((n) => of[n] === q), cols = DOT_COL.filter((c) => c !== qCol);
    const D = R.model, ms = (v) => new Date(v + "T12:00:00").getTime(), fair = this.readFair.value;
    const bias = Object.fromEntries(R.sources.map((s) => [s.name, 1 + (s.bias_pct || 0) / 100]));
    const seen = (n, i) => fair ? R.observed[i] / bias[n] : R.observed[i];
    $("#mdReadLegend").innerHTML = `<span><i style="background:var(${qCol})"></i>Model ${qName}</span>` +
      names.map((n, j) => `<span><i class="dot" style="background:var(${cols[j % cols.length]})"></i>${esc(readName(n))}</span>`).join("");
    const nRead = names.reduce((a, n) => a + R.source.filter((x) => x === n).length, 0), lastQ = (D[q] || []).at(-1);
    EChart.draw("mdRead", {x: D.date, xType: "date", yFmt: (v) => v + " W",
      label: `The model's ${qName} over time, ${fmt(lastQ)} W now, with ${nRead} readings${fair ? ", each with its kind's bias removed" : ""}.`, series: [
      {kind: "line", y: D[q] || [], color: css(qCol), name: `Model ${qName}`, fmt: (v) => fmt(v) + " W", width: 1.6},
      ...names.map((n, j) => { const ix = R.source.map((s, i) => s === n ? i : -1).filter((i) => i >= 0);
        return {kind: "dots", r: 3, x: ix.map((i) => ms(R.date[i])), y: ix.map((i) => seen(n, i)), color: css(cols[j % cols.length]),
          name: readName(n) + (fair && Math.abs(bias[n] - 1) >= 0.005 ? ", bias removed" : ""), fmt: (v) => fmt(v) + " W"}; })]});
  }

  chartModel() {
    if (!this.model.data || !this.model.data.day) return;
    this.chartEfforts();
    this.chartReadings();
    this.chartFatigue();
    if ($("#mdSampler")?.open) this.chartSampler();
  }

  wire() {
    this.runCard.wire();
    $("#mdFitsMore")?.addEventListener("toggle", (e) => this.fitsMore.set(e.target.open));
    requestAnimationFrame(() => { this.chartModel(); });
    new Segmented("#mdDur", (b) => { this.modelDur = Number(b.dataset.s); this.chartEfforts(); });
    new Segmented("#mdReadQ", (b) => { this.readQ = b.dataset.q; this.chartReadings(); });
    new Segmented("#mdReadFair", (b) => { this.readFair.set(b.dataset.f === "1"); this.chartReadings(); });
    $("#mdEasy")?.addEventListener("click", (e) => {
      this.showEasy.set(!this.showEasy.value);
      e.target.classList.toggle("btn-active", this.showEasy.value);
      $("#mdKindLegend").innerHTML = this.kindLegend();
      this.chartEfforts();
    });
    $("#mdSampler")?.addEventListener("toggle", (e) => { if (e.target.open) requestAnimationFrame(() => this.chartSampler()); });
  }
}
export const modelPage = new ModelPage();
