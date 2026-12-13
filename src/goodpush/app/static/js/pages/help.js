// Help & feedback (HelpPage): the beta notice, GitHub's issue forms (version and kind of computer filled in), riding a
// session indoors (#help/indoor) and outdoors (#help/outdoor), reading a ride and a session (#help/read), the guide.
import {Page} from "./page.js";
import {S} from "../api.js";
import {esc} from "../util.js";
import {router} from "../main.js";

const REPO = "https://github.com/GoodPush/GoodPush";      // privacy: ok (the project's public home, not a rider)
export const GUIDE = "https://goodpush.github.io/GoodPush/";     // privacy: ok (the project's guide)
// The page is styled with Tailwind utilities (styles/README.md). An issue form's row: its button beside what it's for
// (one above the other on a phone)
const ACTION_ROW = "grid grid-cols-[240px_1fr] items-center gap-3.5 border-b border-line py-2 max-md:grid-cols-1 max-md:gap-1.5";
const LIST = "m-0 flex flex-col gap-1.5 pl-4.5";
const STEPS = "m-0 flex flex-col gap-1.5 pl-5 list-decimal";
const ANCHORS = ["indoor", "outdoor", "read"];        // #help/<anchor>: the page opens at that section

class HelpPage extends Page {
  // a GitHub issue form (.github/ISSUE_TEMPLATE/<form>.yml) with what the app knows filled in: its version and the
  // kind of computer, nothing else; GitHub shows it all before anything is posted
  issueUrl(form) {
    const q = new URLSearchParams({template: `${form}.yml`}), v = S.about?.version;
    if (v) q.set("version", v);
    if (form === "bug_report") q.set("computer", this.computer());
    return `${REPO}/issues/new?${q}`;
  }

  computer() {   // the operating system from the browser, and how GoodPush was installed
    const ua = navigator.userAgent;
    const os = /Android/.test(ua) ? "Android" : /iPhone|iPad/.test(ua) ? "iPhone / iPad" : /Windows/.test(ua) ? "Windows"
      : /Mac OS X/.test(ua) ? "macOS" : /Linux/.test(ua) ? "Linux" : "";
    return [os, S.about?.installed ? "installed app" : "from source"].filter(Boolean).join(", ");
  }

  action(form, label, primary, text) {
    return `<div class="${ACTION_ROW}"><a class="btn${primary ? " btn-primary" : ""}" href="${esc(this.issueUrl(form))}" target="_blank" rel="noopener">${esc(label)}</a>
      <span class="text-sm">${text}</span></div>`;
  }

  // riding a planned session on a smart trainer (#help/indoor, from the setup checklist)
  indoor() {
    return `<h2 id="indoor" class="scroll-mt-16">Riding a session indoors</h2>
  <div class="grid gap-3 md:grid-cols-2 *:mt-0!">
    <div class="card text-sm"><h3 class="mt-0">With goodpush's ride window</h3>
      <p class="mt-0">A smart trainer holds each step's watts for you (ERG), over ANT+ (a USB stick) or Bluetooth.</p>
      <ol class="${STEPS}">
        <li>Trainer on, and your heart-rate strap; this computer near the bike.</li>
        <li>On <a href="#today">Today</a>, press <b>▶ Ride it now</b> under the session. A small bar opens and stays on top of
          everything, so you can watch something while you ride.</li>
        <li>The first time it asks which trainer and sensors to use; it remembers them.</li>
        <li>Start pedalling: the session starts and the trainer sets the watts. Each step shows its cue as it starts, then what comes next.</li>
        <li><b>−</b> / <b>+</b> on the bar (or the up / down keys) make it 1 % easier or harder. Right-click for pause, skip a
          step, the trainer's mode (ERG, resistance, slope) and finish.</li>
        <li>Finish: <b>Save</b> adds the ride to your rides, linked to the session, and the plan updates. The ride's page has <b>Send to Strava</b>.</li>
      </ol>
      <p class="mb-0 text-muted">Free rides, the bar's look and your bike's weight: Settings → Riding.</p></div>
    <div class="card text-sm"><h3 class="mt-0">With another app</h3>
      <ul class="${LIST}">
        <li><b>Zwift, Incyclist, TrainingPeaks, MyWhoosh</b>: the session's <b>Zwift / Incyclist file</b> (on Today, or the
          day on the Calendar) imports as a workout.</li>
        <li><b>Incyclist</b> can get every planned session by itself: <a href="#settings/incyclist">Settings → Incyclist</a>.</li>
        <li><b>Zwift or MyWhoosh through intervals.icu</b>: goodpush sends the plan to intervals.icu, which passes it on
          (<a href="#settings/icu">Settings → intervals.icu</a>).</li>
        <li>The ride comes back with the next update from Garmin or intervals.icu, or drop its file into the app.</li>
      </ul></div>
  </div>`;
  }

  // riding a planned session on the road with a bike computer (#help/outdoor, from the setup checklist)
  outdoor() {
    return `<h2 id="outdoor" class="scroll-mt-16">Riding a session outdoors</h2>
  <div class="grid gap-3 md:grid-cols-2 *:mt-0!">
    <div class="card text-sm"><h3 class="mt-0">Get it onto your bike computer</h3>
      <ul class="${LIST}">
        <li><b>Through intervals.icu</b> (easiest, every session by itself): goodpush sends the next two weeks to your
          intervals.icu calendar; connect your Garmin or Wahoo there and switch on sending planned workouts
          (<a href="#settings/icu">Settings → intervals.icu</a>). The day's session then shows on the device.</li>
        <li><b>By hand</b>: the session's <b>Workout (.fit)</b> button (on Today, or the day on the Calendar). On a Garmin, copy
          it over USB into the <code>Garmin/NewFiles</code> folder; it shows under Training → Workouts.</li>
        <li>No bike computer for workouts? The steps on Today are short enough to note down: each step's watts and time.</li>
      </ul></div>
    <div class="card text-sm"><h3 class="mt-0">On the road</h3>
      <ul class="${LIST}">
        <li>Ride to the watts on your power meter; without one, to the heart rate and how hard it feels for that step.</li>
        <li>Put the hard steps where the road lets you hold them: a flat stretch or a steady climb, away from junctions.</li>
        <li>Traffic, lights or a hill in the way: hold the effort, not the exact watts. A step cut short is fine.</li>
        <li>Easy rides stay easy: on a climb, change down rather than going over the step's watts.</li>
        <li>Afterwards the ride comes in with the next update from Garmin or intervals.icu and is matched to that day's session.</li>
      </ul></div>
  </div>`;
  }

  // how to read a ride you've done and a session you're about to ride (#help/read, from the setup checklist)
  reading() {
    return `<h2 id="read" class="scroll-mt-16">Reading a ride and a session</h2>
  <div class="grid gap-3 md:grid-cols-2 *:mt-0!">
    <div class="card text-sm"><h3 class="mt-0">After a ride</h3>
      <p class="mt-0">Open it from <a href="#rides">Rides</a>, or from its day on Today or the Calendar.</p>
      <ul class="${LIST}">
        <li><b>Training load (TSS)</b> and <b>Intensity (IF)</b>: what it cost, against your FTP. Close to the planned session's TSS: you rode it as meant.</li>
        <li><b>Intervals</b>: the efforts it found, each with its watts, % of your critical power and heart rate.</li>
        <li><b>Heart rate</b>: on a steady ride, an <b>HR drift</b> under about 5 % is usually read as comfortably aerobic; a big drift on an easy ride can be heat, too little food or fatigue.</li>
        <li><b>Power curve</b>: the ride's bests against your last 90 days. A new best lifts your numbers on Rider, so check it's real.</li>
        <li><b>Power looks wrong?</b> A spike or a meter dropping out: <b>Power is wrong</b> at the top sets it aside; its time and heart rate still count.</li>
        <li>A <b>test</b> (ramp, LSCT) gets its own card, and what the model learned from it.</li>
      </ul></div>
    <div class="card text-sm"><h3 class="mt-0">Before a session</h3>
      <p class="mt-0">Today shows today's; click any day on the <a href="#calendar">Calendar</a> for its session.</p>
      <ul class="${LIST}">
        <li><b>The line under the title</b>: kind, time, TSS and the FTP its watts come from.</li>
        <li><b>The profile and steps</b>: each step's watts and time. The line under them says what the session is for.</li>
        <li><b>A ⚠ line</b>: goodpush changed it from that morning's sleep, HRV and resting HR, or your recent load, and says why.</li>
        <li><b>Easier / harder</b> (on the Calendar) moves it a step, if you know better how you feel.</li>
        <li>After: a ride that day is matched to it by itself (or drag the ride onto it on the Calendar); <b>Skipped</b> if you didn't ride it.</li>
        <li><b>Plan update proposed</b>: how your recent sessions went suggests changes; review them on the Calendar.</li>
      </ul></div>
  </div>`;
  }

  wire() {
    // after the router's scroll to the top of a new page
    const at = router.routeArg();
    if (ANCHORS.includes(at)) requestAnimationFrame(() => document.getElementById(at)?.scrollIntoView({block: "start"}));
  }

  html() {
    const v = S.about?.version;
    return `<h1>Help &amp; feedback</h1>
  <p class="sub">GoodPush${v ? " " + esc(v) : ""} · beta</p>
  <div class="card guide">
    <h3 class="mt-0">GoodPush is in beta: expect bugs</h3>
    <p class="m-0 text-sm">Things will break, numbers can be off, and settings may change between versions. Keep your Garmin or Strava account export as your backup. Every report helps.</p>
  </div>
  <h2>Tell us</h2>
  <div class="card">
    ${this.action("bug_report", "Report a problem", true, "Something broke, an error appeared, or a page doesn't do what it says.")}
    ${this.action("numbers", "Do the numbers make sense?", false, "Know your body? Compare your numbers on <a href=\"#rider\">Rider</a> with a lab or ramp test, a race, or how sessions feel. Matches count too: the model has been tested on very few people.")}
    ${this.action("idea", "Idea or question", false, "Something you'd like it to do, or a sentence that confused you.")}
    <p class="mt-1 mb-0 text-sm text-muted">These open GitHub in your browser (a free account is needed). Only your GoodPush version and kind of computer are filled in, and nothing is posted until you press Submit there. Issues are public: never attach ride files or exports, and check screenshots for your name, maps and health numbers.</p>
    <p class="mt-1 mb-0 text-sm text-muted">Reporting a problem? <a href="#settings/diagnostics">Settings → Diagnostics</a> has <b>Copy for a bug report</b> (versions and counts, no folders or names) to paste into it, and the logs.</p>
  </div>
  ${this.indoor()}
  ${this.outdoor()}
  ${this.reading()}
  <h2>Learn more</h2>
  <div class="card text-sm">
    <ul class="m-0 flex flex-col gap-1.5 pl-4.5">
      <li><a href="${GUIDE}" target="_blank" rel="noopener">The guide</a>: install, getting your data in, every page, troubleshooting</li>
      <li><a href="${GUIDE}model/overview.html" target="_blank" rel="noopener">How the model works</a>: the physiology model behind Rider, Model and the plan, and its limits</li>
      <li><a href="${GUIDE}community/contributing.html" target="_blank" rel="noopener">Contributing</a>: testing, feedback, wording and code; most of it needs no programming</li>
      <li><a href="${GUIDE}community/costs.html" target="_blank" rel="noopener">What it costs</a>: GoodPush is free; what would cost money (code signing, app stores)</li>
      <li><a href="${REPO}/blob/main/DISCLAIMER.md" target="_blank" rel="noopener">Disclaimer</a>: not medical advice; training is your decision</li>
      <li><a href="#sources">Sources</a>: where GoodPush's methods come from</li>
    </ul>
  </div>
  <h2>Licence</h2>
  <div class="card text-sm" id="licence">
    <p class="m-0">GoodPush © 2026 Leon Foks. Free software under the <a href="${REPO}/blob/main/LICENSE" target="_blank" rel="noopener">GNU AGPL v3.0 or later</a>, with no warranty. You can use, change and share it; works built on it must keep the same licence, publish their source and credit GoodPush with a link to <a href="${REPO}" target="_blank" rel="noopener">${REPO}</a> (<a href="${REPO}/blob/main/NOTICE" target="_blank" rel="noopener">NOTICE</a>). Source code: <a href="${REPO}" target="_blank" rel="noopener">GitHub</a>.</p> <!-- privacy: ok (the author's copyright and attribution notice) -->
  </div>`;
  }
}

export const helpPage = new HelpPage();
