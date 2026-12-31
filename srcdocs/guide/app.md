# The app, page by page

Start it from the installer's icon, or with `goodpush app` (it opens <http://127.0.0.1:8765> in your browser). The
💡 next to a title explains that part of the page; hover or tap it.

## Today

One card for the day: this morning's verdict from your sleep, HRV and resting heart rate against your normal, and your
form, as green (good to go), amber (go easier) or red (rest or easy only), with **How do you feel?** (Normal / A bit
off / Sick, which adjusts the plan) and **Why** for the signs behind it. Next to it today's session with its shape,
**▶ Ride it now**, **Mark done** / **Skipped** and the workout files; **Steps and why** has the watt targets. Below,
this morning's numbers and the next session. When a newer GoodPush is out, a line at the top says so, with
**Download** (install it over this one: your data stays) and **Later** (hidden until the next version).

**‹ ›** beside the date (or the ← → keys, or a swipe on a phone) step to the days before and after: what you rode
and that morning's numbers, or what's planned.

**At the top right**, the sync icon (two arrows) shows whether your data is up to date (green), behind (amber), had a problem (red)
or isn't connected yet (grey). Hover it for a summary; click it for each kind of data, **Update now** and **All sync
details**, the Sync page with the last update's log. **Setup 2/4** (until you've done them) lists what's left to set
up: connecting your data (Garmin or intervals.icu), bringing in your whole history, the model's full run and a ride app. **Later** and **Don't
show** put a task away.

## Calendar

Every week since your first ride, one row per week: what was planned (dashed) and what you actually rode (click a
ride to open it). Above it a chart of daily and weekly load and the plan's weekly targets; scroll either and the
other follows.

* **Move a session**: drag it onto another day. Click it to change its length, delete it, or go back to the plan's
  version. Days you changed (✎) stay as you set them.
* **Link a ride to a session**: drag the ride onto it (today or earlier). The session is marked done and counts for
  the interval progression. On a phone, hold the ride a moment, then drag. × unlinks.
* **Several days at once**: click a day's free space and then the last day, or drag across the days (on a phone hold
  first), then **Plan these days**. **I'm riding** is for a cycling holiday or a training camp: pick a zone and the
  hours a day, and every one of those days gets that ride. **I can't ride** keeps them empty. **Trips & days away**
  does the same with dates and lists what's coming. [What the plan does around a trip](plan.md#trips).
* **Plan update**: when the plan wants to change a day you already had, it asks first, showing what you have and
  what it proposes, with Accept / Reject.

## Fitness

What you did: training load (CTL), fatigue (ATL) and form (TSB) over time, FTP over the years, your power curve,
alpha1 trends and your thresholds next to Garmin's estimates. **Trend** shades where your load climbed, held and fell
and your training breaks; the folds under it say what each climb brought, what each fall cost and whether fitness
kept coming through each hold ([how](load_trend.md)). **All data** stacks sleep, HRV, resting heart rate, weekly
hours and TSS and the model's CP / LT1 / MAP on the same time axis. **Rides** lists every ride. **Sources** lists the
papers and books each method comes from.

## A ride

Power, heart rate, elevation, cadence and (when the ride has it) alpha1 on one time axis, and the route on a map.
Drag across a chart to select a stretch: average and normalized power, IF, TSS, heart-rate drift, cadence, climbing
and alpha1 for just that stretch. Click an effort in the table to select it. Stamina lines show how much of your
W' you had left through the ride {cite:p}`skiba2012,chorley2021,clark2019a`.

## Rider

What you can do now: your numbers today (CP, LT1 / LT2, MAP, W', sprint power, with their ranges when the model has
them), best efforts, power over time, your power curve over the seasons, the **physiological model**'s view of you,
and **what training does for you**: how each kind of riding has moved your numbers.

## Model

Can you trust the model behind the Rider page and the plan? It opens with **One model, two fits**: the same model
fitted two ways. The **best fit** is its single most likely set of numbers, re-made after every sync in about a second:
today's numbers and what training did for you; the card says when it was made, on which data, and what it used. The
**ranges** come from sampling the same model (**Rebuild ranges** on the page, about an hour, or the weekly refresh
in a few minutes): how sure it is of each number; the card says which run made them, on what data, whether it passed
its checks and when the next refresh is due. **Details** open the facts behind each, and the last backtest (how far off its 6-week forecasts were).
Then today's numbers with their uncertainty, its predictions next to what you rode and measured, your fatigue, and,
folded, the sampler's details and the fit's parameters. This is the page to look at when you
[compare GoodPush with what you know](../community/feedback.md#do-the-numbers-make-sense).

## Plan

The next two weeks, week targets, interval progression, **Phases & races**, "Record an FTP test", and the calendar
file. See [The training plan](plan.md).

## Recovery

How your body is doing:

* **Training breaks**: every break long enough to cost fitness, with the weeks around it and its cause: what the
  app knows (a day you marked sick, days away, a recovery phase), else a guess from your body's readings (illness,
  overreaching, travel, life) with its evidence.
* **Your illness markers**: **Analyze my history** replays your past illnesses to find which morning signals
  (resting HR, HRV, sleep, stress, breathing rate, load spikes...) showed up in the week before you noticed, and how
  often they cried wolf. The chosen ones are checked every morning (Clear / Watch / Illness warning on Today).
* HRV with your normal range, resting HR, sleep and your illness history.

Illnesses come from words like "sick", "flu", "covid" or "cough" in your ride descriptions, illness events you add and
days you mark Sick on Today; a break's guessed cause doesn't teach the markers (it's built from the same signals).

## Settings

Your connections (Garmin, Fitbit, Incyclist, your other computers), the plan's settings, your athlete details,
FTP, the model and the trainer, in sections you open and close (each shows its status while closed; **Expand all**
opens them all). Under **Data and model**: **Rebuild everything** (after importing an export: it re-reads the rides
and updates the model's best fit, without resetting it) and **Reset the model** (`goodpush physio --fresh`: from the
model's priors instead of the last fit, after a model update or when its numbers look implausible; it also clears the
5-95 % ranges until a sampling run on the Model page). Everything
is saved in `goodpush.toml` in your GoodPush folder.

## Help & feedback

**Beta** (top right): report a problem, tell us whether the numbers make sense, and links to this guide.

## Charts

Every chart over time zooms: Ctrl + wheel (or pinch) zooms, and so does dragging the ends of the bar under the
chart. Once zoomed, drag the chart (or Shift + wheel, or the bar) to move along. Double-click to see it all. Charts
that share a time axis zoom together and show the same day when you hover one. On the load chart and on a ride, where
a drag selects a stretch, Shift + drag moves along, double-click clears the stretch, and **All** / **Whole ride**
shows it all.

## On your phone

On a narrow screen the pages are in a bar at the bottom: **Today**, **Calendar**, **Fitness** and **Plan**, with
**Rider**, **Model**, **Recovery**, **Settings** and this guide under **More**.

On the computer, switch on **Settings → Phone → Allow my phone**. A QR code appears: scan it once with your phone's
camera (same Wi-Fi), with nothing to type. The switch stays on until you turn it off, on that computer only. The code holds a link with an access key
(`http://192.168.x.x:8965/?key=...`), which the phone remembers for a year. If the computer's address on your Wi-Fi
changes, scan again. Keep the code and link private: they open your health data. The connection isn't
encrypted, so switch it off on Wi-Fi you share with strangers. While it's off the app only answers on the computer
itself. `goodpush app --lan` does the same for one run, on port 8765, and shows the code in the terminal too. Windows asks once whether
GoodPush (or Python) may use the network: allow it on private networks only. The key lives in `app_key` in GoodPush's own folder
([where things are kept](privacy.md)); delete that file to make a new one.
