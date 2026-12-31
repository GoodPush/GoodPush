# Climbs, holds and falls

How GoodPush reads the shape of your training load (CTL) and what it learns from it: the **Trend** shading and the
climb, hold and fall tables on the Fitness page, the dashboard's "Climbs, holds and falls of your load", and the
ramp range the plan uses. Everything here comes from your own history: n = 1 and observational, so a pattern is a
hypothesis to test, not an effect.

## Finding the shape: l1 trend filtering

CTL wobbles from day to day; the question is where it really climbed, held and fell. GoodPush fits it with
**l1 trend filtering** {cite:p}`kim2009`: a line made of straight pieces, whose slope changes on a few days only.
Each piece's slope is a ramp in CTL points a week, measured on the raw line, with no smoothing window to choose.

How many pieces depends on a penalty: a small one keeps every wobble, a large one leaves a few long pieces. Rather
than pick one, the fit runs at 24 scales, from fine to coarse, each scaled to your own line so the scales mean the
same for every rider. A top of the line counts when it shows up at 40 % or more of the scales (within 14 days of
itself): a real top holds across scales, a wobble only at the fine ones. This is the scale-space idea
{cite:p}`chaudhuri1999,du2006`.

The line is then cut into stretches:

* **Climbs**: from a low to the next top. A climb ends at the highest day of the raw line around its top, so a
  rounded top isn't cut short.
* **Holds** (plateaus): 21 days or more where the fit moves less than 2 % of CTL a week, at 85 % or more of the
  highest CTL of the 90 days before. A hold's ends snap to the raw line's turns around it.
* **Falls**: from a top to the next low, ending at the raw line's lowest day.

A piece moving less than 0.5 CTL points a week counts as flat. The stretch the line is in now is labelled too.

## What each climb brought (climb review)

For each climb of 5 CTL points or more, the review puts side by side:

* **How it rose**: its overall rate (CTL points a week) and its steepest 4 weeks.
* **How it ended**: its last week's gain against its pace before (1 = the same pace, 3 = three times it) and its
  biggest day's TSS in that week against a typical riding day. A build that jumps at its very end, just before a
  recovery week, shows up here.
* **What went into it**: the share of riding time at tempo, sweet spot, threshold, VO2max and in intermittent work
  (over-unders and the like), and training monotony {cite:p}`foster1998`.
* **How recovery went**: HRV, resting heart rate and sleep against your own baseline, over the climb and its last
  2 weeks.

And what it brought, two ways:

* **The model's CP gain per CTL point**, from the climb's start to CP's highest within 6 weeks of the top. Gains
  land late: training fills a pool that turns into capacity over 1-6 weeks, faster once you rest
  ([the model's dynamics](../model/dynamics.rst)). The model weighs work above threshold more, so a link between
  that work and this outcome is partly the model's own assumption; the review says so when it reports one.
* **Your best 5- and 20-minute power** in the 6 weeks after the top, against the 6 weeks before the start, in %.
  Independent of the model, but noisy when hard efforts are rare.

## What each fall cost (fall review)

For each fall of 5 CTL points or more: its depth and length, the training breaks inside it, the model's CP lost from
the top to the fall's lowest, the days until CTL was back at the top, and the climb that led into it.

A fall is **unplanned** when a break inside it has illness or overreaching as its cause. The cause comes from what
the app knows first (a day you marked sick, days away, a planned recovery phase), else from your body's readings
around the break (resting heart rate, HRV, breathing rate as training stopped; heavy load *and* a body sign before
it for overreaching). Recovery weeks, tapers and the off-season are planned falls.

## Did fitness keep coming? (hold review)

Holding load is meant to let the climb's gains land. Through each hold the review fits a straight line through the
model's fitness (the geometric mean of CP, LT1 and MAP) and gives its trend in % a week:

* **Still rising**: above +0.2 % a week.
* **Holding**: within ±0.2 % a week.
* **Sliding**: below -0.2 % a week. Load held but fitness going down is a **stall**: often the first sign of
  overreaching, or of training that's all one kind.

Beside it: HRV, resting heart rate and sleep through the hold, its monotony, and how deep the fall after it went.
Holds are few, so each is read on its own, without pattern tests. The hold you're in now is flagged as soon as it
slides.

## Why did fitness change? (any stretch)

Drag across the load chart, or click a trend band, and the card under it splits the change in fitness (the model's
CP, LT1 and MAP together) into three parts that add up:

* **Your training**: the gains your riding brought, less detraining. Fewer hours show up here.
* **Not explained by it**: what the model needs beyond your training to match what you rode. Poor sleep, stress,
  illness or overreaching end up here, and so does anything the model gets wrong.
* **Slow drift**: changes over years, such as age.

Hours, load and fitness all move together, so a plain correlation can't tell these apart; the model can, because it
predicts what your training alone would have done ([the model's dynamics](../model/dynamics.rst)).

The heading is a reading of the split. *You rode less* needs a loss from training and hours under 85 % of the 12 weeks
before. *Not responding to your training* means fitness came out lower than your training should have given.
*Possible overreaching* also needs your hours held and HRV or resting heart rate off your normal. Days you were ill
and training breaks are named where they explain it.

The ± is how much the unexplained part usually varies by itself, about 1 % over 4 weeks (more around an illness). A
smaller unexplained change isn't read as anything, so the start of a plateau often shows as *Steady* or *No clear
single reason*. The card explains the past; the plan doesn't use it.

## Is the pattern real? (permutation tests)

Each review ranks every feature against every outcome with a Spearman correlation. With only a few dozen climbs or
falls and many pairs tested, some correlations look strong by chance, so:

* each pair's p-value comes from 20 000 shuffles of the outcome (two-sided), not from a formula that assumes more
  data than there is; pairs with fewer than 10 climbs aren't tested;
* across all pairs, the **false-discovery rate** (Benjamini-Hochberg q) controls how many reported patterns are
  likely flukes {cite:p}`benjamini1995`; a pattern is reported only below q = 0.1;
* a stricter **family-wise** p (Westfall-Young min-p over the same shuffles) is kept beside it
  {cite:p}`westfall1993`.

When nothing passes, the table says "No clear pattern yet over N climbs": with more history the answer may change.

## Your ramp range

The plan's ramp range (CTL points a week) comes from these reviews once there are enough climbs:

* **Bottom**: the lower quartile of the overall rate of the climbs that gained at least 2 % CP (five such climbs or
  more).
* **Top**: only when the fall review finds that steeper climbs went with unplanned falls (q below 0.1): the lower
  quartile of the steepest 4 weeks of the climbs that ran into one (three or more, above the bottom). Otherwise
  steep climbs were no riskier than the others and say nothing about a limit; the plan then keeps to the ramps you
  sustained without a bad fall (the upper quartile of those climbs' steepest 4 weeks).
* Without enough history: the usual 1.5-5 points a week {cite:p}`friel2018`.

Every loading week stays within the range, the last one before a recovery week too: there are no "push" weeks.
