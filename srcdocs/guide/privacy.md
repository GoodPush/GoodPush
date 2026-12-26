# Privacy

GoodPush is local and per person: it runs on your computer, keeps your data in your GoodPush folder, and has no
server, account or tracking of its own. Nothing is sent anywhere unless you set it up.

**When it goes online**, and to whom:

* **Your own data downloads**, straight from Garmin, Strava or Google Health to your computer, with the sign-ins you
  gave it.
* **intervals.icu**, when you press *Send plan now* (Settings > intervals.icu): the planned workouts of the next two
  weeks (date, name, steps) go to your own intervals.icu calendar, with the API key you gave it. From there
  intervals.icu passes them to the accounts you connected in its settings (Garmin, Wahoo, Zwift, ...).
* **intervals.icu, the other way**, if you chose it as your data's source: your rides (their files) and mornings
  (sleep, HRV, resting HR, weight) come down from your intervals.icu account with the same key; nothing is sent.
* **Map tiles**: when you open a ride, its map comes from OpenStreetMap / CyclOSM (with Leaflet), so those servers
  see which area you're looking at. Nothing is stored; offline the route shows without a map.
* **Your other computers**, if you pair them: only on your home network or Tailscale, encrypted
  ([details](computers.md#one-athlete-on-several-computers)).
* **Your phone**, if you allow it (Settings > Phone, or `goodpush app --lan`): only on your network, with a private key, not
  encrypted.
* **`reports/dashboard.html`** loads its charting library from the internet when you open it.
* **GitHub, for new versions**: once a day the app asks GitHub for the latest GoodPush version number, to tell you on
  Today when a newer one is out. Nothing of yours goes with it. Turn it off in Settings > Updates.
* **GitHub**, only when you click a link to it (Report a problem, the guide). The app fills in its version and your
  type of computer in the form; nothing is posted until you press Submit on GitHub, and you see everything first.

**Where things are kept**: your data, settings and reports in your GoodPush folder; keys and sign-ins in
GoodPush's own folder on this computer (`%LOCALAPPDATA%\goodpush` on Windows, `~/Library/Application Support/goodpush`
on a Mac, `~/.config/goodpush` on Linux; `GOODPUSH_CONFIG` moves it), never in the GoodPush folder, so the folder can
be copied or backed up as it is.

If you put your GoodPush folder under version control or in a shared folder, keep `data/` and `reports/` private:
they hold your health data.
