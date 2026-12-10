# Several athletes, several computers

## Several athletes on one computer

Each athlete has their own GoodPush folder: settings, data, plan, model fits and reports. In the app, click the
GoodPush logo (top left) to switch. From the command line, register them once and pick one with `--athlete` (or
`GOODPUSH_ATHLETE`):

```
goodpush athlete add sam ~/goodpush/sam                    # a new folder (gets its own goodpush.toml)
goodpush athlete add alex ~/goodpush/alex --credentials    # an existing folder; keeps this computer's sign-ins for it
goodpush athlete                                           # list them (* = the default)
goodpush --athlete sam app --port 8766                     # one app per athlete, each on its own port
```

Garmin / Strava / Google sign-ins are kept per athlete on each computer (`credentials/<name>/` in GoodPush's own folder, see
[where things are kept](privacy.md)), never in the
folder, so a folder can be copied to another computer as it is.

**To give an athlete another folder** (another drive, say): in the app, click the logo, then 📁 next to them, and type
the new place; or `goodpush athlete move NAME FOLDER` (quit the app first if it shows them). The new folder has to be
new or empty. On the same drive the folder is simply renamed; on another drive it's copied with every file's time
kept, checked file by file, and only then is the old one deleted. If you moved the folder yourself, GoodPush shows it
as "folder missing": 📁 there (or the same command) points it to the new place. Paired computers keep syncing as
before: they talk to the app, not to a folder, and the copy keeps the file times they compare. A computer that syncs
with this one over ssh (`goodpush peer add`) has the old folder written down: `peer add` it again there.

## One athlete on several computers

Pair the two apps once: on the computer that's on most, **Settings > Other computers > Show a code**; on the other,
**Join** with the address and code it shows (same network, or both on Tailscale), then **Allow** it on the first one
when it asks. Either computer can then sync with the other: **Send to** (rides and data from here to there),
**Get from** (the other way) or **Both ways**; your plan, settings and other choices always merge both ways.

* The computer that showed the code is **home**: it downloads from Garmin, takes in what arrives from the others
  (new rides, your changes) and passes it on. The others also sync when you press **Sync** (top right), after each
  ride, and every 2 hours while both apps are open (Settings, per computer; 0 = only when you press Sync).
* **Your decisions** (settings, the plan's sessions, moves, days away, your workouts, deleted rides) are merged entry
  by entry, so changes made on both survive; where both changed the same entry, home wins and the sync says so.
  Settings that belong to one computer (its folders, Incyclist, where the ride bar sits) stay as they are on each.
* **Data** (downloads, ride files) is copied; changed on both, the newer wins and the other is kept in
  `.goodpush-sync/old/`. **Analysis results and model fits** are copied too, so the other computer is current
  without re-running.
* **Never copied**: sign-ins, and the caches each computer builds for itself. The Garmin and intervals.icu keys go
  only from a computer where you tick *Give the paired computers this computer's Garmin and intervals.icu keys*
  (Settings > Other computers), so the others can download while home is off.

**Security.** The code is never sent: both sides prove they know it, tied to the home computer's certificate, which
the other then pins (and the other way round); the connection is encrypted. Each computer only answers your home
network and Tailscale, never the open internet, and only listens while a code is shown or computers are paired with
it (switch it off per computer in the same card).

From a terminal: `goodpush peer join ADDRESS CODE`, then `goodpush peer sync NAME [--send | --get] [--dry-run]`.

### Over ssh instead

Started from your main computer; copy the folder over once. The other computer needs an ssh server (on a Mac: System
Settings > General > Sharing > Remote Login), and you connect to it once with `ssh` so it is trusted:

```
goodpush peer add laptop laptop.local ~/goodpush/athletes/NAME   # once (USER@HOST if your user differs); this computer becomes home
goodpush peer sync laptop                                        # shows what would move, then asks
goodpush peer sync laptop --dry-run                              # only show
```

Close the app on the other computer while syncing over ssh.

## Moving to a new computer

When the old and new computers won't be on at the same time, take everything in one file. On the old one,
**Settings > Backup > Back up** writes a .zip to your Downloads folder with your rides, health data, plan, model fits
and settings. Give it a passphrase to take your sign-ins too, sealed with it; without one, you connect Garmin and
the others again on the new computer.

On the new one, drop the .zip on the app (or give its path under **Settings > Backup > Restore**), type the
passphrase and press **Restore**. The athlete is added with their sign-ins and the app switches to them. If the old
computer did the downloading, the new one takes that over. Pair your other computers again afterwards.

```
goodpush backup [--out FILE] [--no-sign-ins]            # on the old computer: asks for a passphrase
goodpush restore FILE [--name NAME] [--folder FOLDER]   # on the new one
```

The backup holds your health data, and with a passphrase your sign-ins: keep it as private as the computer itself.
A backup made by a newer GoodPush needs GoodPush updated first. Strava's sign-in renews itself, so keep only one
computer syncing with Strava.
