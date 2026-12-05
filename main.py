#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} to /output/<id>.out.
Only games with visits < 25,000 are eligible. The program estimates,
for each eligible game, the chance that its total visits reach 100,000
within the 30 days after the snapshot, and lists the most likely ones
first, at most 10, only when confident enough.

Method (fitted offline on the 12 public practice snapshots; the
coefficients below are the fitted weights, no data is read at run time
besides the snapshot itself):

* For each game, predict log(future 30-day visits) with a small linear
  model on: log recent daily level (mean of the last 3 days), log
  median daily level, the log-linear growth slope of the last 7 days
  (capped at 0.25/day, with a steep penalty above it -- a very steep
  slope is usually a one-day spike that fades), the slope over the
  whole 14 days, log age, an extra penalty for games older than 60
  days, favorites/visits, average session length, a spike ratio
  (max day vs recent level), the number of nonzero days, the most
  recent day vs the 3-day mean (end-of-window momentum), and the log
  of the last-3-days mean over the 14-day median -- a game already
  running hot against its own baseline is more likely to be mid-rise
  than one still at its usual level -- plus that same ratio times the
  capped 7-day slope, so a hot game that is still accelerating counts
  more than one whose level jumped once and stalled. Slopes are
  shrunk for games with short history (fewer than 7 nonzero days).
* The score is z = (predicted log future visits - log(100,000 -
  visits)) / residual_sd: how many standard deviations the predicted
  future visits sit above the gap to 100,000. Games are ranked by z.
* Only games with z >= -1.6 are picked at all.
* A game whose 7-day slope is flat or falling is demoted by one
  standard deviation: level alone, without recent growth, does not
  break a game out. In practice the flat high-level game and the
  two-day wonder both ranked top on level alone and both faded
  within the 30 days, while the steady growers underneath them
  broke out; the demotion puts the growers first.
* In a quiet week (only 2 picks) a game needs a full week of
  history (at least 7 nonzero days) to be picked at all: with so
  few breakouts, a 2-4-day launch ramp is not enough evidence, and
  the one wrong extra pick costs more than a missed long shot. A
  4-day-old game whose rank rested on its launch-ramp slope cost
  the top slot in a quiet practice week; the guard restores it.
* The number of picks adapts to the kind of week, read off the whole
  platform's drift (median across games of recent-3-days /
  first-3-days daily visits): viral weeks (drift >= 1.2) get up to 10
  picks, normal weeks (drift >= 0.98) up to 5, quiet weeks up to 2
  (a wrong extra pick costs more when few games break out). Weeks
  where nothing is about to break out (drift < 0.85: the whole
  platform is falling and almost no game is growing) get an empty
  list, which is the only passing answer for such a week.

Standard library only, no network, no randomness: two runs produce
identical bytes. Runs in well under the 2-second cap.

Usage:
    python3 main.py                 # reads /input/*.in, writes /output/*.out
    python3 main.py in.json out.json
"""

import json
import math
import os
import statistics
import sys

# Fitted weights of the log-future-visits model, in this order:
#   [1, log(last3+1), log(median+1), min(slope7_eff, 0.25),
#    max(0, slope7_eff - 0.25), slope14_eff, log(age),
#    max(0, log(age/60)), favorites/visits, avg_session_min/10,
#    log(max_day/last3), nonzero_days, log(last_day/last3),
#    log(last3/median), log(last3/median) * min(slope7_eff, 0.25)]
BETA = [
    4.361187, 0.861208, 0.124837, -0.878205, -5.439222, 9.029137,
    -0.058303, -0.069738, 2.087468, 0.088055, -0.496844, -0.047624,
    0.788807, -0.748523, 0.589307,
]
RESID_SD = 0.641206

TARGET = 100000
MAX_VISITS = 25000
Z_THRESHOLD = -1.6
EMPTY_DRIFT = 0.85
NORMAL_DRIFT = 0.98
VIRAL_DRIFT = 1.2


def log_slope(seg):
    """Log-linear slope (per day) of the nonzero entries of seg."""
    pts = [(i, math.log(v)) for i, v in enumerate(seg) if v > 0]
    if len(pts) < 3:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def game_features(game):
    daily = game.get("daily_visits") or []
    if not daily:
        return None
    last3 = sum(daily[-3:]) / 3.0
    last1 = daily[-1]
    med = statistics.median(daily)
    mx = max(daily)
    nz = sum(1 for v in daily if v > 0)
    shrink = min(nz, 7) / 7.0
    slope7 = log_slope(daily[-7:]) * shrink
    slope14 = log_slope(daily) * shrink
    visits = game.get("visits", 0)
    age = max(game.get("days_since_release", 1), 1)
    fav = game.get("favorites", 0) / visits if visits > 0 else 0.0
    sess = game.get("avg_session_min", 0) or 0
    # Recent level against the game's own baseline: 0 when the median
    # is 0 (a brand-new game has no baseline to compare against).
    last3_med = math.log(last3 / med) if last3 > 0 and med > 0 else 0.0
    # The same ratio times the capped 7-day slope: hot and still
    # accelerating counts more than hot and stalled.
    inter_rise = last3_med * min(slope7, 0.25)
    return [
        1.0,
        math.log(last3 + 1),
        math.log(med + 1),
        min(slope7, 0.25),
        max(0.0, slope7 - 0.25),
        slope14,
        math.log(age),
        max(0.0, math.log(age / 60.0)),
        fav,
        sess / 10.0,
        math.log(mx / last3) if last3 > 0 else 0.0,
        float(nz),
        math.log(max(last1, 1) / last3) if last3 > 0 else 0.0,
        last3_med,
        inter_rise,
    ]


def platform_drift(games):
    """Median recent-3-days / first-3-days daily visits across games."""
    ratios = []
    for game in games:
        daily = game.get("daily_visits") or []
        if len(daily) < 3:
            continue
        first = sum(daily[:3]) / 3.0
        last = sum(daily[-3:]) / 3.0
        if first > 0:
            ratios.append(last / first)
    if not ratios:
        return 1.0
    return statistics.median(ratios)


def rank(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift < EMPTY_DRIFT:
        return []
    if drift >= VIRAL_DRIFT:
        cap = 10
    elif drift >= NORMAL_DRIFT:
        cap = 5
    else:
        cap = 2
    scored = []
    for game in games:
        visits = game.get("visits")
        if visits is None or visits >= MAX_VISITS:
            continue
        gap = TARGET - visits
        if gap <= 0:
            continue
        feats = game_features(game)
        if feats is None:
            continue
        # Quiet week, only 2 picks: require a full week of history.
        # A launch ramp of 2-4 days is not enough evidence when one
        # wrong pick costs this much. (feats[11] is nonzero_days.)
        if cap == 2 and feats[11] < 7:
            continue
        pred = sum(b * x for b, x in zip(BETA, feats))
        z = (pred - math.log(gap)) / RESID_SD
        # Stalled: flat or falling over the last 7 days (feats[3] is
        # the capped 7-day slope). Level without recent growth does
        # not break a game out, so demote it a full standard
        # deviation; the steady growers underneath rank ahead.
        if feats[3] <= 0:
            z -= 1.0
        scored.append((-z, str(game["id"]), z))
    scored.sort()
    return [gid for _, gid, z in scored if z >= Z_THRESHOLD][:cap]


def run(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank(snapshot)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    if len(argv) >= 3:
        run(argv[1], argv[2])
        return 0
    in_dir = "/input"
    out_dir = "/output"
    inputs = sorted(
        f for f in os.listdir(in_dir) if f.endswith(".in")
    ) if os.path.isdir(in_dir) else []
    if not inputs:
        if len(argv) >= 2:
            run(argv[1], argv[2] if len(argv) >= 3 else argv[1] + ".out")
            return 0
        sys.stderr.write("no input found: expected /input/*.in or a path argument\n")
        return 1
    for name in inputs:
        stem = name[:-3] if name.endswith(".in") else name
        run(os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
