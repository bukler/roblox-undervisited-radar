# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bukler/roblox-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bukler/roblox-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
[“Undervisited Radar: Rank the Next Roblox Breakout”](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500, 15 places paid).

## What it is

`main.py` (Python 3.13, standard library only, no network) reads one
snapshot of Roblox games and ranks the undervisited ones
(< 25,000 total visits) most likely to pass 100,000 visits within
30 days, writing at most 10 game ids to the answer file.

For each eligible game it predicts log future 30-day visits with a
small linear model fitted on the 12 public practice snapshots:
recent daily level (mean of the last 3 days), median daily level,
log-linear growth slope over the last 7 days (capped at 0.25/day, with
a steep penalty above it — a very steep slope is usually a one-day
spike that fades) and over the whole 14 days, log age (plus an extra
penalty past 60 days), favorites/visits, average session length, a
spike ratio, the number of nonzero days, and the most recent day
versus the 3-day mean. Slopes are shrunk for games with short
history. Games are ranked by how far their predicted future visits
sit above the gap to 100,000, in residual standard deviations, and
only games above a confidence threshold are picked.

The pick count adapts to the kind of week, read off the whole
platform's drift (median recent-3-days / first-3-days daily visits):
up to 10 picks in viral weeks, 5 in normal weeks, 2 in quiet weeks
(a wrong extra pick costs more when few games break out). In a week
where nothing is about to break out (drift < 0.85) it outputs an
empty list — the only passing answer for such a week.

Two ranking guards keep level alone from winning a pick. A game
whose 7-day slope is flat or falling is demoted by one standard
deviation: without recent growth, a high daily level does not break
a game out, and in practice the flat high-level game and the
two-day wonder both ranked top on level alone and both faded. And
in a quiet week (only 2 picks) a game needs a full week of history
(at least 7 nonzero days): a 2-4-day launch ramp is not enough
evidence when one wrong pick costs that much.

On the 13 public examples it scores 1.0 on ex1 and passes all 12
practice snapshots at the 0.4 bar (mean score 0.72, 73.55 of 100
dev points), including all three no-breakout weeks with empty
lists. Leave-one-out cross-validation (refit on 11 snapshots,
score the held-out one) also passes 12 of 12, mean 0.72.

## How to run

```sh
python3 main.py                 # reads /input/*.in, writes /output/*.out
python3 main.py in.json out.json
python3 main.py --self-test [in.json ...]   # rank each input twice,
    # require byte-identical output, and sanity-check every shortlist
```

Snapshots are treated as untrusted input: a missing or malformed
field never crashes the run — bad daily-visit entries are dropped,
games with unusable fields are skipped, and an unreadable snapshot
ranks as an empty list. On the clean practice snapshots none of
this changes any output.

Two runs produce identical bytes, and each case runs in about
0.05 s, well inside the 2-second cap.
