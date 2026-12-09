"""Do the minutes add up? (Dec 9 2026 formula audit, finding #1.)

Live, every game gets the league's average 5v5 minutes (split_model T5), but its power-play minutes follow the matchup
(penalties drawn x the opponent's penalties taken). A penalty-heavy matchup gets extra PP minutes with no 5v5 minutes
taken away, as if the game ran past 60 minutes: each extra PP minute is counted at the PP scoring rate (~0.11 goals)
instead of the PP rate minus the 5v5 minute it replaces (~0.03).

Tested (split_model.walk_split minutes=): the matchup's PP minutes beyond this season's average matchup (both teams) come
out of its 5v5 minutes, in full (1.0) and half (0.5). Average matchups don't move.

Prints:
  1. Are the projected PP minutes real? Actual PP and 5v5 minutes vs the projected PP minutes (slope 1 / -1 = they are).
  2. How much it moves projections (spread, biggest moves, flagged games).
  3. Does the move explain what live missed? Slope of (actual total - live projection) on (new - live); 1 = right size.
  4. The shared scorecard (research/lib/judge.py) with 90% noise ranges, by half.
  5. Each season's mean projected minus actual (the level must not drift).
  6. SLAM / 1U picks at the close that change.

Verdict (Dec 9 2026): 1.0 ADOPTED (model.MINUTES), together with defense x1.30 (defense_minutes.py). Alone: team-goal
deviance 2021-23 -0.00169 and its first 20 games -0.00185 (both better beyond noise), 2023-26 -0.00039 (within noise),
line log loss tied, units within noise, level unchanged; 83 of 662 SLAM / 1U picks dropped, 53 added. Only ~60% of the
projected extra PP minutes happen (slope 0.56 / 0.61), but steadier penalty ratings didn't help (penalty_ratings.py).
"live" / 0.0 in the output = the model before Dec 9 2026.

  python3 research/studies/minutes_add_up.py
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "lib"))  # shared research helpers
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from judge import ci_row, header, noise, row, scorecard  # first: puts src/ on the path

import numpy as np

import history
import model as m
import split_model as sm
from returning_players import picks

HALVES = (("2021-23", (2021, 2022)), ("2023-26", (2023, 2025)), ("2026-27 so far", (2026, 2026)))


def fit(x, y):
    """(slope, 90% range half-width, n) of y on x with an intercept (ordinary least squares)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 30 or np.std(x) == 0:
        return float("nan"), float("nan"), len(x)
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    se = np.sqrt(res.var(ddof=2) / ((x - x.mean()) ** 2).sum())
    return b, 1.645 * se, len(x)


def main():
    games = sm.load_split()
    runs = {k: sm.walk_split(games, known_starters=False, record_detail=True, extra_detail=True, minutes=k, def_exp=1.0)  # def_exp:
            for k in (0.0, 0.5, 1.0)}  # the model before Dec 9 2026, as tested
    live, full = runs[0.0], runs[1.0]
    x = full.merge(games[["gameId", "ev_iceTime", "pp_iceTime", "pk_iceTime"]], on="gameId")
    x = x[x.season >= 2021]
    x["proj_pp"] = (x.home_pp_time + x.away_pp_time) / 60       # projected PP minutes, both teams
    x["act_pp"] = (x.pp_iceTime + x.pk_iceTime) / 60           # actual 5-on-4 minutes, both teams (home row: its PP + its PK)
    x["act_ev"] = x.ev_iceTime / 60

    print("1. Are the matchup's projected PP minutes real? (both teams, minutes a game)")
    print(f"   {'':16s} {'games':>6s} {'proj PP sd':>10s} | actual PP on projected: slope (1 = real) | actual 5v5 on projected PP: slope (-1 = real)")
    for label, (a, b) in HALVES:
        u = x[x.season.between(a, b)]
        s1, e1, n = fit(u.proj_pp, u.act_pp)
        s2, e2, _ = fit(u.proj_pp, u.act_ev)
        print(f"   {label:16s} {n:6d} {u.proj_pp.std():10.2f} | {s1:+.2f} (±{e1:.2f}){'':27s} | {s2:+.2f} (±{e2:.2f})")
    print(f"   5v5 goals per minute (both teams, live projection) {((x.home_ev + x.away_ev) / (x.home_ev_time / 60)).mean():.3f}; "
          f"PP goals per PP minute {((x.home_pp + x.away_pp) / x.proj_pp).mean():.3f}")

    print("\n2. How much the full version moves each game's projected total (new - live), 2021-26:")
    d = full.set_index("gameId").proj - live.set_index("gameId").proj
    d21 = d[live.set_index("gameId").season >= 2021]
    q = np.quantile(d21, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    print(f"   sd {d21.std():.3f} | mean {d21.mean():+.3f} | 1/5/25/50/75/95/99%: " + " ".join(f"{v:+.3f}" for v in q)
          + f" | biggest {d21.min():+.3f} / {d21.max():+.3f}")
    lv = live.set_index("gameId")
    print(f"   correlation with the live projected total {np.corrcoef(lv.proj[d21.index], d21)[0, 1]:+.2f}")
    flagged = history.flagged(live)
    fl = set(flagged[flagged.both].gameId)
    print(f"   games where both teams are high-scoring (live): {len(fl)}, mean move {d[d.index.isin(fl)].mean():+.3f}; "
          f"others {d[~d.index.isin(fl)].mean():+.3f}")
    for label, (a, b) in HALVES:
        u = d[lv.season.between(a, b)]
        print(f"   {label:16s} sd {u.std():.3f}, mean {u.mean():+.3f}")

    print("\n3. Does the move explain what live missed? slope of (actual total - live) on (new - live); 1 = right size, 0 = no effect")
    y = lv.total - lv.proj
    for label, (a, b) in HALVES:
        sel = lv.season.between(a, b)
        s, e, n = fit(d[sel], y[sel])
        print(f"   {label:16s} slope {s:+.2f} (±{e:.2f}, {n} games)")

    w = 30
    print("\n4. Scorecard (accuracy: lower = better; '*' better beyond noise, '~' within noise, 'x' worse beyond noise)")
    print(header(w))
    print(row("live (league-average 5v5)", scorecard(live, games), w))
    for k, label in ((0.5, "half (0.5)"), (1.0, "full (1.0)")):
        ci = noise(live, runs[k], games)
        print(row(label, scorecard(runs[k], games), w, ci=ci))
        print(ci_row(ci, w))

    print("\n5. Mean projected total minus mean actual, by season (live / half / full):")
    for s in sorted(live.season.unique()):
        cells = []
        for k in (0.0, 0.5, 1.0):
            r = runs[k][runs[k].season == s]
            cells.append(f"{r.proj.mean() - r.total.mean():+.3f}")
        print(f"   {s}-{str(s + 1)[2:]}  {len(runs[0.0][runs[0.0].season == s]):5d} games   " + " / ".join(cells))

    print("\n6. SLAM / 1U picks at the closing line (2021-26) that change:")
    old = picks(live)
    for k, label in ((0.5, "half"), (1.0, "full")):
        new = picks(runs[k])
        print(f"   {label:5s} live {len(old)} -> {len(new)} | dropped {len(old.keys() - new.keys())}, added {len(new.keys() - old.keys())}, "
              f"SLAM <-> 1U {sum(old[g] != new[g] for g in old.keys() & new.keys())}")
    print(f"\n(model K {m.K}, K_PP {m.K_PP}; walk_split with the usual-starter guess, as the backtest)")


if __name__ == "__main__":
    main()
