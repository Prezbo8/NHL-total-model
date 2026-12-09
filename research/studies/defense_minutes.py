"""Defense x1.30 and the minutes fix together (Dec 9 2026): do they add up, or does one cover the other?

Both settings were already picked on 2021-23 only, in their own studies (nothing is picked here):
  defense   the opposing 5v5 defense's distance from this season's average counts x1.30 (research/studies/defense_rating.py,
            walk_split def_exp = 1.3): line log loss better beyond noise at the open and close
  minutes   the matchup's extra PP minutes come out of its 5v5 minutes in full (research/studies/minutes_add_up.py,
            walk_split minutes = 1.0): team-goal deviance 2021-23 better beyond noise
Both change the 5v5 part of the projection, so the gains may overlap.

Prints the shared scorecard (research/lib/judge.py) with 90% noise ranges for each vs live AND for both vs defense alone
(does minutes still add anything?), team-goal deviance this season so far, each season's level, the spread of projected
totals, the defense size (research/studies/ratings_check.py; 1.00 = right), and the SLAM / 1U picks at the close that
change vs live and vs defense alone.

Verdict (Dec 9 2026): BOTH ADOPTED (model.DEF_EXP = 1.3, model.MINUTES = 1.0). Together vs the model before: team-goal
deviance 2021-23 -0.00244 (beyond noise, but where both were picked), 2023-26 -0.00065, first 20 games 2023-26 +0.00091,
line log loss -0.0006 close / -0.0007 open, SLAM+1U +8.3u open / +13.8u close (all within noise); this season so far
1.04336 -> 1.04021; level unchanged; projected-total sd 0.398 -> 0.413. Minutes on top of defense: 2021-23 -0.00159 and
its first 20 games -0.00170, both beyond noise. 116 of 662 SLAM / 1U picks dropped, 69 added, 58 SLAM <-> 1U.
"live" in the output = the model before Dec 9 2026 (defense_rating.BEFORE); "defense + minutes" is the live model since.

  python3 research/studies/defense_minutes.py
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "lib"))  # shared research helpers
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from judge import ci_row, header, noise, row, scorecard  # first: puts src/ on the path

import split_model as sm
from defense_rating import ACC, acc, level, run, sizes
from returning_players import picks

VARIANTS = (("live", {}), ("defense x1.30", {"def_exp": 1.3}), ("minutes 1.0", {"minutes": 1.0}),
            ("defense + minutes", {"def_exp": 1.3, "minutes": 1.0}))


def changes(old, new):
    return (f"{len(old)} -> {len(new)} | dropped {len(old.keys() - new.keys())}, added {len(new.keys() - old.keys())}, "
            f"SLAM <-> 1U {sum(old[g] != new[g] for g in old.keys() & new.keys())}")


def main():
    games = sm.load_split()
    runs = {label: run(games, **kw) for label, kw in VARIANTS}
    live, dfn, both = runs["live"], runs["defense x1.30"], runs["defense + minutes"]

    print("Team-goal deviance (lower = better), defense size (1.00 = right), spread of projected totals (sd, 2021 on):")
    print(f"   {'variant':20s} " + " ".join(f"{c:>11s}" for c in ACC) + "   defense size 21-23 / 23-26 / 26-27   sd")
    for label, p in runs.items():
        print(f"   {label:20s} " + " ".join(f"{v:11.5f}" for v in acc(p, games)) + "   "
              + " / ".join(f"{v:.2f}" for v in sizes(p, games, 2)) + f"              {p[p.season >= 2021].proj.std():.3f}")

    w = 30
    print("\nScorecard vs live ('*' better beyond noise, '~' within, 'x' worse beyond):")
    print(header(w))
    print(row("live", scorecard(live, games), w))
    for label in ("defense x1.30", "minutes 1.0", "defense + minutes"):
        ci = noise(live, runs[label], games)
        print(row(label, scorecard(runs[label], games), w, ci=ci))
        print(ci_row(ci, w))

    print("\nDoes minutes add anything ON TOP of defense? (both vs defense alone)")
    print(header(w))
    print(row("defense x1.30", scorecard(dfn, games), w))
    ci = noise(dfn, both, games)
    print(row("defense + minutes", scorecard(both, games), w, ci=ci))
    print(ci_row(ci, w))

    print("\nMean projected total minus mean actual, by season (" + " / ".join(label for label, _ in VARIANTS) + "):")
    lv = {label: level(p) for label, p in runs.items()}
    for s in sorted(lv["live"]):
        print(f"   {s}-{str(s + 1)[2:]}  " + " / ".join(f"{lv[label][s]:+.3f}" for label, _ in VARIANTS))

    print("\nSLAM / 1U picks at the closing line (2021 on) that change:")
    old, old_d = picks(live), picks(dfn)
    for label in ("defense x1.30", "minutes 1.0", "defense + minutes"):
        print(f"   {label:20s} vs live {changes(old, picks(runs[label]))}")
    print(f"   {'defense + minutes':20s} vs defense alone {changes(old_d, picks(both))}")


if __name__ == "__main__":
    main()
