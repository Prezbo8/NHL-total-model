"""Should the 5v5 defense rating count more? (Dec 9 2026, follow-up to research/studies/ratings_check.py.)

ratings_check.py (real starters) measured the opposing team's 5v5 defense rating as too flat: it should count 1.28x
(90% 1.01..1.54) in 2021-23, 1.31x (1.07..1.55) in 2023-26 and 1.65x this season so far, while 5v5 offense is about
right. The defense rating is xG against only (the goalie handles goals vs xG), built like offense: last season pulled
REGRESS (0.33) back to average and worth K (15) games. xG against may repeat better than offense's goals + xG mix, so it
may need less pulling.

Two ways to let it count more, each picked on 2021-23 only (lowest team-goal deviance) and judged on 2023-26:
  less pull   its own K (15 live, 10, 7, 5) x REGRESS (0.33 live, 0.2, 0.1, 0)   (walk_split def_k / def_regress)
  exponent    the opposing defense's distance from this season's average defense counts x1.15 / 1.3 / 1.45 / 1.6
              (walk_split def_exp; an average defense and the league level don't move)

Prints the grid (team-goal deviance by half, early season, this season, and the defense size re-measured as in
ratings_check.py: 1.00 = right), then for each family's pick: the shared scorecard with 90% noise ranges
(research/lib/judge.py), each season's level, and the SLAM / 1U picks at the close that change.

Verdict (Dec 9 2026): exponent 1.30 ADOPTED (model.DEF_EXP), together with the minutes fix (defense_minutes.py).
Picked on 2021-23; on 2023-26: team-goal deviance -0.00027 and first 20 games +0.00097 (both within noise), line log loss
-0.0005 at the open and the close (better beyond noise), units within noise, level unchanged; defense size 1.28 / 1.31
-> 0.99 / 1.01; 69 of 662 SLAM / 1U picks dropped, 53 added, 36 SLAM <-> 1U. Less pull rejected: its 2021-23 pick
(REGRESS 0) was worse on 2023-26, first 20 games beyond noise. "live" in the output = the model before Dec 9 2026.

  python3 research/studies/defense_rating.py
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "lib"))  # shared research helpers
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from judge import ci_row, early, header, noise, row, scorecard, team_dev  # first: puts src/ on the path

import split_model as sm
from ratings_check import PERIODS, rating_sizes, sides
from returning_players import picks

PULL = [(k, r) for k in (15, 10, 7, 5) for r in (0.33, 0.2, 0.1, 0.0)]
EXPONENTS = (1.15, 1.3, 1.45, 1.6)
ACC = ("dev 21-23", "dev 23-26", "early 21-23", "early 23-26", "dev 26-27")
BEFORE = {"def_exp": 1.0, "minutes": 0.0}  # the model these studies were run on: both switches went live Dec 9 2026


def run(games, **kw):
    """walk_split as the backtest (usual-starter guess), with the detail the size check needs, starting from the model
    before Dec 9 2026 (BEFORE: also used by penalty_ratings.py and defense_minutes.py) so the recorded numbers come out."""
    return sm.walk_split(games, known_starters=False, record_detail=True, extra_detail=True, **{**BEFORE, **kw})


def acc(p, games):
    """Team-goal deviance: 2021-23, 2023-26, each one's early season (a team's first 20 games), 2026-27 so far."""
    ef = early(p)
    return (team_dev(p, games, (2021, 2022)), team_dev(p, games, (2023, 2025)), team_dev(p, games, (2021, 2022), ef),
            team_dev(p, games, (2023, 2025), ef), team_dev(p, games, (2026, 2026)))


def sizes(p, games, idx):
    """1 + the ratings_check size fit's coefficient idx (2 = 5v5 defense, 5 = drawn, 6 = taken) per period."""
    t = sides(p, games)
    fits = rating_sizes(t[t.season >= 2021])
    return [1 + fits[label][0][idx] for label, _ in PERIODS]


def grid(games):
    """[(family, label, walk_split kwargs, projections, acc, defense sizes)] for live + both families."""
    rows = [("pull", f"K {k:2d}, REGRESS {r:.2f}", {} if (k, r) == (15, 0.33) else {"def_k": k, "def_regress": r}) for k, r in PULL]
    rows += [("exp", f"exponent {e:.2f}", {"def_exp": e}) for e in EXPONENTS]
    out = []
    for fam, label, kw in rows:
        p = run(games, **kw)
        out.append((fam, label, kw, p, acc(p, games), sizes(p, games, 2)))
    return out


def choose(games, results=None):
    """The walk_split kwargs with the lowest team-goal deviance on 2021-23 across both families ({} = live)."""
    return min(results or grid(games), key=lambda x: x[4][0])[2]


def level(p):
    """Mean projected total minus mean actual, by season."""
    return {s: x.proj.mean() - x.total.mean() for s, x in p.groupby("season")}


def main():
    games = sm.load_split()
    res = grid(games)
    live = res[0][3]
    picks_fam = {fam: min((x for x in res if x[0] == fam), key=lambda x: x[4][0]) for fam in ("pull", "exp")}
    best23 = min(res, key=lambda x: x[4][1])
    print("Grid (team-goal deviance, lower = better; defense size 1.00 = right, re-measured with the setting on):")
    print(f"   {'setting':22s} " + " ".join(f"{c:>11s}" for c in ACC) + "   defense size 21-23 / 23-26 / 26-27")
    for fam, label, kw, p, a, sz in res:
        tag = ("  <- live" if not kw else "") + ("  <- pick" if picks_fam[fam][2] == kw and kw else "") + \
              ("  (best 2023-26)" if best23[2] == kw else "")
        print(f"   {label:22s} " + " ".join(f"{v:11.5f}" for v in a) + "   " + " / ".join(f"{v:.2f}" for v in sz) + tag)

    w = 30
    print("\nPicks (chosen on 2021-23 deviance only), scorecard vs live ('*' better beyond noise, '~' within, 'x' worse beyond):")
    print(header(w))
    print(row("live", scorecard(live, games), w))
    for fam, x in picks_fam.items():
        if not x[2]:
            print(f"{fam}: live is the best setting on 2021-23")
            continue
        ci = noise(live, x[3], games)
        print(row(x[1], scorecard(x[3], games), w, ci=ci))
        print(ci_row(ci, w))

    print("\nMean projected total minus mean actual, by season (live / picks):")
    lv = level(live)
    lp = {fam: level(x[3]) for fam, x in picks_fam.items()}
    for s in sorted(lv):
        print(f"   {s}-{str(s + 1)[2:]}  {lv[s]:+.3f} / " + " / ".join(f"{lp[f][s]:+.3f}" for f in lp))

    print("\nSLAM / 1U picks at the closing line (2021 on) that change:")
    old = picks(live)
    for fam, x in picks_fam.items():
        new = picks(x[3])
        print(f"   {x[1]:22s} live {len(old)} -> {len(new)} | dropped {len(old.keys() - new.keys())}, added {len(new.keys() - old.keys())}, "
              f"SLAM <-> 1U {sum(old[g] != new[g] for g in old.keys() & new.keys())}")
    sd = lambda p: p[p.season >= 2021].proj.std()
    print("\nSpread of projected totals (sd, 2021 on): live " + f"{sd(live):.3f} | " +
          " | ".join(f"{x[1]} {sd(x[3]):.3f}" for x in picks_fam.values()))


if __name__ == "__main__":
    main()
