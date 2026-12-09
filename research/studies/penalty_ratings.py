"""Penalty ratings: pull penalties drawn / taken more toward average, then re-test the minutes fix (Dec 9 2026,
follow-up to research/studies/minutes_add_up.py and ratings_check.py).

minutes_add_up.py: only ~60% of the PP minutes a matchup is projected to get beyond average actually happen (actual PP
minutes on projected: slope 0.56 in 2021-23, 0.61 in 2023-26), and ratings_check.py found the opponent's penalties-taken
rating carries almost no signal (size -0.82 / 0.88 / -0.19). Penalties drawn / taken are rated like 5v5: last season
pulled 0.33 back to average, worth K = 15 games. Penalty counts swing a lot from game to game, so they may need far more
pulling. The minutes fix (5v5 minutes shrink when PP minutes grow) gained accuracy but moved 136 of 662 SLAM / 1U picks:
with steadier PP minutes it may keep the gain and move fewer.

  1. Grid, picked on 2021-23 only (lowest team-goal deviance), judged on 2023-26: penalties K (15 live, 25, 40, 60, 100,
     200) x REGRESS (0.33 live, 0.5, 0.67, 0.85) (walk_split pen_k / pen_regress); each with the PP-minutes slope
     (1.00 = the projected PP minutes are real) and the drawn / taken sizes (ratings_check.py; 1.00 = right).
  2. The minutes fix on top of the pick, share 0.25 / 0.5 / 0.75 / 1.0, the share also picked on 2021-23.
  3. Scorecard with 90% noise ranges (research/lib/judge.py), each season's level and the SLAM / 1U picks at the close
     that change, for: the penalty pick, + minutes, minutes alone (1.0, as minutes_add_up.py), the defense pick
     (research/studies/defense_rating.py) and everything together.

Verdict (Dec 9 2026): REJECTED. The 2021-23 pick hit the edge of the grid (K 200, REGRESS 0.85) and failed on 2023-26:
first 20 games worse beyond noise, line log loss worse, SLAM+1U -15.7u at the close; its 2021-23 gain was a level shift
(2025-26 mean projected minus actual -0.174 -> -0.282). The minutes fix went live without it (defense_minutes.py).
"live" in the output = the model before Dec 9 2026 (defense_rating.BEFORE).

  python3 research/studies/penalty_ratings.py
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "lib"))  # shared research helpers
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from judge import ci_row, header, noise, row, scorecard  # first: puts src/ on the path

import split_model as sm
from defense_rating import ACC, acc, choose, level, run, sizes
from minutes_add_up import HALVES, fit
from returning_players import picks

KS = (15, 25, 40, 60, 100, 200)
REGRESS = (0.33, 0.5, 0.67, 0.85)
SHARES = (0.25, 0.5, 0.75, 1.0)


def pp_slopes(p, games):
    """Slope of actual PP minutes (both teams) on the projected ones, per period of minutes_add_up.HALVES."""
    x = p.merge(games[["gameId", "pp_iceTime", "pk_iceTime"]], on="gameId")
    proj, act = (x.home_pp_time + x.away_pp_time) / 60, (x.pp_iceTime + x.pk_iceTime) / 60
    return [fit(proj[x.season.between(a, b)], act[x.season.between(a, b)])[0] for _, (a, b) in HALVES]


def describe(kw):
    if not kw:
        return "live"
    names = {"pen_k": "pen K", "pen_regress": "pen REG", "minutes": "minutes", "def_k": "def K", "def_regress": "def REG",
             "def_exp": "def exp"}
    return ", ".join(f"{names[k]} {v:g}" for k, v in kw.items())


def main():
    games = sm.load_split()
    res = []
    for k in KS:
        for r in REGRESS:
            kw = {} if (k, r) == (15, 0.33) else {"pen_k": k, "pen_regress": r}
            p = run(games, **kw)
            res.append((kw, p, acc(p, games), pp_slopes(p, games), sizes(p, games, 5)[:2], sizes(p, games, 6)[:2]))
    live = res[0][1]
    pick = min(res, key=lambda x: x[2][0])
    best23 = min(res, key=lambda x: x[2][1])
    print("1. Penalty ratings grid (team-goal deviance, lower = better; PP-minutes slope 1.00 = real; sizes 1.00 = right)")
    print(f"   {'setting':22s} " + " ".join(f"{c:>11s}" for c in ACC) + "   PP min slope 21-23/23-26/26-27   drawn size   taken size")
    for kw, p, a, sl, dr, tk in res:
        tag = ("  <- live" if not kw else "") + ("  <- pick" if kw and kw == pick[0] else "") + ("  (best 2023-26)" if kw == best23[0] else "")
        print(f"   {describe(kw):22s} " + " ".join(f"{v:11.5f}" for v in a) + "   " + " / ".join(f"{v:.2f}" for v in sl)
              + f"   {dr[0]:.2f} / {dr[1]:.2f}   {tk[0]:.2f} / {tk[1]:.2f}" + tag)

    print("\n2. The minutes fix on top of the penalty pick (share of the extra PP minutes taken out of 5v5):")
    mins = [(0.0, pick[1], pick[2])]
    for s in SHARES:
        p = run(games, **pick[0], minutes=s)
        mins.append((s, p, acc(p, games)))
    share = min(mins, key=lambda x: x[2][0])
    for s, p, a in mins:
        print(f"   minutes {s:4.2f}            " + " ".join(f"{v:11.5f}" for v in a) + ("  <- pick" if s == share[0] else ""))

    d_kw = choose(games)
    variants = [("penalty pick", pick[0]), ("penalty pick + minutes", {**pick[0], "minutes": share[0]} if share[0] else pick[0]),
                ("minutes alone (1.0)", {"minutes": 1.0}), ("defense pick", d_kw),
                ("all together", {**pick[0], **({"minutes": share[0]} if share[0] else {}), **d_kw})]
    runs = {label: (kw, run(games, **kw) if kw else live) for label, kw in variants}

    w = 30
    print("\n3. Scorecard vs live ('*' better beyond noise, '~' within, 'x' worse beyond):")
    for label, (kw, _) in runs.items():
        print(f"   {label}: {describe(kw)}")
    print(header(w))
    print(row("live", scorecard(live, games), w))
    for label, (kw, p) in runs.items():
        if not kw:
            print(f"{label}: same as live")
            continue
        ci = noise(live, p, games)
        print(row(label, scorecard(p, games), w, ci=ci))
        print(ci_row(ci, w))

    print("\n   Mean projected total minus mean actual, by season (live, then the variants in order):")
    lv, lvs = level(live), [level(p) for _, p in runs.values()]
    for s in sorted(lv):
        print(f"   {s}-{str(s + 1)[2:]}  {lv[s]:+.3f} | " + " | ".join(f"{x[s]:+.3f}" for x in lvs))

    print("\n   SLAM / 1U picks at the closing line (2021 on) that change:")
    old = picks(live)
    for label, (kw, p) in runs.items():
        new = picks(p)
        print(f"   {label:24s} live {len(old)} -> {len(new)} | dropped {len(old.keys() - new.keys())}, added {len(new.keys() - old.keys())}, "
              f"SLAM <-> 1U {sum(old[g] != new[g] for g in old.keys() & new.keys())}")
    print("\n   PP-minutes slope (1.00 = real), 21-23 / 23-26 / 26-27: " +
          " | ".join(f"{label} " + "/".join(f"{v:.2f}" for v in pp_slopes(p, games)) for label, (kw, p) in runs.items()))


if __name__ == "__main__":
    main()
