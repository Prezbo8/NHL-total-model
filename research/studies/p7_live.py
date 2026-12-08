"""Live P(7+) check (Nov 10 2026 audit item 1.6: check P(7+) on live games at ~400-500 games; run Dec 8 2026).

P(7+) is fit on 2022 to last season (model.today: fit_calibration) and was checked on the 2023-26 backtest
(research/studies/p7_calibration.py, the dashboard's calibration chart). This checks it on this season's games: the last
pre-game P(7+) of every finished game in the paper log (the same games and numbers as the dashboard's Projection
accuracy), against how often the game went 7+. Error bars: bootstrap over game nights (games on one night share
conditions), middle 90%.

  1. Overall: predicted vs actual 7+ rate.
  2. By P(7+) bin (the dashboard chart's bins): predicted, actual with its range, the backtest's actual for the bin.
  3. Calibration line: logistic fit of went-7+ on logit(P(7+)). Intercept 0 and slope 1 = calibrated; slope above 1 =
     the spread is too narrow (high-P(7+) games go 7+ even more often than it says), below 1 = too wide.
  4. Skill: log loss of P(7+) vs a flat guess (the 7+ rate of the seasons P(7+) was fit on, known beforehand), per game;
     positive = P(7+) beats the flat guess. Live vs the backtest (each backtest season walk-forward, like the live fit).

Verdict (Dec 8 2026, 477 games, GitHub Tests run 48116662654): no change. Overall +1.2% (90% -2.5..+4.9), the three big bins
inside their ranges, beats the flat guess by more than the backtest did. Watch: slope 2.00 (1.03..2.88; backtest 0.85) and
0 of 12 games under 40% went 7+: recheck at ~1,000 games.

  python3 research/studies/p7_live.py
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "src"))

import numpy as np
import pandas as pd

import dashboard
import model as m
import paper
import split_model as sm

N, LEVEL = 1000, 0.90


def backtest_games(p):
    """2023-26, P(7+) walk-forward (fit on 2022..season-1) and the flat guess from the same seasons."""
    rows = []
    for s in range(2023, 2026):
        train = p[p.season.between(2022, s - 1)]
        cal = m.fit_calibration(train)
        x = p[p.season == s]
        rows.append(pd.DataFrame({"night": x.gameDate.values, "p": m.p_from(cal, 7, x.proj.values, (x.lam_h - x.lam_a).abs().values),
                                  "y": (x.total >= 7).values.astype(float), "flat": (train.total >= 7).mean()}))
    return pd.concat(rows, ignore_index=True)


def live_games(flat):
    """This season's finished games: last pre-game P(7+) (dashboard.current) and whether it went 7+."""
    log = pd.read_csv(paper.LOG)
    s = dashboard.current(log[log.final_total.notna()])
    s = s[s.p7.notna()]
    return pd.DataFrame({"night": s.date.values, "p": s.p7.astype(float).values, "y": (s.final_total >= 7).values.astype(float),
                         "flat": flat, "retro": dashboard.retro(s).values})


def boot(d, stat, seed=0):
    """(value, low, high): stat on d, and the middle LEVEL of N resamples of game nights."""
    d = d.reset_index(drop=True)
    rows = list(d.groupby("night").indices.values())
    rs = np.random.default_rng(seed)
    vals = [stat(d.iloc[np.concatenate([rows[i] for i in rs.integers(0, len(rows), len(rows))])]) for _ in range(N)]
    lo, hi = np.nanquantile(vals, [(1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2])
    return stat(d), lo, hi


def line(d):
    """(intercept, slope) of the logistic fit of went-7+ on logit(P(7+))."""
    x = np.log(d.p / (1 - d.p)).values
    return tuple(m.logit_fit(x[:, None], d.y.values))


def ll(p, y):
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def gain(d):
    """Log loss of the flat guess minus that of P(7+), per game (positive = P(7+) is better)."""
    return float((ll(d.flat, d.y) - ll(d.p, d.y)).mean())


def fmt(v, pct=True):
    a, lo, hi = v
    return f"{a:+.1%} ({lo:+.1%}..{hi:+.1%})" if pct else f"{a:+.3f} ({lo:+.3f}..{hi:+.3f})"


def main():
    p = sm.walk_split(sm.load_split(), known_starters=False)
    bt = backtest_games(p)
    live = live_games((p[p.season.between(2022, 2025)].total >= 7).mean())
    print(f"Live: {len(live)} finished games this season ({int(live.retro.sum())} retroactive) on {live.night.nunique()} nights | "
          f"backtest 2023-26: {len(bt)} games. Ranges = middle {LEVEL:.0%} of {N} resamples of game nights.\n")

    print("1. Overall: predicted vs actual 7+ rate")
    for label, d in (("live", live), ("live, no retroactive", live[~live.retro]), ("backtest 2023-26", bt)):
        diff = boot(d, lambda x: x.y.mean() - x.p.mean())
        print(f"   {label:22s} predicted {d.p.mean():.1%}, actual {d.y.mean():.1%}, actual - predicted {fmt(diff)}")

    print("\n2. By P(7+) bin (the dashboard chart's bins)")
    print(f"   {'bin':10s} {'games':>5s} {'predicted':>9s} {'actual':>7s} {'actual 90% range':>17s}   {'backtest actual':>15s}  predicted inside the range?")
    edges = (0.0,) + dashboard.CAL_EDGES + (1.01,)
    bt_bins = {b[0]: b for b in dashboard.calibration_bins(bt.p, bt.y)}
    for (label, n, pred, act), lo_hi in zip(dashboard.calibration_bins(live.p, live.y),
                                            [e for e in zip(edges, edges[1:]) if ((live.p >= e[0]) & (live.p < e[1])).any()]):
        inside = lambda x, lo_hi=lo_hi: x[(x.p >= lo_hi[0]) & (x.p < lo_hi[1])].y.mean()
        _, lo, hi = boot(live, inside)
        b = bt_bins.get(label)
        print(f"   {label:10s} {n:5d} {pred:9.1%} {act:7.1%} {lo:8.1%}..{hi:6.1%}   {(f'{b[3]:.1%} ({b[1]})' if b else '-'):>15s}  "
              f"{'yes' if lo <= pred <= hi else 'NO'}")

    print("\n3. Calibration line: went 7+ ~ logit(P(7+)) (calibrated = intercept 0, slope 1)")
    for label, d in (("live", live), ("backtest 2023-26", bt)):
        a = boot(d, lambda x: line(x)[0])
        b = boot(d, lambda x: line(x)[1])
        print(f"   {label:18s} intercept {fmt(a, False)} | slope {fmt(b, False)}")

    print("\n4. Skill: log loss vs a flat guess, per game (positive = P(7+) beats the flat guess)")
    print(f"   flat guess live = {live.flat.iloc[0]:.1%} (2022-26 7+ rate); backtest = each season's earlier seasons")
    for label, d in (("live", live), ("backtest 2023-26", bt)):
        print(f"   {label:18s} {fmt(boot(d, gain), False)}  (log loss P(7+) {ll(d.p, d.y).mean():.4f}, flat {ll(d.flat, d.y).mean():.4f})")


if __name__ == "__main__":
    main()
