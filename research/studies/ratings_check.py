"""Are the team, goalie and player ratings accurate? (Dec 9 2026: the user's question after the formula audit.)

Walk-forward (every game projected only from games before it), with the real starting goalies, in three periods:
2021-23, 2023-26 and this season so far. Nothing here changes the model.

  1. Team projections: each team's projected goals in fifths, projected vs actual, and the slope of actual on projected
     (1.00 = the spread between teams is right; above 1 = too flat, below 1 = too spread out).
  2. Each rating's size: one Poisson fit of every team's goals on its live projection, asking how much each rating
     should count. Size 1.00 = right; above 1 = it should count more (too flat), below 1 = less (too spread out).
     5v5 offense, the opponent's 5v5 defense, power play, the opponent's penalty kill, penalties drawn, the opponent's
     penalties taken, the opposing goalie; plus a level term, so sizes measure the spread only. Each rating enters as its
     share of the projection (5v5 ratings move only the 5v5 part, etc.). 90% ranges from the fit (Poisson, widened for
     overdispersion).
  3. Goalies: starters in fifths of the model's goalie rating at game time: the save factor the model used vs the goals
     per expected goal he actually allowed that game, both relative to the period's average starter.
  4. Players (through the injury and returning-player adjustment, on who actually dressed: data/dressed.csv): slope of
     what the model without the adjustment missed on what the players say, offense side and defense side
     (1.00 = the right size at the live 1.15x).

Result (Dec 9 2026, the model before that day): team projections about right (fifths slope 1.07 / 0.93 / 1.24 for
2021-23 / 2023-26 / 2026-27); goalies well calibrated (size 1.41 / 0.76 / 1.53, ~1 on average); the opponent's 5v5
defense too flat (1.28 / 1.31 / 1.65) -> defense_rating.py, x1.30 adopted; the opponent's penalties-taken rating carries
almost no signal (-0.82 / 0.88 / -0.19) -> penalty_ratings.py, rejected; players, noisy: offense side 1.58 / 1.10,
defense side 2.82 / 1.16. Re-running checks the live model (from Dec 9 2026 with defense x1.30: size ~1.00).

  python3 research/studies/ratings_check.py      # part 4 needs data/dressed.csv (research/lib/lineups_hist.py download)
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "src"))
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "lib"))  # shared research helpers
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import injuries
import model as m
import paths
import split_model as sm

PERIODS = (("2021-23", (2021, 2022)), ("2023-26", (2023, 2025)), ("2026-27 so far", (2026, 2026)))
RATINGS = (("5v5 offense", "o5", "ev"), ("opp. 5v5 defense", "d5", "ev"), ("power play", "opp", "pp"),
           ("opp. penalty kill", "opk", "pp"), ("penalties drawn", "dr", "pp"), ("opp. penalties taken", "tk", "pp"))


def poisson_fit(X, y, offset):
    """Poisson regression log(mean) = offset + b0 + X b by Newton's method: (b, standard errors widened for
    overdispersion)."""
    X1 = np.column_stack([np.ones(len(y)), X])
    b = np.zeros(X1.shape[1])
    with np.errstate(all="ignore"):  # numpy 2.x on Apple Silicon raises false matmul warnings (as model.logit_fit)
        for _ in range(30):
            mu = np.exp(offset + X1 @ b)
            step = np.linalg.solve(X1.T @ (X1 * mu[:, None]), X1.T @ (y - mu))
            b += step
            if np.abs(step).max() < 1e-10:
                break
        mu = np.exp(offset + X1 @ b)
        cov = np.linalg.inv(X1.T @ (X1 * mu[:, None]))
    disp = max(float(np.sum((y - mu) ** 2 / mu) / (len(y) - X1.shape[1])), 1.0)
    return b, np.sqrt(np.diag(cov) * disp)


def ols(X, y):
    """Least squares with an intercept: (slopes, their standard errors)."""
    X1 = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    res = y - X1 @ b
    cov = np.linalg.inv(X1.T @ X1) * res.var(ddof=X1.shape[1])
    return b[1:], np.sqrt(np.diag(cov))[1:]


def sides(p, games):
    """One row per team-game: goals, projection and its parts (from walk_split record_detail + extra_detail)."""
    x = p.merge(games[["gameId", "hg", "ag"]], on="gameId")
    keys = ["ev", "pp", "gadj", "b2badj", "spd"] + [k for _, k, _ in RATINGS]
    out = []
    for s, g in (("home", "hg"), ("away", "ag")):
        d = pd.DataFrame({"season": x.season, "gameId": x.gameId, "goals": x[g], "lam": x[f"lam_{s[0]}"]})
        for k in keys:
            d[k] = x[f"{s}_{k}"].values
        out.append(d)
    return pd.concat(out, ignore_index=True)


def rating_sizes(t):
    """{period: (b, se)}: section 2's Poisson fit on sides() rows (season >= 2021). b[0] = level, b[1..6] = RATINGS in
    order, b[7] = the opposing goalie; size = 1 + b."""
    fits = {}
    for label, (a, b) in PERIODS:
        u = t[t.season.between(a, b)]
        mult = (1 + u.gadj) * (1 + u.b2badj) * (1 + u.spd)
        share = {"ev": u.ev * mult / u.lam, "pp": u.pp * mult / u.lam}
        X = [share[part] * np.log(u[k]) for _, k, part in RATINGS]
        X.append((u.lam - sm.EXTRA / 2) / u.lam * np.log(1 + u.gadj))  # the goalie factor moves all but the fixed extra
        fits[label] = poisson_fit(np.column_stack(X), u.goals.values.astype(float), np.log(u.lam.values))
    return fits


def main():
    games = sm.load_split()
    p = sm.walk_split(games, known_starters=True, record_detail=True, extra_detail=True)
    t = sides(p, games)
    t = t[t.season >= 2021]

    print("1. Team projected goals (real starters): projected vs actual by fifth, and slope of actual on projected")
    for label, (a, b) in PERIODS:
        u = t[t.season.between(a, b)]
        q = pd.qcut(u.lam, 5, labels=False)
        cells = " | ".join(f"{u.lam[q == i].mean():.2f} -> {u.goals[q == i].mean():.2f}" for i in range(5))
        (sl,), (se,) = ols(u.lam.values[:, None], u.goals.values)
        print(f"   {label:15s} {len(u):6d} team-games | {cells} | slope {sl:.2f} (±{1.645 * se:.2f}) | "
              f"level {u.goals.mean() - u.lam.mean():+.3f} a team")

    print("\n2. How much each rating should count (1.00 = right size; >1 too flat, <1 too spread out; 90% range):")
    print(f"   {'rating':22s} " + " ".join(f"{label:>22s}" for label, _ in PERIODS))
    fits = rating_sizes(t)
    for i, name in enumerate([r[0] for r in RATINGS] + ["opposing goalie"]):
        cells = []
        for label, _ in PERIODS:
            b, se = fits[label]
            cells.append(f"{1 + b[i + 1]:.2f} ({1 + b[i + 1] - 1.645 * se[i + 1]:.2f}..{1 + b[i + 1] + 1.645 * se[i + 1]:.2f})")
        print(f"   {name:22s} " + " ".join(f"{c:>22s}" for c in cells))
    print("   rating spread (sd of log rating, team-games): " + ", ".join(
        f"{k} {np.log(t[k]).std():.3f}" for _, k, _ in RATINGS) + f", goalie {np.log(1 + t.gadj).std():.3f}")

    print("\n3. Goalies: model save factor vs what starters allowed, by fifth of the goalie rating (relative to the average starter;")
    print("   below 1.00 = allowed fewer goals per expected goal)")
    starter, by_game, _ = m.load_goalies()
    rows = []
    for r in p[p.season >= 2021].itertuples():
        for side, opp in (("home", r.away), ("away", r.home)):  # home's projection faces the away starter
            pid = starter.get((r.gameId, opp))
            hit = [(xg, gl) for q, xg, gl in by_game.get(r.gameId, ()) if q == pid]
            if pid is not None and hit and hit[0][0] > 0:
                rows.append((r.season, 1 + getattr(r, f"{side}_gadj"), hit[0][0], hit[0][1]))
    gdf = pd.DataFrame(rows, columns=["season", "factor", "xg", "goals"])
    for label, (a, b) in PERIODS:
        u = gdf[gdf.season.between(a, b)].copy()
        avg_f = np.average(u.factor, weights=u.xg)
        avg_r = u.goals.sum() / u.xg.sum()
        u["q"] = pd.qcut(u.factor, 5, labels=False, duplicates="drop")
        cells = []
        for i in sorted(u.q.unique()):
            v = u[u.q == i]
            cells.append(f"{np.average(v.factor, weights=v.xg) / avg_f:.3f} -> {v.goals.sum() / v.xg.sum() / avg_r:.3f}")
        print(f"   {label:15s} {len(u):5d} starts | best goalies first: " + " | ".join(cells))

    print("\n4. Players (injury + returning-player adjustment, who actually dressed): slope of what the model missed on what")
    print("   the players say (1.00 = right size at the live 1.15x)")
    if not _os.path.exists(paths.data("dressed.csv")):
        print("   skipped: no data/dressed.csv")
        return
    from injury_backtest import missing_effects
    from injury_position import shrink_d
    from returning_players import arrival_effects, combine
    dressed = pd.read_csv(paths.data("dressed.csv"))
    eff, pos = missing_effects(games, dressed, positions=True)
    eff = combine(shrink_d(eff, pos, injuries.D_OFF, 1.0), arrival_effects(games, dressed, trades=True, good_only=True))
    S = injuries.SCALE

    def sums(k):
        kept = [(o, d) for o, d in zip(*eff[k]) if abs(o) + abs(d) >= 0.002]  # the live listing cutoff
        return sum(o for o, _ in kept), sum(d for _, d in kept)
    x = p.merge(games[["gameId", "hg", "ag"]], on="gameId")
    rows = []
    for r in x[x.season >= 2021].itertuples():
        if (r.gameId, r.home) not in eff or (r.gameId, r.away) not in eff:
            continue
        (h_off, h_def), (a_off, a_def) = sums((r.gameId, r.home)), sums((r.gameId, r.away))
        rows.append((r.season, r.hg / r.lam_h - 1, -S * h_off, S * a_def))
        rows.append((r.season, r.ag / r.lam_a - 1, -S * a_off, S * h_def))
    pl = pd.DataFrame(rows, columns=["season", "resid", "off", "def"])
    for label, (a, b) in PERIODS:
        u = pl[pl.season.between(a, b)]
        if len(u) < 100:
            print(f"   {label:15s} not enough team-games with lineups ({len(u)})")
            continue
        (bo, bd), (so, sd_) = ols(u[["off", "def"]].values, u.resid.values)
        print(f"   {label:15s} {len(u):6d} team-games | offense side {bo:.2f} (±{1.645 * so:.2f}; {int((u.off != 0).sum())} with one) | "
              f"defense side {bd:.2f} (±{1.645 * sd_:.2f}; {int((u['def'] != 0).sum())} with one)")


if __name__ == "__main__":
    main()
