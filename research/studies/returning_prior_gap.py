"""Returning players and LAST season (Dec 9 2026 formula audit, finding #2).

A missing player is taken out of his team by in_rating = (K x w_last + his games this season) / (K + n), w_last = his
share of last season's games: the starting (last-season) rating only had w_last of him. The returning-player credit
(injuries.arrivals, live since Dec 8 2026) adds back (n - his games) / (K + n), as if the starting rating had ALL of him.
For a player who also missed much of last season, out and back don't add up to the whole player: back credits too little.

Tested on who actually dressed 2021-26 (+ this season as far as data/dressed.csv goes), on top of the live injury
adjustment (1.15x, defensemen's offense x1/6) and the live returning-player rule (trades, better-than-replacement only):

  live     back credit (n - gp) / (K + n)
  missed   players from last season's team who have missed games this season also get the part of last season the starting
           rating lacks: + K x (1 - w_last) / (K + n)
  all      every skater from last season's team who dresses gets 1 - in_rating (the out side's own formula), so a
           player who missed most of last season is credited until this season's games fill the rating in
Off-season arrivals stay out (player-based starting ratings were rejected; the two-season prior was declined).
w_last uses each season's real length (teams.season_games: 2020-21 was 56 games); the out side here keeps
injury_backtest's 82 (only the 2021-22 lookback differs), the same for every variant.

Prints how often the extra part moves a team's goals and the biggest cases, whether it explains goals the live model
missed (slope 1 = right size), the shared scorecard with 90% noise ranges (research/lib/judge.py), accuracy in the
team-games it touches, and the SLAM / 1U picks at the close that change.

Verdict (Dec 9 2026): no change. "missed" was better on every accuracy measure but all within noise (17 SLAM / 1U picks
change); "all" made units worse beyond noise. Run on the model before Dec 9 2026 (re-running now starts from the live
model with defense x1.30 and the minutes fix).

  python3 research/studies/returning_prior_gap.py      # needs data/dressed.csv (research/lib/lineups_hist.py download)
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "lib"))  # shared research helpers
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from judge import ci_row, header, noise, row, scorecard, team_dev  # first: puts src/ on the path

from collections import defaultdict

import numpy as np
import pandas as pd

import injuries
import paths
import players
import split_model as sm
from injury_backtest import adjusted, missing_effects
from injury_position import shrink_d
from returning_players import arrival_effects, combine, effect, expected, picks
from teams import season_games

K = injuries.K
PERIODS = (("2021-23", (2021, 2022)), ("2023-26", (2023, 2025)), ("2026-27 so far", (2026, 2026)))


def arrivals(games, dressed, mode="live", log=None):
    """returning_players.arrival_effects(trades=True, good_only=True) (= live injuries.arrivals) with mode live / missed /
    all (module docstring). {(gameId, team): (d_off list, d_def list)}, positive = the team loses. log: list to append
    (date, team, name, w_last, extra gap, extra offense effect) for players the extra part credits 0.2+ of."""
    dz = dressed[dressed.pos != "G"]
    by_game = {k: set(v) for k, v in dz.groupby(["gameId", "team"]).playerId}
    names = dz.drop_duplicates("playerId").set_index("playerId").name.to_dict()
    sk = pd.read_csv(players.SKATERS)
    tables, out = {}, {}
    played_for = defaultdict(lambda: defaultdict(int))  # (season, team) -> player -> games dressed so far
    team_n = defaultdict(int)                            # (season, team) -> games so far
    teams_this = defaultdict(set)                        # (season, player) -> teams he dressed for this season
    last_team = {}                                       # player -> team he last dressed for
    for g in games.sort_values(["gameDate", "gameId"]).itertuples():
        if g.season not in tables:
            pt = players.player_table(g.season - 1)  # seasons before this one only
            last = sk[sk.season == g.season - 1].drop_duplicates("playerId", keep="last").set_index("playerId")
            tables[g.season] = ({r.playerId: (r.f, r.a, r.toi_pg, r.position) for r in pt.itertuples()},
                                last.games_played.to_dict(), last.team.to_dict(), season_games(g.season - 1))
        pt, gp_last, tm_last, n_last = tables[g.season]
        for team in (g.home, g.away):
            tonight = by_game.get((g.gameId, team))
            if tonight is None:
                continue
            n = team_n[(g.season, team)]
            d_off, d_def = [], []
            if n:
                for p in tonight:
                    if p not in pt:
                        continue  # no NHL history before this season: rated at replacement, nothing to add
                    gp = played_for[(g.season, team)][p]
                    gap = (n - gp) / (K + n)  # this season's games without him (live)
                    if teams_this[(g.season, p)] - {team} and tm_last.get(p) != team:
                        gap += K / (K + n)  # arrived in an in-season trade: the starting rating has none of him (live)
                    elif tm_last.get(p) == team and (mode == "all" or (mode == "missed" and gp < n)):
                        w_last = min(gp_last.get(p, 0) / n_last, 1.0)
                        extra = K * (1 - w_last) / (K + n)  # the part of last season the starting rating lacks
                        gap += extra
                        if log is not None and extra >= 0.2:
                            log.append((g.gameDate, team, names.get(p, p), w_last, extra, effect(pt[p], extra, True)[0]))
                    o, d = effect(pt[p], gap, True)
                    if o or d:
                        d_off.append(-o); d_def.append(-d)
                for p, gp in played_for[(g.season, team)].items():  # traded away: still in the old team's rating (live)
                    if p in tonight or last_team.get(p) == team or p not in pt:
                        continue
                    w_last = min(gp_last.get(p, 0) / n_last, 1.0) if tm_last.get(p) == team else 0.0
                    o, d = effect(pt[p], (K * w_last + gp) / (K + n), True)
                    if o or d:
                        d_off.append(o); d_def.append(d)
            out[(g.gameId, team)] = (d_off, d_def)
            team_n[(g.season, team)] += 1
            for p in tonight:
                played_for[(g.season, team)][p] += 1
                teams_this[(g.season, p)].add(team)
                last_team[p] = team
    return out


def fit(x, y):
    """(slope, 90% range half-width, n) of y on x with an intercept."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 30 or np.std(x) == 0:
        return float("nan"), float("nan"), len(x)
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    return b, 1.645 * np.sqrt(res.var(ddof=2) / ((x - x.mean()) ** 2).sum()), int((x != 0).sum())


def main():
    games = sm.load_split()
    dressed = pd.read_csv(paths.data("dressed.csv"))
    print(f"who dressed: {dressed.gameId.nunique()} games, newest {dressed.gameId.max()}")
    base = sm.walk_split(games, known_starters=False, record_detail=True)
    eff, pos = missing_effects(games, dressed, positions=True)
    out_eff = shrink_d(eff, pos, injuries.D_OFF, 1.0)  # the live injury adjustment (defensemen's offense x1/6)
    sample = []
    arr = {mode: arrivals(games, dressed, mode, log=sample if mode == "all" else None) for mode in ("live", "missed", "all")}
    runs = {mode: adjusted(base, combine(out_eff, a), scale=injuries.SCALE) for mode, a in arr.items()}
    live = runs["live"]
    pub = adjusted(base, combine(out_eff, arrival_effects(games, dressed, trades=True, good_only=True)), scale=injuries.SCALE)
    print(f"sanity: 'live' here vs returning_players.py's live rule, team-goal deviance 2021-23 "
          f"{team_dev(live, games, (2021, 2022)):.5f} vs {team_dev(pub, games, (2021, 2022)):.5f}, 2023-26 "
          f"{team_dev(live, games, (2023, 2025)):.5f} vs {team_dev(pub, games, (2023, 2025)):.5f} (only 2021-22's traded-away "
          f"players differ: 56-game 2020-21)")

    exps = {mode: expected(a, base) for mode, a in arr.items()}
    extra = {mode: {k: exps[mode][k] - exps["live"].get(k, 0.0) for k in exps[mode]} for mode in ("missed", "all")}
    print("\n1. How often the extra part (beyond live) moves a team's projected goals (team-games 2021 on):")
    for mode, e in extra.items():
        v = np.array([x for (gid, t), x in e.items() if gid // 1000000 >= 2021])
        print(f"   {mode:7s} {np.mean(v != 0):5.1%} touched | >= +0.5%: {np.mean(v >= 0.005):5.1%} | >= +1%: {np.mean(v >= 0.01):5.1%}"
              f" | >= +2%: {np.mean(v >= 0.02):5.1%} | average {v.mean():+.3%} | biggest {v.max():+.1%}")
    s = pd.DataFrame(sample, columns=["date", "team", "player", "w_last", "extra_gap", "offense"])
    s = s.sort_values("offense", ascending=False).drop_duplicates(["team", "player"])
    print("\n   Biggest extra offense credits ('all'; first game it applies; w_last = share of last season he played):")
    print("   " + s.head(15).to_string(index=False, float_format=lambda x: f"{x:.3f}").replace("\n", "\n   "))

    print("\n2. Does the extra part explain goals the live model missed? slope of (goals / live - 1) on it; 1 = right size")
    x = live.merge(games[["gameId", "hg", "ag"]], on="gameId")
    rows = [(se, t, gl / lam - 1) for gid, se, h, a, hg, ag, lh, la in
            zip(x.gameId, x.season, x.home, x.away, x.hg, x.ag, x.lam_h, x.lam_a)
            for t, gl, lam in (((gid, h), hg, lh), ((gid, a), ag, la))]
    r = pd.DataFrame(rows, columns=["season", "key", "resid"])
    for mode, e in extra.items():
        r[mode] = r.key.map(e).fillna(0.0)
        cells = []
        for label, (a, b) in PERIODS:
            u = r[r.season.between(a, b)]
            sl, ci, n = fit(u[mode], u.resid)
            cells.append(f"{label} {sl:+.2f} (±{ci:.2f}, {n} touched)")
        print(f"   {mode:7s} " + " | ".join(cells))

    w = 30
    print("\n3. Scorecard (accuracy: lower = better; '*' better beyond noise, '~' within noise, 'x' worse beyond noise)")
    print(header(w))
    print(row("live (back = (n - gp)/(K + n))", scorecard(live, games), w))
    for mode in ("missed", "all"):
        ci = noise(live, runs[mode], games)
        print(row(mode, scorecard(runs[mode], games), w, ci=ci))
        print(ci_row(ci, w))

    print("\n4. Team-goal deviance only in games the extra part moves by 0.5%+ (lower = better):")
    for mode, e in extra.items():
        only = {gid: True for (gid, t), v in e.items() if abs(v) >= 0.005}
        cells = [f"{label} {team_dev(live, games, rng, only):.5f} -> {team_dev(runs[mode], games, rng, only):.5f}"
                 for label, rng in PERIODS[:2]]
        print(f"   {mode:7s} {len(only):5d} games | " + " | ".join(cells))

    print("\n5. SLAM / 1U picks at the closing line (2021 on) that change:")
    old = picks(live)
    for mode in ("missed", "all"):
        new = picks(runs[mode])
        print(f"   {mode:7s} live {len(old)} -> {len(new)} | dropped {len(old.keys() - new.keys())}, added {len(new.keys() - old.keys())}, "
              f"SLAM <-> 1U {sum(old[g] != new[g] for g in old.keys() & new.keys())}")


if __name__ == "__main__":
    main()
