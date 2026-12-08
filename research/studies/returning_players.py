"""Players coming back (Dec 8 2026): the other half of the injury adjustment.

Team ratings add up the whole season. The live injury adjustment removes a missing player only as far as he is IN the
team's rating (injuries.in_rating: a star who has missed half the games is only about half in it), so he is never taken
out twice. Nothing does the reverse: when he RETURNS, the half of him the rating never saw isn't added back, and his
team stays under-rated until enough games with him pile up. Trades are the same story on both sides: the new team's
rating has none of him, and the old team's rating still has him (the live model never removes a traded player).

Tested on who actually dressed 2021-26 (data/dressed.csv), players rated from seasons BEFORE the game (as
injury_backtest.py), on top of the live injury adjustment (1.15x, defensemen's offense x1/6):

  returning         each skater who dresses gets back the part of him this season's games are missing:
                    share x (player - replacement) x (n - his games for the team) / (K + n), n = the team's games so
                    far (a player who arrived in a trade counts the games before he came, too)
  + trades          also in-season trades: the new team gets the part its starting (last-season) rating lacks,
                    K / (K + n); the old team loses a traded-away player by his in_rating, as if he were out
  good players only the same, but only players better than a replacement player count (like the live rule for
                    healthy scratches), so rotating a weak depth player in never lowers a projection

Off-season moves are NOT included (player-based starting ratings were rejected; the two-season prior was declined).

Prints how many team-games get a boost and how big, the biggest cases (sanity check), whether the boost explains goals
the live model missed (slope 1.0 = right size), the shared scorecard with error bars (research/lib/judge.py), accuracy
in the team-games it touches, and how many SLAM / 1U picks at the close change.

Verdict (Dec 8 2026, GitHub Tests run 48116662654): 'returning + trades, good players only' ADOPTED (injuries.arrivals): the
only variant beyond noise (team-goal deviance 2021-23 -0.00104, 90% -0.00216..-0.00001; 2023-26 -0.00036 within noise),
slope 1.21, SLAM+1U at the close within noise (41 picks dropped, 23 added of 652). All four variants were better in both halves.

  python3 research/studies/returning_players.py      # needs data/dressed.csv (research/lib/lineups_hist.py download)
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "lib"))  # shared research helpers
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from judge import ci_row, header, noise, row, scorecard, team_dev  # first: puts src/ on the path

from collections import defaultdict

import numpy as np
import pandas as pd

import dashboard
import history
import injuries
import paths
import players
import split_model as sm
from injury_backtest import adjusted, missing_effects
from injury_position import shrink_d

K, SECS = injuries.K, injuries.SKATER_SECONDS
R_OFF, R_DEF = players.REPLACEMENT


def effect(row, gap, good_only):
    """(offense, defense) effect of `gap` of one player, before SCALE, as injuries._effect (defensemen's offense x D_OFF)."""
    f, a, toi, pos = row
    share = toi / SECS if toi else 0.0
    o = share * (f - R_OFF) * gap * (injuries.D_OFF if pos == "D" else 1.0)
    d = share * (R_DEF - a) * gap
    return (max(o, 0.0), max(d, 0.0)) if good_only else (o, d)


def arrival_effects(games, dressed, trades=False, good_only=False, log=None):
    """{(gameId, team): (d_off list, d_def list)} in injury_backtest's sign (positive = the team loses), so a returning
    player is a NEGATIVE entry. trades: also in-season trades (new team: the prior part; old team: traded-away players
    removed by their in_rating). log: list to append (date, team, name, kind, gap, offense effect) for the sanity check."""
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
                                last.games_played.to_dict(), last.team.to_dict())
        pt, gp_last, tm_last = tables[g.season]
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
                    gap = (n - played_for[(g.season, team)][p]) / (K + n)  # this season's games without him
                    kind = "returning"
                    if trades and teams_this[(g.season, p)] - {team} and tm_last.get(p) != team:
                        gap += K / (K + n)  # arrived in an in-season trade: the starting rating has none of him either
                        kind = "trade in"
                    o, d = effect(pt[p], gap, good_only)
                    if o or d:
                        d_off.append(-o); d_def.append(-d)
                        if log is not None and gap >= 0.3:
                            log.append((g.gameDate, team, names.get(p, p), kind, gap, o))
                if trades:  # dressed for this team this season, last dressed for another: traded away, still in the rating
                    for p, gp in played_for[(g.season, team)].items():
                        if p in tonight or last_team.get(p) == team or p not in pt:
                            continue  # dressed tonight (a new arrival is in the tally with 0 games), or still here (injured /
                            # scratched / minors: the missing side's job)
                        w_last = min(gp_last.get(p, 0) / 82, 1.0) if tm_last.get(p) == team else 0.0
                        o, d = effect(pt[p], (K * w_last + gp) / (K + n), good_only)
                        if o or d:
                            d_off.append(o); d_def.append(d)
            out[(g.gameId, team)] = (d_off, d_def)
            team_n[(g.season, team)] += 1
            for p in tonight:
                played_for[(g.season, team)][p] += 1
                teams_this[(g.season, p)].add(team)
                last_team[p] = team
    return out


def combine(*effs):
    out = defaultdict(lambda: ([], []))
    for eff in effs:
        for k, (do, dd) in eff.items():
            out[k][0].extend(do); out[k][1].extend(dd)
    return dict(out)


def expected(eff, base, scale=injuries.SCALE, min_effect=0.002):
    """{(gameId, team): % change in the team's goals the effects say} (own offense + the opponent's defense side),
    skipping entries below adjusted()'s min_effect as it does."""
    def sums(k):
        kept = [(x, y) for x, y in zip(*eff.get(k, ([], []))) if abs(x) + abs(y) >= min_effect]
        return sum(x for x, _ in kept), sum(y for _, y in kept)
    out = {}
    for gid, h, a in zip(base.gameId, base.home, base.away):
        (h_off, h_def), (a_off, a_def) = sums((gid, h)), sums((gid, a))
        out[(gid, h)] = scale * (-h_off + a_def)
        out[(gid, a)] = scale * (-a_off + h_def)
    return out


def slope(live, games, exp):
    """Slope of (goals / live projection - 1) on what the new part says, 2021-26 and per half."""
    x = live.merge(games[["gameId", "hg", "ag"]], on="gameId")
    x = x[x.season >= 2021]
    rows = [(s, gl / lam - 1, exp.get((gid, t), 0.0)) for gid, s, h, a, hg, ag, lh, la in
            zip(x.gameId, x.season, x.home, x.away, x.hg, x.ag, x.lam_h, x.lam_a) for t, gl, lam in ((h, hg, lh), (a, ag, la))]
    t = pd.DataFrame(rows, columns=["season", "resid", "exp"])
    t = t[t.exp != 0]
    fit = lambda u: (np.polyfit(u.exp, u.resid, 1)[0], len(u)) if len(u) > 10 else (float("nan"), len(u))
    return fit(t), fit(t[t.season <= 2022]), fit(t[t.season >= 2023])


def picks(p):
    """{gameId: call} for the SLAM / 1U picks at the closing line, 2021-26 (as judge.scorecard counts them)."""
    d = history.flagged(p).merge(history.lines()[lambda x: x.gameDate >= 20200801], on=["gameDate", "home", "away"])
    b = history.bet_results(d, "close")
    b = b[b.season >= 2021]
    return {r.gameId: c for r in b.itertuples() if (c := dashboard.call(r, True)) in ("SLAM", "1U")}


def main():
    games = sm.load_split()
    dressed = pd.read_csv(paths.data("dressed.csv"))
    base = sm.walk_split(games, known_starters=False, record_detail=True)
    eff, pos = missing_effects(games, dressed, positions=True)
    live_eff = shrink_d(eff, pos, injuries.D_OFF, 1.0)  # the live injury adjustment (defensemen's offense x1/6)
    live = adjusted(base, live_eff, scale=injuries.SCALE)
    sample = []
    variants = {
        "returning": arrival_effects(games, dressed, log=sample),
        "returning, good players only": arrival_effects(games, dressed, good_only=True),
        "returning + trades": arrival_effects(games, dressed, trades=True, log=sample),
        "returning + trades, good only": arrival_effects(games, dressed, trades=True, good_only=True),
    }

    print("How often the new part moves a team's projected goals (2021-26 team-games):")
    exps = {}
    for label, eff_new in variants.items():
        e = exps[label] = expected(eff_new, base)
        v = np.array([x for (gid, t), x in e.items() if gid // 1000000 >= 2021])
        print(f"  {label:30s} {np.mean(v != 0):5.1%} touched | >= +1%: {np.mean(v >= 0.01):5.1%} | >= +2%: {np.mean(v >= 0.02):5.1%}"
              f" | <= -1%: {np.mean(v <= -0.01):5.1%} | average {v.mean():+.3%} | biggest {v.max():+.1%} / {v.min():+.1%}")

    s = pd.DataFrame(sample, columns=["date", "team", "player", "kind", "gap", "offense"]).drop_duplicates(["team", "player", "kind"])
    print("\nBiggest offense boosts (first game back / after the trade; gap = share of the player the rating was missing):")
    print(s.sort_values("offense", ascending=False).head(15).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\nDoes the new part explain goals the LIVE model missed? (slope 1.0 = right size at 1.15x, 0 = no effect)")
    for label in variants:
        (a, na), (b, nb), (c, nc) = slope(live, games, exps[label])
        print(f"  {label:30s} 2021-26 slope {a:+.2f} ({na} team-games) | 2021-23 {b:+.2f} ({nb}) | 2023-26 {c:+.2f} ({nc})")

    w = 34
    print("\n" + header(w))
    print(row("no injury adjustment", scorecard(base, games), w))
    print(row("live (injuries as live)", scorecard(live, games), w))
    results = {}
    for label, eff_new in variants.items():
        p = results[label] = adjusted(base, combine(live_eff, eff_new), scale=injuries.SCALE)
        ci = noise(live, p, games)
        print(row("+ " + label, scorecard(p, games), w, ci=ci))
        print(ci_row(ci, w))

    print("\nTeam-goal deviance only in games the new part touches by 1%+ (lower = better):")
    for label, p in results.items():
        only = {gid: True for (gid, t), x in exps[label].items() if abs(x) >= 0.01}
        print(f"  {label:30s} {len(only):5d} games | 2021-23 live {team_dev(live, games, (2021, 2022), only):.5f} -> "
              f"{team_dev(p, games, (2021, 2022), only):.5f} | 2023-26 live {team_dev(live, games, (2023, 2025), only):.5f} -> "
              f"{team_dev(p, games, (2023, 2025), only):.5f}")

    print("\nSLAM / 1U picks at the closing line 2021-26 that change (a live-model pick dropped, or a new one added):")
    old = picks(live)
    for label, p in results.items():
        new = picks(p)
        changed = sum(old[g] != new[g] for g in old.keys() & new.keys())
        print(f"  {label:30s} live {len(old)} picks -> {len(new)} | dropped {len(old.keys() - new.keys())}, "
              f"added {len(new.keys() - old.keys())}, SLAM <-> 1U {changed}")


if __name__ == "__main__":
    main()
