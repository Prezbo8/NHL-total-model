"""Build docs/index.html (GitHub Pages dashboard) from data/paper_trades.csv.

  python3 src/dashboard.py
"""
import html
import json
import re
import os
from datetime import date

import numpy as np
import pandas as pd

import grade
import paper
import paths
import split_model
from teams import COLORS, SECONDARY, TEAMS

OUT = os.path.join(paths.DOCS_DIR, "index.html")

# backtest numbers (strict 2020-21+ data, frozen rule, research/lib/history.py): the Tests workflow recomputes them on every
# push and fails when the model no longer matches (Nov 4 2026: this table still showed Oct 3's numbers)
BACKTEST = [  # season, open bets, open ROI, close bets, close ROI
    ("2021-22", 404, 3.1, 406, 4.1), ("2022-23", None, None, 213, 3.0), ("2023-24", 6, 27.8, 9, 16.0),
    ("2024-25", 42, 16.7, 46, 14.7), ("2025-26", 106, 7.2, 123, 5.3),
]
BACKTEST_TOTAL = (558, 5.2, 797, 4.7)  # 2021-26: open bets, open ROI, close bets, close ROI
BACKTEST_HEADLINE = (154, 10.6, 391, 5.4)  # 2022-26, the headline: 2021-22's cutoff comes from the cold-start season (no history)

SCALE = 4.5  # projected-goal bars run 0 -> 4.5 goals


TIPS = {
    "Moves": "A log of every model run for this game (about hourly, frozen at puck drop): the change in the total and what caused it (a goalie switch, players out / back in, or ratings / other data such as games finished elsewhere and refreshed stats), plus anything else the scraper picked up (goalie confirmed, day-to-day players, a new projected lineup, the line moving), or no change. Each team's change is split by how much each factor moved; small leftovers count as ratings / other.",
    "KP attack": "How much the team's projected goals drop if this player sits (the model's injury adjustment: his ice time × how much better he is than a replacement-level player × how much of him is in the team's rating). Players ranked by this number. OUT players are already taken off the projection.",
    "KP defense": "How much the OPPONENT's projected goals rise if this player sits (same injury adjustment, defensive side). Players ranked by this number. OUT players are already in the projection. Rough guide only: tested on 2021-26, this side is too small and noisy to prove on its own.",
    "Proj total": "Projected total goals for the game (away + home), from the model.",
    "P(7+)": "Model's chance of 7 or more total goals, from the projected total and how evenly matched the teams are. 7+ wins an over 6.5 and an over 6 (exactly 6 pushes an over 6). NHL average ≈ 45%.",
    "Line": "Consensus total (Action Network): opening line → line when logged (on results: logged line → closing line). ↑/↓ = which way it moved. When the consensus feed is down, DraftKings' line from ESPN is used (marked 'DK backup'), or the game's last saved line ('saved').",
    "Over price": "Consensus price for the over at the logged line (American odds: −120 = risk 120 to win 100; +110 = risk 100 to win 110).",
    "Best over": "Best-value over at 6 or 6.5 across DraftKings, FanDuel, BetRivers, BetMGM and Caesars, chosen with the model's probabilities (an over 6 can push).",
    "Total goals": "Final total goals (a shootout winner counts as one goal, as sportsbooks settle it).",
    "vs line": "Did the game go over or under the line that was logged before it started?",
    "Pick": "The call (SLAM / 1U / PASS / AVOID) and how it did at the logged consensus line. SLAM / 1U: W = went over (units at 1 unit risked). PASS / AVOID: ✓ = stayed under, ✗ = went over.",
    "Best book": "Same pick at the best sportsbook price (the 'Best over' book), in units.",
    "Team": "Team, away first then home.",
    "5v5": "Goals this team should score at full strength (5 skaters vs 5). Most of a team's goals come from here.",
    "PP": "Goals this team should score on the power play: how good its power play is, how bad the other team's penalty kill is, and how many penalties are expected.",
    "Oth": "Goals from everything else (4-on-4, overtime, empty nets, shorthanded goals, the shootout winner's goal). A league-average number, nearly the same for every team (it moves a hair with the goalie, back-to-back and speed adjustments), so it has no colors.",
    "Gl": "How the other team's goalie changes this team's scoring. + = weak goalie, more goals. − = strong goalie, fewer goals.",
    "B2B": "Tired legs: a team that played yesterday scores 8% less. A team whose opponent played yesterday scores 6.5% more.",
    "Spd": "How fast this team skates compared with the opponent (20+ mph bursts last season). Fast teams score a bit more and allow a bit less.",
    "Inj": "Injuries and lineups: this team's missing scorers (fewer goals) and scorers back from missing games or new in a trade (more goals), plus the same for the other team's defenders.",
    "Elim": "Late-season motivation (about March on): a team already eliminated from the playoffs allows ~4.4% more goals and scores ~1% fewer. Shown only on days with an eliminated team.",
    "Rank tag": "Team rankings as of this game day, against a league-average opponent: OFF = goals scored (1 = most), DEF = goals its skaters allow (1 = fewest). Goalies and back-to-backs not included. Full tables under Team rankings.",
    "Unit ranks": "Team ranks as of this game day, against a league-average opponent. 5v5 OFF = 5-on-5 goals scored, 5v5 DEF = 5-on-5 goals its skaters allow, PP OFF = power-play goals, PP DEF = power-play goals allowed (penalty kill × penalties taken). 1 = best of 32. Goalies and back-to-backs not included.",
    "5v5 OFF": "This team's 5-on-5 attack: goals a game against an average defense, and its rank of 32 (1 = most). Colored for this team's scoring.",
    "5v5 OPP DEF": "The opponent's 5-on-5 defense: goals a game it allows to an average attack, and its rank (1 = fewest allowed, the toughest). Colored for this team's scoring: green = an easy defense to score on.",
    "PP OFF": "This team's power play: power-play goals a game against an average penalty kill (PP strength × penalties it draws), and its rank (1 = most). Colored for this team's scoring.",
    "PP OPP DEF": "The opponent's penalty kill and penalty habits: power-play goals a game it allows, and its rank (1 = fewest allowed). Colored for this team's scoring: green = easy to score on.",
    "Rank OFF composite": "Total Offense score: the nine stats combined (z-scores weighted by how well each predicts future goals). 0 = league average, + = better. Rank 1 = best offense.",
    "Rank DEF composite": "Total Defense score: the nine stats allowed combined (weighted by how well each predicts future goals allowed). 0 = league average, + = better (allows less). Rank 1 = best defense.",
    "Rank OFF total": "Goals this team would score against a league-average opponent: 5v5 + power play + other situations, with team speed. Rank 1 = most.",
    "Rank OFF 5v5": "Its 5-on-5 goals against an average defense (xG/goals blend). Rank 1 = most.",
    "Rank OFF PP": "Its power-play goals against an average penalty kill: PP strength × how many penalties it draws. Rank 1 = most.",
    "Rank DEF total": "Goals its skaters would allow to a league-average offense (goalie rated separately). Rank 1 = fewest.",
    "Rank DEF 5v5": "5-on-5 goals it allows to an average offense. Rank 1 = fewest.",
    "Rank OFF sched": "Strength of schedule this season: the defenses this team has faced, judged by their Total Defense scores. #1 = toughest. % = how many more (+) or fewer (−) goals those defenses allow than average, so − means it has scored against good defenses.",
    "Rank DEF sched": "Strength of schedule this season: the offenses this team has faced, judged by their Total Offense scores. #1 = toughest. % = how many more (+) or fewer (−) goals those offenses score than average, so + means it has defended against good offenses.",
    "Rank adj": "Total rank after correcting every stat for the schedule behind it (last season's opponents count as ~10 games, this season's games 1 each). ↑/↓ = places gained/lost vs the raw rank. Display only: projections use the raw ratings.",
    "Rank DEF PK": "Power-play goals it allows: penalty-kill quality × how many penalties it takes. Rank 1 = fewest.",
    "Proj": "Projected goals = (5v5 + PP + Oth) × goalie × back-to-back × team speed × injury adjustments.",
    "HIGH": "Projected {cutoff:.3f}+ goals (the high-scoring cutoff: top 40% of last season's team projections). An OVER FLAG needs both teams HIGH.",
    "Confirmed": "Starter confirmed (DailyFaceoff). Refreshed every run.",
    "Likely": "Starter expected but not confirmed yet (DailyFaceoff).",
    "Projected": "Starter not announced yet: DailyFaceoff's guess, or this team's usual recent starter.",
    "OVER FLAG": "The model's pick: both teams projected high-scoring and the line is 6 or 6.5. Bet the OVER at the 'Best over' book. These are the picks that count in the record.",
    "Lineups": "Projected lineup source (DailyFaceoff line combinations, checked against the official NHL roster). A reporter name = tonight's lineup; 'last game's lineup' = not updated for tonight yet. Regulars missing from the lineup are treated as out (scratch).",
    "SLAM": "Flagged over where both teams are good or great at 5-on-5. Went over 55% (opening line) / 58% (closing line) in 2021-26 (tier cutoffs cut only from the two seasons before each one; the rule itself was chosen on 2021-26).",
    "1U": "Flagged over where one team is great at 5-on-5 (above 2.22) but the other isn't good. Went over 70% (opening line) / 71% (closing line) in 2021-26 (tier cutoffs cut only from the two seasons before each one; the rule itself was chosen on 2021-26).",
    "PASS": "Flagged over, but neither team is great at 5-on-5 and they aren't both good. No bet: these went over 56.5% (opening line, only 62 games) / 50.5% (closing line) in 2021-26 (tier cutoffs cut only from the two seasons before each one; the rule itself was chosen on 2021-26).",
    "AVOID": "Not flagged, or flagged but both teams face a Strong or Good goalie. These went over only 46.5% (opening line) / 49% (closing line) in 2021-26 (tier cutoffs cut only from the two seasons before each one; the rule itself was chosen on 2021-26).",
    "Paper bet": "The paper-trading record's pick: flagged at the last model run before puck drop, graded at the closing consensus total and over price (6 or 6.5 closes only; when the consensus feed was down, the last pre-game line, possibly DraftKings' via ESPN).",
    "Near miss": "{team} missed the {cutoff:.2f}-goal high-scoring cutoff by only {gap:.3f}. Not a bet: the over rule needs both teams over the cutoff (and a 6 or 6.5 line). Shown so close calls are easy to spot.",
    "B2B tag": "Played yesterday: the model cuts this team's scoring ~8% and raises its opponent's ~6.5%.",
}


# Breakdown tiers (scoring side; higher = better for an over): trash/bad/mid/good/great cutoffs.
# 5v5, PP, Gl, Spd = quintiles of 2024-26 team-games; B2B is discrete; Inj is a judgment call (live log only).
# RULE (Nov 10 2026, research/studies/walk_forward_tiers.py): each season's cutoffs = quintiles of the TWO SEASONS BEFORE it
# (2026-27: 2024-26). Each October the monthly check (src/retune.py) reports the new ones; apply them then.
# 5v5 re-cut Dec 9 2026 (same 2024-26 rule) when the opposing defense started counting 1.3x (model.DEF_EXP, MINUTES).
TIERS = {"ev": (1.80, 1.93, 2.06, 2.22), "pp": (0.46, 0.53, 0.59, 0.65), "gadj": (-0.052, -0.030, -0.014, 0.004),
         "spd": (-0.019, -0.006, 0.005, 0.018), "inj": (-0.02, -0.005, 0.005, 0.015)}
TIER_NAMES = ("trash", "bad", "mid", "good", "great")
CALLS = ("SLAM", "1U", "PASS", "AVOID")


def _tier_lines(stat, pct):
    f = (lambda v: f"{v * 100:+.1f}%") if pct else (lambda v: f"{v:.2f}")
    c = TIERS[stat]
    return (f"\n\nGreat: above {f(c[3])}\nGood: {f(c[2])} to {f(c[3])}\nMid: {f(c[1])} to {f(c[2])}"
            f"\nBad: {f(c[0])} to {f(c[1])}\nTrash: below {f(c[0])}")


for _col, _stat, _pct in (("5v5", "ev", False), ("PP", "pp", False), ("Gl", "gadj", True), ("Spd", "spd", True), ("Inj", "inj", True)):
    TIPS[_col] += _tier_lines(_stat, _pct)
TIPS["B2B"] += "\n\nGreat: +6.5% (opponent tired)\nMid: no back-to-back\nBad: −2% (both tired)\nTrash: −8% (this team tired)"
TIPS["Elim"] += "\n\nGreat: +4.4% (opponent eliminated)\nGood: +3.4% (both eliminated)\nMid: neither\nBad: −1% (this team eliminated)"


def tier(stat, v):
    """'great'/'good'/'mid'/'bad'/'trash' for a breakdown value, '' when not tiered or missing."""
    if pd.isna(v):
        return ""
    if stat == "b2badj":
        return "great" if v > 0.01 else "trash" if v < -0.05 else "bad" if v < -0.005 else "mid"
    if stat == "elim":
        return "great" if v > 0.04 else "good" if v > 0.005 else "bad" if v < -0.005 else "mid"
    if stat not in TIERS:
        return ""
    return TIER_NAMES[sum(v > c for c in TIERS[stat])]


def call(r, flagged):
    """'SLAM' / '1U' / 'PASS' / 'AVOID' for a game. Over % at 6/6.5 lines, 2021-26, tier cutoffs from the two seasons before
    each one (walk_forward_tiers.py; the 5v5 formula of Dec 9 2026), open / close: SLAM (flagged + both teams good/great at
    5v5) 55% / 58%; 1U (flagged + one team great at 5v5) 70% / 71%; PASS (other flagged) 56.5% / 50.5%; AVOID (not
    flagged, or both teams facing a Strong or Good goalie) 46.5% / 49%."""
    if not flagged:
        return "AVOID"
    saved = getattr(r, "call", None)  # paper-log rows: the call as made at the time (paper.py "call" / "call_now")
    if isinstance(saved, str) and saved in CALLS:
        return saved
    both = lambda stat, ts: all(tier(stat, getattr(r, f"{s}_{stat}", float("nan"))) in ts for s in ("away", "home"))
    if both("gadj", ("bad", "trash")):
        return "AVOID"
    if both("ev", ("good", "great")):
        return "SLAM"
    great = any(tier("ev", getattr(r, f"{s}_ev", float("nan"))) == "great" for s in ("away", "home"))
    return "1U" if great else "PASS"


def current(g):
    """The day's games as of the LATEST run: projection, P(7+), cutoff, flag, line, breakdown and the goalie
    they were built with (from the *_now columns; rows logged before those existed keep their logged values).
    The first-logged paper bet stays available as paper_flag / paper_line / first_call."""
    g = g.copy()
    g["paper_flag"], g["paper_line"], g["first_proj"] = g.flag.map(_is), g.bet_total, g.proj
    g["first_call"] = [call(r, _is(r.flag)) for r in g.itertuples()]
    has = g.proj_now.notna() if "proj_now" in g else pd.Series(False, index=g.index)
    for c in paper.NOW_BASE:
        g[c] = g[c].astype(object)
        g.loc[has, c] = g.loc[has, f"{c}_now"]
    for s_ in ("away", "home"):
        g[f"{s_}_goalie"] = g[f"{s_}_goalie"].astype(object)
        g.loc[has, f"{s_}_goalie"] = g.loc[has, f"{s_}_goalie_now"]
    g["flag"] = g.flag.map(_is)
    for c in [c for c in paper.NOW_BASE if c not in ("flag", "call", "line_src")]:
        g[c] = pd.to_numeric(g[c], errors="coerce")
    return g


NEAR_MISS = 0.05


def near_miss(r):
    """(team, gap) when an unflagged game missed the high-scoring cutoff by NEAR_MISS goals or less
    (every team within NEAR_MISS of it, at least one under); else None. Information only: not a call or a bet."""
    if _is(r.flag) or pd.isna(r.cutoff):
        return None
    low = [(x, r.cutoff - p) for x, p in ((r.away, r.proj_away), (r.home, r.proj_home)) if p < r.cutoff]
    if not low or max(gap for _, gap in low) > NEAR_MISS:
        return None
    return " and ".join(x for x, _ in low), max(gap for _, gap in low)


def call_result(r, flagged):
    """(call, outcome) for a finished game vs the logged line: SLAM/1U -> 'W'/'L'/'P' (over won / lost / push);
    PASS/AVOID -> 'W' when it stayed under (avoiding was right), 'L' when it went over, 'P' on a push; None without a line."""
    c = call(r, flagged)
    if pd.isna(r.bet_total) or pd.isna(r.final_total):
        return c, None
    over = r.final_total > r.bet_total
    if r.final_total == r.bet_total:
        return c, "P"
    return c, ("L" if over else "W") if c in ("PASS", "AVOID") else ("W" if over else "L")


GL_WORDS = {"great": "a Trash goalie", "good": "an OK goalie", "mid": "a Mid goalie",  # same names as the goalie tags (GOALIE_TAGS)
            "bad": "a Good goalie", "trash": "a Strong goalie"}
CALL_HISTORY = {"SLAM": "Games like this went over 55% of the time at the opening line and 58% at the closing line in 2021-26 (tier cutoffs cut only from the two seasons before each one; the rule itself was chosen on 2021-26).",
                "1U": "Games like this went over 70% of the time at the opening line and 71% at the closing line in 2021-26 (tier cutoffs cut only from the two seasons before each one; the rule itself was chosen on 2021-26).",
                "PASS": "Flagged games like this went over 56.5% of the time at the opening line (only 62 games) and 50.5% at the closing line in 2021-26 (tier cutoffs cut only from the two seasons before each one; the rule itself was chosen on 2021-26).",
                "AVOID": "Games like this went over only 46.5% of the time at the opening line and 49% at the closing line in 2021-26 (tier cutoffs cut only from the two seasons before each one; the rule itself was chosen on 2021-26)."}


_RANKS = {}


def rank_lookup(day):
    """{team: rankings row} as of that game day (cached); {} when there are none."""
    if day not in _RANKS:
        rk = load_rankings(day)
        if rk is None and day == date.today().isoformat():
            rk = load_rankings()
        _RANKS[day] = {} if rk is None else {"_lg": rk[["gf", "gf_ev", "gf_pp"]].mean().to_dict(),
                                              **{x["team"]: x for _, x in rk.iterrows()}}
    return _RANKS[day]


def team_reasons(r, s_, x, o_, opp, rk, v):
    """The model's reasons behind one team's projected goals: (projected goals, an average team's goals or None,
    pushing it up, holding it back), each reason (goals effect, label, why), biggest first. Used by the game summary
    (team_story) and the game notes' fact sheet (src/notes.py)."""
    proj = r.proj_away if s_ == "away" else r.proj_home
    ev, pp, oth = v(s_, "ev"), v(s_, "pp"), v(s_, "oth")
    have = x in rk and opp in rk and "r_gf_ev" in rk[x]
    reasons = []  # (goals effect, label, why)
    if have:
        t, o, lg = rk[x], rk[opp], rk["_lg"]
        reasons.append((ev - lg["gf_ev"], "5-on-5 matchup", f"its attack ranks #{t['r_gf_ev']} of 32, {opp}'s defense #{o['r_ga_ev']}"))
        reasons.append((pp - lg["gf_pp"], "power play", f"its power play ranks #{t['r_gf_pp']}, {opp}'s penalty kill and penalty habits #{o['r_ga_pp']}"))
    run = ev + pp + oth
    opp_goalie = e(goalie_parts(getattr(r, f"{o_}_goalie", ""))[0])
    for k in ("gadj", "b2badj", "spd", "inj", "elim"):
        pct = v(s_, k)
        if pd.isna(pct) or abs(pct) < 0.0005:
            continue
        eff, run = run * pct, run * (1 + pct)
        if k == "gadj":
            label, why = f"{opp_goalie} in goal", f'{GL_WORDS.get(tier("gadj", pct), "a goalie")}, grade {goalie_grade(pct)}'
        elif k == "b2badj":
            label = "back-to-back"
            why = "it played yesterday" if pct < -0.05 else f"{opp} played yesterday" if pct > 0.01 else "both teams played yesterday"
        elif k == "spd":
            label, why = "team speed", f"it skates {'faster' if pct > 0 else 'slower'} than {opp}"
        elif k == "inj":
            label, why = "injuries", "missing, returning and traded players on both teams, net"
        else:  # eliminated teams: own goals x0.99, opponent's x1.044 (elimination.py)
            label = "out of the playoffs"
            why = (f"{x} and {opp} are both eliminated" if 0 < pct < 0.04
                   else f"{opp} is eliminated, and out teams allow more" if pct > 0 else f"{x} is eliminated")
        reasons.append((eff, label, f"{why}, {pct * 100:+.1f}%"))
    up = sorted([z for z in reasons if z[0] >= 0.01], key=lambda z: -z[0])
    down = sorted([z for z in reasons if z[0] <= -0.01], key=lambda z: z[0])
    return proj, (rk["_lg"]["gf"] if have else None), up, down


def team_story(r, s_, x, o_, opp, rk, v):
    """Plain-English reasons behind one team's projected goals: how far from an average team, then what
    pushes it up and what holds it back (matchups and adjustments, in goals), biggest first."""
    proj, avg, up, down = team_reasons(r, s_, x, o_, opp, rk, v)
    fmt = lambda z: f"{z[1]} <b>{z[0]:+.2f}</b> ({z[2]})"
    if avg is not None:
        diff = proj - avg
        head = (f"<b>{x} {proj:.2f}</b>: {abs(diff):.2f} goals {'above' if diff >= 0 else 'below'} what an average team "
                f"would score ({avg:.2f}).")
    else:
        head = f"<b>{x} {proj:.2f}</b>."
    parts = [head]
    if up:
        parts.append("Pushing it up: " + "; ".join(fmt(z) for z in up) + ".")
    if down:
        parts.append("Holding it back: " + "; ".join(fmt(z) for z in down) + ".")
    if not up and not down:
        parts.append("Nothing moves it more than a few hundredths of a goal: an average matchup.")
    return " ".join(parts)


def reasoning(r, flagged):
    """6-9 plain-English sentences behind the game's call, built from its logged numbers."""
    c = call(r, flagged)
    a, h = r.away, r.home
    v = lambda s_, k: getattr(r, f"{s_}_{k}", float("nan"))
    if pd.isna(v("away", "ev")):
        return f"{c}: breakdown not available for this game."
    S = (("away", a), ("home", h))
    proj = {"away": r.proj_away, "home": r.proj_home}
    if pd.isna(r.cutoff):
        return f"{c}: this game was logged without a high-scoring cutoff, so there's no full reasoning for it."
    hot = {s_: proj[s_] >= r.cutoff for s_ in proj}
    t, final = r.bet_total, not pd.isna(r.final_total)
    ev_t = {s_: tier("ev", v(s_, "ev")) for s_, _ in S}
    gl_t = {s_: tier("gadj", v(s_, "gadj")) for s_, _ in S}
    strong = [x for s_, x in S if gl_t[s_] in ("bad", "trash")]
    both_proj = f"{a} {proj['away']:.2f}, {h} {proj['home']:.2f}; cutoff {r.cutoff:.2f}"
    out = []
    # 1. the call and the rule behind it
    if c == "SLAM":
        out.append(f"<b>🔨 SLAM:</b> both teams project as high-scoring ({both_proj}), the line is {line(t)}, "
                   "and both are good or better at 5-on-5, the strongest over spot the model has.")
    elif c == "1U":
        # the team that made it a 1U: the higher 5v5 one (a saved call can predate a tier re-cut, so it may not be 'great' now)
        s0, big = max(S, key=lambda sx: v(sx[0], "ev"))
        (s1, other), = [(s_, x) for s_, x in S if x != big]
        then = "" if ev_t[s0] == "great" else " (as rated that day)"
        out.append(f"<b>1U:</b> both teams project as high-scoring ({both_proj}) and the line is {line(t)}; "
                   f"{big} is great at 5-on-5{then} and can carry the over, but {other} is only {ev_t[s1]}, so it's an over but not a slam.")
    elif c == "PASS":
        out.append(f"<b>PASS:</b> both teams project as high-scoring ({both_proj}) and the line is {line(t)}, "
                   f"but neither is great at 5-on-5 ({a} {ev_t['away']}, {h} {ev_t['home']}) and they aren't both good, "
                   "so there's no team to carry the over.")
    elif flagged:
        out.append(f"<b>AVOID:</b> both teams project as high-scoring ({both_proj}), but both face a Strong or Good goalie, "
                   "and overs in that spot went only 46% / 45% (open / close) in 2021-26.")
    else:
        why = []
        low = [(s_, x) for s_, x in S if not hot[s_]]
        if low:
            why.append(f"{' and '.join(x for _, x in low)} project{'s' if len(low) == 1 else ''} under the {r.cutoff:.2f}-goal "
                       f"high-scoring cutoff ({', '.join(f'{x} {proj[s_]:.2f}' for s_, x in low)})")
        if pd.isna(t):
            why.append("no line was posted")
        elif t not in (6.0, 6.5):
            why.append(f"the line is {line(t)}, and only 6 and 6.5 qualify")
        out.append(f"<b>AVOID:</b> {'; '.join(why) or 'it does not meet the over rule'}.")
        if len(low) == 1 and r.proj >= 6.0:
            (s0, x0), carry = low[0], [x for s_, x in S if hot[s_]][0]
            gap = r.cutoff - proj[s0]
            out.append(f"{x0} just misses the cutoff (by {gap:.2f}), and the rule needs both teams over it, so the "
                       f"{r.proj:.2f} total isn't enough on its own." if gap < 0.1 else
                       f"The {r.proj:.2f} total looks high, but most of it comes from {carry}; the over rule needs both teams scoring.")
    # 2. 5-on-5 and power play
    ev = [f"{x} is {ev_t[s_]} ({v(s_, 'ev'):.2f})" for s_, x in S]
    pp = [f"{x} is {tier('pp', v(s_, 'pp'))} ({v(s_, 'pp'):.2f})" for s_, x in S]
    out.append(f"At 5-on-5, {ev[0]} and {ev[1]}; on the power play, {pp[0]} and {pp[1]}.")
    # 3. goalies faced (the goalie the projection was built with)
    gl = []
    for s_, x in S:
        opp = "home" if s_ == "away" else "away"
        nm, _ = goalie_parts(getattr(r, f"{opp}_goalie", ""))
        now = getattr(r, f"{opp}_goalie_now", None)
        now_nm = goalie_parts(now)[0] if isinstance(now, str) else nm
        who = e(nm) if nm != "unknown" else "an unknown starter"
        gl.append((f"{x} faces {who} (no goalie rating)" if pd.isna(v(s_, "gadj")) else
                   f"{x} faces {who}, {GL_WORDS.get(gl_t[s_], 'a goalie')}, grade {goalie_grade(v(s_, 'gadj'))} ({v(s_, 'gadj') * 100:+.1f}%)")
                  + (f", but the expected starter later changed to {e(now_nm)}, so this part is out of date"
                     if now_nm not in (nm, "unknown") and nm != "unknown" else ""))
    sent = "; ".join(gl) + "."
    if c in ("SLAM", "1U") and len(strong) == 1:
        sent += f" Only {strong[0]} faces a Strong or Good goalie, so the avoid rule for two Strong / Good goalies doesn't apply."
    unconf = sum("confirmed" not in str(getattr(r, f"{s_}_goalie_now", "")).lower().replace("unconfirmed", "") for s_, _ in S)
    if unconf and not final:
        sent += " Starters aren't confirmed yet, so this can change."
    out.append(sent)
    # 4. the other adjustments, only when they matter
    extra = []
    both_tired = all(-0.05 < v(s_, "b2badj") < -0.005 for s_, _ in S)
    if both_tired:
        extra.append(f"both teams played yesterday ({v('away', 'b2badj') * 100:+.0f}% each)")
    for s_, x in S:
        b = v(s_, "b2badj")
        if both_tired:
            pass
        elif b < -0.05:
            extra.append(f"{x} played yesterday ({b * 100:+.0f}%)")
        elif b > 0.01:
            extra.append(f"{x}'s opponent played yesterday ({b * 100:+.1f}%)")
        elif b < -0.005:
            extra.append(f"both teams played yesterday ({x} {b * 100:+.0f}%)")
        if not pd.isna(v(s_, "spd")) and abs(v(s_, "spd")) >= 0.02:
            extra.append(f"{x}'s team speed {'adds' if v(s_, 'spd') > 0 else 'costs'} {abs(v(s_, 'spd')) * 100:.1f}%")
        if not pd.isna(v(s_, "inj")) and abs(v(s_, "inj")) >= 0.015:
            extra.append(f"injuries and returns {'help' if v(s_, 'inj') > 0 else 'cost'} {x} {abs(v(s_, 'inj')) * 100:.1f}%")
    # eliminated teams: a team's opponent only gets the x1.044 boost when that team is out (elimination.py)
    gone = [x for (s_, x), (o_, _) in ((S[0], S[1]), (S[1], S[0])) if not pd.isna(v(o_, "elim")) and v(o_, "elim") > 0]
    if len(gone) == 2:
        extra.append(f"both teams are already out of the playoffs (out teams allow more goals: {v('away', 'elim') * 100:+.1f}% each)")
    elif gone:
        s_ = next(s for s, x in S if x == gone[0])
        o_, opp = next((s, x) for s, x in S if s != s_)
        extra.append(f"{gone[0]} is already out of the playoffs (out teams allow more goals: "
                     f"{opp} {v(o_, 'elim') * 100:+.1f}%, {gone[0]} {v(s_, 'elim') * 100:+.1f}%)")
    if extra:
        out.append("Other factors: " + "; ".join(extra) + ".")
    # 5. why each team projects where it does (vs an average team), biggest reasons first
    rk = rank_lookup(r.date)
    for (s_, x), (o_, opp) in ((S[0], S[1]), (S[1], S[0])):
        out.append(f"<span class='tt'>{team_story(r, s_, x, o_, opp, rk, v)}</span>")
    # 6. projection and line
    mv = ""
    if not pd.isna(t) and not pd.isna(r.open_total) and r.open_total != t:
        mv = f" The line moved from {line(r.open_total)} to {line(t)}" + (", toward the over." if t > r.open_total else ", toward the under.")
    out.append(f"The model projects {r.proj:.2f} total goals" + ("" if pd.isna(t) else f" against a {line(t)} line")
               + f", with a {r.p7:.0%} chance of 7 or more (a typical game is about 45%)." + mv)
    # parts that don't multiply out to the projection (games logged before breakdowns were recorded)
    def parts(s_):
        z = lambda k: 0.0 if pd.isna(v(s_, k)) else v(s_, k)
        return (z("ev") + z("pp") + z("oth")) * (1 + z("gadj")) * (1 + z("b2badj")) * (1 + z("spd")) * (1 + z("inj")) * (1 + z("elim"))
    if any(abs(parts(s_) - proj[s_]) > 0.02 for s_, _ in S):
        out.append("Note: this game's breakdown was recorded on a later run than its projection, so the parts don't add up exactly.")
    # 7. track record and result
    out.append(CALL_HISTORY[c])
    if final and not pd.isna(t):
        went = "went over" if r.final_total > t else "stayed under" if r.final_total < t else "pushed"
        right = (r.final_total > t) if c not in ("PASS", "AVOID") else (r.final_total < t)
        score = "" if pd.isna(r.away_score) or pd.isna(r.home_score) else f" ({a} {int(r.away_score)}, {h} {int(r.home_score)})"
        out.append(f"Final: {int(r.final_total)} goals{score}, so it {went} {line(t)}"
                   + ("" if r.final_total == t else f" and the call was {'right' if right else 'wrong'}") + ".")
    return " ".join(out)


_NOTES = {}


def load_notes(day):
    """data/notes/<day>.json (src/notes.py): each team's recent form, saved by the model run; cached per build."""
    if day not in _NOTES:
        p = paths.data(f"notes/{day}.json")
        _NOTES[day] = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    return _NOTES[day]


def form_strip(r):
    """'OTT 9-6-1 · last 10 4-5-1 · streak L1' for both teams, last 10 and streaks colored hot / cold (form, not goals)."""
    form = load_notes(r.date).get("form", {})
    parts = []
    for t in (r.away, r.home):
        x = form.get(t, {})
        rec = x.get("last10_record") or ""
        if not rec.split("-")[0].isdigit():
            continue
        w, st = int(rec.split("-")[0]), x.get("streak") or ""
        heat = "hot" if w >= 7 else "cold" if w <= 3 else "even"
        streak_heat = ("hot" if st[:1] == "W" else "cold" if st[:1] == "L" else "even") if st[1:].isdigit() and int(st[1:]) >= 3 else "even"
        parts.append(f"<b>{e(t)}</b> {e(x.get('record', ''))} · last 10 <span class='nv {heat}'>{e(rec)}</span>"
                     + (f" · streak <span class='nv {streak_heat}'>{e(st)}</span>" if st else ""))
    sep = " <span class='sep'>|</span> "
    return f"<div class='form-strip'>{sep.join(parts)}</div>" if parts else ""


def game_notes(r, flagged):
    """Today's games before they're final: the game note (src/notes.py template, built from this build's numbers) with
    its numbers in color and the full breakdown one click away. Else, and on past days, the breakdown (reasoning). Form
    strip either way."""
    import notes
    strip = form_strip(r)
    if r.date == date.today().isoformat() and pd.isna(r.final_total):
        f = notes.facts(r, flagged, load_notes(r.date).get("form", {}))
        if f is not None:
            return (strip + f"<p class='ai-note'>{notes.colorize(notes.write(f), notes.colors(f))}</p>"
                    f"<details class='mu-why'><summary>The numbers behind it</summary>{reasoning(r, flagged)}</details>")
    return strip + reasoning(r, flagged)


def tip(label, text=None, cls=""):
    """Label with an explanation that pops up on hover (or tap on a phone)."""
    t = re.sub(r"<[^>]+>", "", text or TIPS.get(label, ""))  # a tooltip shows plain text: tags would appear as-is
    return f"<span class='tip {cls}' tabindex='0' data-tip='{e(t)}'>{label}</span>" if t else label


def e(x):
    return html.escape("" if x is None or (isinstance(x, float) and pd.isna(x)) else str(x))


def price(x):
    return "" if pd.isna(x) else f"{int(x):+d}"


def start_time(v):
    """'7:00 PM' (Eastern) from the log's start_utc; '' when it's missing."""
    if pd.isna(v) or not str(v).strip():
        return ""
    return f"{pd.Timestamp(v).tz_convert('America/New_York'):%-I:%M %p}"


def line_src_tag(r):
    """' DK backup' / ' saved' after a line that didn't come from the consensus feed (paper.py line_src)."""
    src = getattr(r, "line_src", None)
    if not isinstance(src, str) or not src or src == "consensus":
        return ""
    short = "saved" if src.endswith("(last saved)") else "DK backup"
    return f" <span class='muted small' title='{e(src)}'>{short}</span>"


def line(t):
    return "" if pd.isna(t) else f"{t:g}"


def pct(x, d=1):
    return "–" if x is None or pd.isna(x) else f"{x:+.{d}f}%"


def book(b):
    return e(str(b).replace(" NJ", "").replace("FanDuel", "FD").replace("BetRivers", "BetRiv"))


def logo(abbr, size=36):
    a = e(abbr)
    return (f"<picture class='logo' style='width:{size}px;height:{size}px'>"
            f"<source srcset='https://assets.nhle.com/logos/nhl/svg/{a}_dark.svg' media='(prefers-color-scheme: dark)'>"
            f"<img src='https://assets.nhle.com/logos/nhl/svg/{a}_light.svg' alt='{a}' width='{size}' height='{size}' loading='lazy'>"
            f"</picture>")


def name(abbr):
    return e(TEAMS.get(abbr, abbr))


def retro(d):
    return d.logged_at.astype(str).str.contains("retroactively")


def goal_bar(value, cutoff, team):
    """Projected goals on a shared 0-4.5 scale, with a tick at the high-scoring cutoff."""
    w = max(0.0, min(value / SCALE, 1.0)) * 100
    c = cutoff / SCALE * 100
    hot = value >= cutoff
    tip = f"{TEAMS.get(team, team)}: {value:.2f} projected goals ({'high-scoring' if hot else 'below'} the {cutoff:.2f} cutoff)"
    return (f"<div class='bar' title='{e(tip)}'><div class='fill{' hot' if hot else ''}' style='width:{w:.1f}%'></div>"
            f"<div class='cut' style='left:{c:.1f}%'></div></div>")


GOALIE_RE = __import__("re").compile(r"^(.*) \((.*)\)$")


def goalie_parts(g):
    m = GOALIE_RE.match(str(g)) if isinstance(g, str) else None
    return (m.group(1), m.group(2)) if m else (str(g) if isinstance(g, str) else "unknown", "")


def goalie_html(logged, now):
    """Starter with a status badge; red tag if the starter changed after the game was logged."""
    now = now if isinstance(now, str) else logged
    nm, status = goalie_parts(now)
    st = status.lower()
    badge = (f"<span class='gb ok'>{tip('✓ Confirmed', TIPS['Confirmed'])}</span>" if "confirmed" in st and "un" not in st else
             f"<span class='gb likely'>{tip('Likely')}</span>" if "likely" in st else f"<span class='gb proj'>{tip('Projected')}</span>")
    old_nm, _ = goalie_parts(logged)
    changed = (f"<span class='gb chg'>{tip('Changed from ' + e(old_nm), f'The starter changed after this game was logged: the projection was made with {old_nm} in net. A better goalie now = projection too high; a worse one = too low.')}</span>"
               if old_nm != nm and old_nm != "unknown" else "")
    return f"<div class='goalie'>{e(nm)} {badge}{changed}</div>"


def injury_html(out, dtd):
    """'Out: Hyman −3.0%, Nugent-Hopkins −2.0%' (impact on the team's scoring) and day-to-day names."""
    parts, players_out = [], []
    if isinstance(out, str) and out:
        for it in out.split("; "):
            name, d_off, d_def = (it.split("|") + ["0", "0"])[:3]
            players_out.append((name, float(d_off or 0), float(d_def or 0)))
        players_out.sort(key=lambda p: -max(abs(p[1]), abs(p[2])))  # biggest impact first
        items = []
        for name, d_off, d_def in players_out[:3]:
            last = e(short_name(name))
            effect = f"{-d_off * 100:+.1f}% GF" if abs(d_off) >= abs(d_def) else f"{d_def * 100:+.1f}% GA"
            items.append(f"<span>{last} {effect}</span>")
        more = players_out[3:]
        if more:
            items.append(f"<span>+{len(more)} more</span>")
        parts.append(f"<span class='inj out'>Out: {', '.join(items)}</span>")
    if isinstance(dtd, str) and dtd and len(players_out) < 3:
        parts.append("<span class='inj dtd'>DTD: "
                     f"{', '.join(e(short_name(n)) for n in dtd.split(', ')[:2])}</span>")
    if not parts:
        return "<div class='injuries'></div>"
    full = []
    for name, d_off, d_def in players_out:
        full.append(f"{name}: team scoring {-d_off * 100:+.1f}%, opponent scoring {d_def * 100:+.1f}%")
    if isinstance(dtd, str) and dtd:
        full.append(f"Day-to-day (usually plays, not adjusted): {dtd}")
    text = ("Out = injured, suspended or not in tonight's projected lineup (scratch), already taken out of the projection. GF = his team's goals, GA = goals against. "
            + " | ".join(full))
    return f"<div class='tip injwrap' tabindex='0' data-tip='{e(text)}'><div class='injuries'>{' '.join(parts)}</div></div>"


def short_name(full):
    """'Igor Shesterkin' -> 'I. Shesterkin', 'Ukko-Pekka Luukkonen' -> 'U. Luukkonen'."""
    full = str(full).strip()
    if " " not in full:
        return full
    first, last = full.split(" ", 1)
    return f"{first[0]}. {last}"


# goalie quality tags from the opponent's Gl tier (Gl = how the goalie moves the other team's scoring):
# (tier of the opponent's Gl, tag, class, words for the hover text); colored like the Gl cell (red = bad for the over)
GOALIE_TAGS = {"trash": ("Strong", "g-strong", "one of the best starters (top ~20%"),
               "bad": ("Good", "g-good", "an above-average starter (top ~20-40%"),
               "mid": ("Mid", "g-mid", "a middle-of-the-pack starter (~40-60%"),
               "good": ("OK", "g-ok", "a slightly below-average starter (~60-80%; also goalies with no NHL record"),
               "great": ("Trash", "g-trash", "one of the weakest starters (bottom ~20%")}


# goalie grade 1-100 = share of 2024-26 team-games facing a weaker goalie (Gl percentiles; the inner knots are the
# Gl tier cutoffs, so Strong = 81-100, Good 61-80, Mid 41-60, OK 21-40, Trash 1-20)
GRADE_GADJ = (-0.130, -0.120, -0.089, -0.075, TIERS["gadj"][0], -0.039, TIERS["gadj"][1], -0.022, TIERS["gadj"][2],
              -0.006, TIERS["gadj"][3], 0.020, 0.032, 0.048, 0.081)
GRADE_PCT = (0, 1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99, 100)
GRADE_BAND = {"trash": (81, 100), "bad": (61, 80), "mid": (41, 60), "good": (21, 40), "great": (1, 20)}


def goalie_grade(opp_gadj):
    """1-100 goalie grade (higher = better goalie) from the opponent's goalie adjustment, kept inside its tag's band."""
    lo, hi = GRADE_BAND[tier("gadj", opp_gadj)]
    return int(min(hi, max(lo, round(100 - np.interp(opp_gadj, GRADE_GADJ, GRADE_PCT)))))


def goalie_tag(nm, opp_gadj, opp):
    """Goalie tier tag (Strong / Good / Mid / OK / Trash) + 1-100 grade from the opponent's goalie adjustment; '' when missing."""
    t = tier("gadj", opp_gadj)
    if t not in GOALIE_TAGS:
        return ""
    label, cls, words = GOALIE_TAGS[t]
    g = goalie_grade(opp_gadj)
    return (f" <span class='gb {cls}'>{tip(f'{label} {g}', f'{nm}: {words} by goals saved vs expected). '
                                              f'Grade {g}/100 = better than {g}% of starters faced 2024-26. '
                                              f'{opp} scoring {opp_gadj * 100:+.1f}%.')}</span>")


def goalie_compact(logged, now, src=None, actual=None, opp_gadj=None, opp=""):
    """Table version: last name + short badge; full details in the hover text.
    src = which sources confirmed him (confirm.py); actual = who really started (after the game).
    opp_gadj = the opponent's goalie adjustment, for the goalie tier tag (goalie_tag). After the game the tag
    shows only when the projected goalie started (the adjustment was built for him)."""
    import confirm
    now = now if isinstance(now, str) else logged
    nm, status = goalie_parts(now)
    st = status.lower()
    srcs = f" Sources: {src}." if isinstance(src, str) and src else ""
    if isinstance(actual, str) and actual:
        # finished game: show who really started, and whether the projection had the right goalie
        used, _ = goalie_parts(logged)  # the goalie the shown projection was built with
        right = used != "unknown" and confirm.same(actual, used)
        badge = (f"<span class='gb ok'>{tip('✓', f'{actual} started, as projected.')}</span>" if right else
                 f"<span class='gb chg'>{tip('⇄ ' + e(used.split(' ', 1)[-1]), f'{actual} started, but the projection used {used}.')}</span>")
        tag = goalie_tag(actual, opp_gadj, opp) if right else ""
        return f"<span class='gc'>{e(short_name(actual) if '.' not in actual else actual)} {badge}{tag}</span>"
    last = short_name(nm) if nm != "unknown" else "?"
    if "conflict" in st:
        badge = f"<span class='gb conflict'>{tip('⚠', f'{nm}: sources disagree on the starter; the projection uses the one most sources back.{srcs}')}</span>"
    elif "confirmed" in st and "un" not in st:
        badge = f"<span class='gb ok'>{tip('✓', f'{nm}: confirmed starter.{srcs}')}</span>"
    elif "likely" in st:
        badge = f"<span class='gb likely'>{tip('Likely', f'{nm}: expected to start, not confirmed yet.{srcs}')}</span>"
    else:
        badge = f"<span class='gb proj'>{tip('Proj', f'{nm}: starter not announced yet (best guess or usual starter).{srcs}')}</span>"
    old_nm, _ = goalie_parts(logged)
    changed = ""
    if old_nm != nm and old_nm != "unknown":
        changed = (f" <span class='gb chg'>{tip('⇄ ' + e(old_nm.split(' ', 1)[-1]), f'Starter changed after this game was logged: the projection used {old_nm}. A better goalie now = projection too high; a worse one = too low.')}</span>")
    return f"<span class='gc'>{e(last)} {badge}{changed}{goalie_tag(nm, opp_gadj, opp)}</span>"


def team_row(abbr, proj, cutoff, goalie, goalie_now=None, b2b=False, score=None, out=None, dtd=None):
    hot = proj >= cutoff
    tname = TEAMS.get(abbr, abbr)
    right = (f"<div class='score'>{tip(str(score), f'{tname} scored {score}. The model projected {proj:.2f} before the game.', 'tr')}"
             f"<small>proj {proj:.2f}{' · HIGH' if hot else ''}</small></div>" if score is not None else
             f"<div class='pg'><b>{tip(f'{proj:.2f}', f'{tname} projected goals tonight (high-scoring cutoff: {cutoff:.2f}).', 'tr')}</b>"
             f"{'<span class=hot-tag>' + tip('HIGH', TIPS['HIGH'].format(cutoff=cutoff), 'tr') + '</span>' if hot else ''}</div>")
    on_b2b = str(b2b).strip().lower() in ("true", "1", "1.0")  # CSV may hold bools, strings or floats
    tag = f"<span class='b2b'>{tip('B2B', TIPS['B2B tag'])}</span>" if on_b2b else ""
    return f"""<div class='team'>
      {logo(abbr)}
      <div class='tname'><div class='full'>{name(abbr)} {tag}</div>{goalie_html(goalie, goalie_now)}
        {injury_html(out, dtd)}{goal_bar(proj, cutoff, abbr)}</div>
      {right}</div>"""


def breakdown(r, flagged):
    if pd.isna(getattr(r, "away_ev", float("nan"))):
        return "<div class='why'><div class='why-h'>Projection breakdown</div><p class='muted small'>Not available for this game.</p></div>"
    def row(side, abbr, proj):
        g = lambda c: getattr(r, f"{side}_{c}")
        adj = lambda v: f"{v * 100:+.1f}%" if abs(v) >= 0.0005 else "–"
        return (f"<tr><td>{logo(abbr, 18)} {e(abbr)}</td><td class='num'>{g('ev'):.2f}</td><td class='num'>{g('pp'):.2f}</td>"
                f"<td class='num'>{g('oth'):.2f}</td><td class='num'>{adj(g('gadj'))}</td><td class='num'>{adj(g('b2badj'))}</td>"
                f"<td class='num'>{'–' if pd.isna(g('spd')) else adj(g('spd'))}</td>"
                f"<td class='num'>{'–' if pd.isna(g('inj')) else adj(g('inj'))}</td>"
                f"<td class='num'><b>{proj:.2f}</b></td></tr>")
    return f"""<div class='why'><div class='why-h'>{'Why it’s flagged' if flagged else 'Projection breakdown'}</div>
      <table><thead><tr><th>{tip('Team', cls='tl')}</th><th class='num'>{tip('5v5')}</th><th class='num'>{tip('PP')}</th>
      <th class='num'>{tip('Oth')}</th><th class='num'>{tip('Gl')}</th><th class='num'>{tip('B2B')}</th>
      <th class='num'>{tip('Inj')}</th><th class='num'>{tip('Proj', cls='tr')}</th></tr></thead>
      <tbody>{row('away', r.away, r.proj_away)}{row('home', r.home, r.proj_home)}</tbody></table>{lineup_note(r)}</div>"""


def lineup_note(r):
    """Where each team's projected lineup came from (DailyFaceoff), so stale ones are obvious."""
    parts = [f"{e(t)}: {e(src)}" for t, src in ((r.away, getattr(r, "away_lineup", None)), (r.home, getattr(r, "home_lineup", None)))
             if isinstance(src, str) and src]
    if not parts:
        return ""
    return (f"<div class='lineup-src'>{tip('Lineups', TIPS['Lineups'], 'tl')}: {' · '.join(parts)}</div>")


def game_card(r):
    flagged = r.flag
    final = not pd.isna(r.final_total)
    ascore = int(r.away_score) if final else None
    hscore = int(r.home_score) if final else None
    rows = (team_row(r.away, r.proj_away, r.cutoff, r.away_goalie, r.away_goalie_now, r.away_b2b, ascore, r.away_out, r.away_dtd)
            + team_row(r.home, r.proj_home, r.cutoff, r.home_goalie, r.home_goalie_now, r.home_b2b, hscore, r.home_out, r.home_dtd))
    def kv(label, value, wide=False):
        return f"<div class='kv{' wide' if wide else ''}'><span>{tip(label)}</span><b>{value}</b></div>"
    blank = "<div class='kv'></div>"
    if final:
        vs = "<span class='pill muted-pill'>no line</span>"
        if not pd.isna(r.bet_total):
            t = r.bet_total
            vs = (f"<span class='pill over'>OVER {line(t)}</span>" if r.final_total > t else
                  f"<span class='pill under'>UNDER {line(t)}</span>" if r.final_total < t else f"<span class='pill'>PUSH {line(t)}</span>")
        moved = "" if pd.isna(r.close_total) or pd.isna(r.bet_total) or r.close_total == r.bet_total else (
            " ↑" if r.close_total > r.bet_total else " ↓")
        meta = [kv("Total goals", f"<span class='big-total'>{int(r.final_total)}</span>"), kv("vs line", vs),
                kv("Proj total", f"{r.proj:.2f}"),
                kv("Line", "–" if pd.isna(r.bet_total) else f"{line(r.bet_total)} → {line(r.close_total)}{moved}"),
                kv("P(7+)", f"{r.p7:.0%}"),
                kv("Best over", f"{book(r.best_book)} o{line(r.best_total)} {price(r.best_over)}") if not pd.isna(r.best_total) else kv("Best over", "–")]
        if flagged and not pd.isna(r.result):
            meta += [kv("Pick", f"<span class='res {e(r.result)}'>{e(r.result)} {r.profit:+.2f}u</span>"),
                     kv("Best book", "–" if pd.isna(r.profit_best) else f"{r.profit_best:+.2f}u"), blank]
    else:
        meta = [kv("Proj total", f"{r.proj:.2f}"), kv("P(7+)", f"{r.p7:.0%}"),
                kv("Line", "<span class='muted'>not posted</span>" if pd.isna(r.bet_total) else
                   f"{line(r.open_total)} → {line(r.bet_total)}"),
                kv("Over price", "–" if pd.isna(r.bet_over) else price(r.bet_over)),
                kv("Best over", f"{book(r.best_book)} o{line(r.best_total)} {price(r.best_over)}", wide=True) if not pd.isna(r.best_total)
                else kv("Best over", "<span class='muted'>–</span>", wide=True)]
    bar = (f"<div class='flagbar'>{tip('★ OVER FLAG', TIPS['OVER FLAG'], 'tl')} · {'over' if final else 'bet over'} {line(r.bet_total)}</div>"
           if flagged else "")
    return f"""<article class='card{' flagged' if flagged else ''}'>{bar or "<div class='flagbar empty'></div>"}{rows}
      <div class='meta'>{''.join(meta)}</div>{breakdown(r, flagged)}</article>"""


LAYOUT = "table"  # "table" (one table, two rows per game) or "cards" (one card per game); backup: tag card-dashboard-v1


def day_view(g):
    return day_table(g) if LAYOUT == "table" else day_cards(g)


def _is(v):
    return str(v).strip().lower() in ("true", "1", "1.0")


def day_table(g):
    """One table for the day, two rows per game (away, home), sized to fit without scrolling on a
    desktop screen: decision columns first, then goalie, injuries and the projection breakdown."""
    g = current(g).sort_values(["proj", "p7"], ascending=[False, False])  # highest projected total first
    final_day = bool(len(g)) and g.final_total.notna().any()  # result layout once any game is final; the rest show as pending
    ranks = rank_tags(g.date.iloc[0]) if len(g) else {}  # the ranks teams had on game day
    kp = load_key_players(g.date.iloc[0]) if len(g) else {}
    # Elim column only on days with an eliminated team (late season): until then every value is 0
    elim = any(c in g and (g[c].abs() >= 0.0005).any() for c in ("away_elim", "home_elim"))
    nb = 8 if elim else 7  # breakdown columns
    head = f"<th>{tip('Team', cls='tl')}</th>"
    if final_day:
        head += f"<th class='num'>{tip('G', 'Final goals for this team (shootout winner gets +1, as sportsbooks settle).')}</th>"
    head += f"<th class='num projh'>{tip('Proj')}</th>"
    if final_day:
        head += (f"<th class='gcol ctr'>{tip('Total goals')}</th><th class='ctr'>{tip('Proj total')}</th><th class='ctr'>{tip('P(7+)')}</th>"
                 f"<th class='ctr'>{tip('Line')}</th><th class='ctr'>{tip('Pick')}</th>")
    else:
        head += (f"<th class='gcol ctr'>{tip('Proj total')}</th><th class='ctr'>{tip('P(7+)')}</th>"
                 f"<th class='ctr'>{tip('Line', 'Consensus total: opening line and over price → line and over price now (−120 = risk 120 to win 100). ★ FLAG = the model’s over pick.')}</th>")
    head += (f"<th class='gcol'>{tip('Goalie', 'Starting goalie, checked against DailyFaceoff, Rotowire and GoaliePost: ✓ confirmed, Likely, Proj (not announced), ⚠ sources disagree. Hover the badge for which sources said what. On results: who actually started (NHL box score), ⇄ = not the goalie the projection used.')}</th>"
             f"<th class='num bcol'>{tip('5v5')}</th><th class='num'>{tip('PP')}</th>"
             f"<th class='num'>{tip('Gl', cls='tr')}</th><th class='num'>{tip('Oth', cls='tr')}</th><th class='num'>{tip('B2B', cls='tr')}</th><th class='num'>{tip('Spd', cls='tr')}</th>"
             f"<th class='num'>{tip('Inj', cls='tr')}</th>" + (f"<th class='num'>{tip('Elim', cls='tr')}</th>" if elim else ""))
    # fixed widths (%): Team (room for the OFF/DEF ranks) + Game/Result = 53.5 | Goalies 15.5 | Breakdown 31
    widths = ([15.5, 2.5, 5.5] if final_day else [18.5, 7]) \
        + ([7.5, 4.5, 4, 6, 8] if final_day else [8, 6, 14]) + [15.5] + [4.4, 3.9, 5.2, 3.9, 4.8, 4.4, 4.4] + ([4.4] if elim else [])
    cols = "<colgroup>" + "".join(f"<col style='width:{w * 100 / sum(widths):.3f}%'>" for w in widths) + "</colgroup>"
    sections = (f"<tr class='sec'><th colspan='{3 if final_day else 2}'>Team</th>"
                f"<th class='gcol' colspan='{5 if final_day else 3}'>{'Result' if final_day else 'Game'}</th>"
                f"<th class='gcol'>Goalies</th><th class='bcol' colspan='{nb}'>Projection breakdown</th></tr>")
    body, mcards = [], []
    for i, r in enumerate(g.itertuples()):
        flagged, final = bool(r.flag), not pd.isna(r.final_total)
        cls = ("flagged " if flagged else "") + ("alt" if i % 2 else "")

        def team(side, abbr, proj, score):
            hot = proj >= r.cutoff
            rk = f"<span class='rk-tag' title='{e(TIPS['Rank tag'])}'>{e(ranks[abbr])}</span>" if abbr in ranks else ""
            cells = (f"<td class='tm stm'>{logo(abbr, 34)}<b title='{e(TEAMS.get(abbr, abbr))}'>{e(abbr)}</b>{rk}</td>")
            if final_day:
                cells += f"<td class='num score-cell'>{'–' if score is None or pd.isna(score) else int(score)}</td>"
            sq = f"<span class='b2b-sq' title='{e(TIPS['B2B tag'])}'></span>" if _is(getattr(r, f"{side}_b2b")) else ""
            cells += (f"<td class='num proj{' hot' if hot else ''}'>{sq}{tip(f'{proj:.2f}', f'{TEAMS.get(abbr, abbr)} projected goals (high-scoring cutoff {r.cutoff:.2f}).' + (' HIGH: above the cutoff.' if hot else ''))}"
                      f"<span class='hot-dot{'' if hot else ' off'}'>●</span></td>")
            return cells

        def detail(side):
            g_ = lambda c: getattr(r, f"{side}_{c}", float("nan"))
            cells = f"<td class='gl gcol'>{goalie_compact(g_('goalie'), g_('goalie_now'), g_('goalie_src'), g_('goalie_actual'), getattr(r, f"{'home' if side == 'away' else 'away'}_gadj", float('nan')), r.home if side == 'away' else r.away)}</td>"
            return cells + breakdown_cells(side)

        def breakdown_cells(side):
            g_ = lambda c: getattr(r, f"{side}_{c}", float("nan"))
            def adj(v):
                if pd.isna(v):
                    return "<span class='muted' title='Not part of the model yet on this date'>n/a</span>"
                return "–" if abs(v) < 0.0005 else f"{v * 100:+.1f}%"
            if pd.isna(g_("ev")):
                return f"<td class='num muted bcol' colspan='{nb}'>n/a</td>"
            def td(stat, text, extra=""):
                t = tier(stat, g_(stat))
                if text == "–":  # ~0% (no adjustment): left uncolored
                    t = ""
                return f"<td class='num{extra}{' t-' + t if t else ''}'{f' title={chr(39)}{t}{chr(39)}' if t else ''}>{text}</td>"
            return (td("ev", f"{g_('ev'):.2f}", " bcol") + td("pp", f"{g_('pp'):.2f}") + td("gadj", adj(g_("gadj")))
                            + td("oth", f"{g_('oth'):.2f}") + td("b2badj", adj(g_("b2badj"))) + td("spd", adj(g_("spd")))
                            + td("inj", adj(g_("inj"))) + (td("elim", adj(g_("elim"))) if elim else ""))

        c = call(r, flagged)
        st = start_time(getattr(r, "start_utc", None))
        gtime = f"<span class='gtime'>{st} ET</span><br>" if st else ""
        callpill = f"<span class='callpill c-{c.lower()}'>{tip(('🔨 ' if c == 'SLAM' else '') + c, TIPS[c])}</span>"
        near = near_miss(r)
        if near:
            callpill += f" <span class='near'>{tip(f'near miss −{near[1]:.2f}', TIPS['Near miss'].format(team=near[0], gap=near[1], cutoff=r.cutoff))}</span>"
        lu = lineup_change(r, kp)
        if lu:
            callpill += f" <span class='lu-flag'>{tip('⚠ lineup', lu[1])}</span>"
        if c != r.first_call:
            callpill += f" <span class='was'>{tip('was ' + r.first_call, f'First call when this game was logged: {r.first_call}. Updated with the latest goalies, lines and injuries.')}</span>"
        if final_day and not final:  # this game isn't settled yet (still on, or finished after the last run)
            ln = ("–" if pd.isna(r.bet_total) else f"{line(r.open_total)} <span class='muted'>{'o' + price(r.open_over) if not pd.isna(r.open_over) else ''}</span> → "
                  f"{line(r.bet_total)} <span class='muted'>o{price(r.bet_over)}</span>{line_src_tag(r)}")
            vs, outcome = "<span class='pill muted-pill'>pending</span>", "<span class='muted small'>not final yet</span>"
            game = (f"<td class='gcol tot' rowspan='2'><span class='big-total muted'>–</span>{vs}</td>"
                    f"<td class='num' rowspan='2'>{r.proj:.2f}</td><td class='num' rowspan='2'>{r.p7:.0%}</td>"
                    f"<td rowspan='2' class='linecell'>{ln}</td><td rowspan='2' class='pickcell'>{gtime}{callpill}<br>{outcome}</td>")
        elif final_day:
            t = r.bet_total
            vs = ("<span class='pill muted-pill'>no line</span>" if pd.isna(t) else
                  f"<span class='pill over'>O {line(t)}</span>" if r.final_total > t else
                  f"<span class='pill under'>U {line(t)}</span>" if r.final_total < t else f"<span class='pill'>P {line(t)}</span>")
            moved = "" if pd.isna(r.close_total) or pd.isna(t) or r.close_total == t else (" ↑" if r.close_total > t else " ↓")
            c, res = call_result(r, flagged)
            if res is None:
                outcome = "<span class='muted small'>no line</span>"
            elif c in ("PASS", "AVOID"):
                outcome = {"W": "<span class='res W'>✓ under</span>", "L": "<span class='res L'>✗ went over</span>"}.get(res, "<span class='res P'>push</span>")
            else:
                outcome = f"<span class='res {res}'>{res}</span>"
            if flagged and r.close_total in (6.0, 6.5) and not pd.isna(r.close_over):  # paper pick, graded at the close (6 / 6.5 only)
                pr = "W" if r.final_total > r.close_total else "L" if r.final_total < r.close_total else "P"
                pu = float(grade.payout(r.close_over)) if pr == "W" else -1.0 if pr == "L" else 0.0
                outcome += f"<br><span class='muted small'>{tip('paper', TIPS['Paper bet'])} {pr} {pu:+.2f}u</span>"
            pick = f"{gtime}{callpill}<br>{outcome}"
            game = (f"<td class='gcol tot' rowspan='2'><span class='big-total'>{int(r.final_total)}</span>{vs}</td>"
                    f"<td class='num' rowspan='2'>{r.proj:.2f}</td><td class='num' rowspan='2'>{r.p7:.0%}</td>"
                    f"<td rowspan='2' class='linecell'>{'–' if pd.isna(t) else f'{line(t)} → {line(r.close_total)}{moved}'}</td>"
                    f"<td rowspan='2' class='pickcell'>{pick}</td>")
        else:
            ln = ("<span class='muted'>not posted</span>" if pd.isna(r.bet_total) else
                  f"{line(r.open_total)} <span class='muted'>{'o' + price(r.open_over) if not pd.isna(r.open_over) else ''}</span> → "
                  f"{line(r.bet_total)} <span class='muted'>o{price(r.bet_over)}</span>{line_src_tag(r)}")
            game = (f"<td class='num gcol big-total' rowspan='2'>{r.proj:.2f}</td><td class='num p7' rowspan='2'>{r.p7:.0%}</td>"
                    f"<td rowspan='2'>{gtime}{callpill}<br>{ln}</td>")
        mu, kpt = matchup(r), key_players(r, kp)
        if mu and kpt:  # one button opens both: side by side on a wide screen (1280px+), stacked below that
            mu = (f"<details class='mu-why'><summary>Key players &amp; matchup</summary>"
                  f"<div class='mu-pair'><div>{kpt}</div><div class='mu-m'>{mu}</div></div></details>")
        else:
            mu = f"<details class='mu-why'><summary>Matchup: 5-on-5 &amp; power play</summary>{mu}</details>" if mu else ""
            mu += f"<details class='mu-why'><summary>Key players: top 5 attackers &amp; defenders</summary>{kpt}</details>" if kpt else ""
        mu += moves_html(r)
        ctx = f"<div class='why-text'>{lu[0] if lu else ''}{mu}{game_notes(r, flagged)}</div>"
        mcards.append(mobile_card(r, final, callpill, st, f"{vs} {outcome}" if final_day else ln,
                                  breakdown_cells, cls, ranks, key_players(r, kp, phone=True), elim))
        away = team("away", r.away, r.proj_away, r.away_score if final else None) + game + detail("away")
        home = team("home", r.home, r.proj_home, r.home_score if final else None) + detail("home")
        body.append(f"<tbody class='game {cls}'><tr class='away'>{away}</tr><tr class='home'>{home}</tr>"
                    + (f"<tr class='srcrow whyrow'><td colspan='22'>{ctx}</td></tr>" if ctx else "") + "</tbody>")
    key = ("<div class='tier-key'>Breakdown (for scoring):" + "".join(f"<span class='t-{t}'>{t}</span>" for t in reversed(TIER_NAMES)) + "</div>")
    return (f"{key}<div class='gtable'><table class='gt'>{cols}<thead>{sections}<tr>{head}</tr></thead>{''.join(body)}</table></div>"
            f"<div class='mcards'>{''.join(mcards)}</div>"
            "<p class='muted small legend tbl-only'>Two rows per game (away, then home). <span style='color:var(--accent)'>●</span> = team projected "
            "high-scoring. Proj = (5v5 + PP + Oth) × goalie (Gl) × back-to-back (B2B) × team speed (Spd) × injuries (Inj)"
            + (" × elimination (Elim). " if elim else ". ") +
            "Hover or tap any underlined label for an explanation.</p>")


def mobile_card(r, final, callpill, st, status, breakdown_cells, cls, ranks, kpt="", elim=False):
    """Phone layout (shown under 760px wide instead of the table): one card per game with the same
    call, line/result, teams, goalies, tier-colored breakdown and reasoning."""
    def team(side, abbr, proj, score):
        hot = proj >= r.cutoff
        g_ = lambda c: getattr(r, f"{side}_{c}", float("nan"))
        rk = f"<span class='rk-tag' title='{e(TIPS['Rank tag'])}'>{e(ranks[abbr])}</span>" if abbr in ranks else ""
        sq = f"<span class='b2b-sq' title='{e(TIPS['B2B tag'])}'></span>" if _is(getattr(r, f"{side}_b2b")) else ""
        return (f"<div class='mc-team'>{logo(abbr, 34)}<b>{e(abbr)}</b><span>{rk}</span>"
                + (f"<span class='mc-score'>{int(score)}</span>" if final else "")
                + f"<span class='mc-proj{' hot' if hot else ''}'>{sq}{proj:.2f}<span class='hot-dot{'' if hot else ' off'}'>●</span></span>"
                + f"<div class='mc-gl'>{goalie_compact(g_('goalie'), g_('goalie_now'), g_('goalie_src'), g_('goalie_actual'), getattr(r, f"{'home' if side == 'away' else 'away'}_gadj", float('nan')), r.home if side == 'away' else r.away)}</div></div>")
    total = (f"<span class='big-total'>{int(r.final_total)}</span> goals · proj {r.proj:.2f}" if final
             else f"Proj total <b>{r.proj:.2f}</b>")
    head = "".join(f"<th class='num'>{tip(h, cls='tr' if i > 3 else '')}</th>"
                   for i, h in enumerate(("5v5", "PP", "Gl", "Oth", "B2B", "Spd", "Inj") + (("Elim",) if elim else ())))
    bd = (f"<table class='gt mc-bd'><thead><tr><th></th>{head}</tr></thead><tbody>"
          f"<tr><td>{e(r.away)}</td>{breakdown_cells('away')}</tr><tr><td>{e(r.home)}</td>{breakdown_cells('home')}</tr></tbody></table>")
    return (f"<article class='mc {cls}'><div class='mc-top'>{f'<span class=gtime>{st} ET</span>' if st else ''}"
            f"<span class='mc-call'>{callpill}</span></div>"
            f"<div class='mc-status'>{status}</div>"
            f"{team('away', r.away, r.proj_away, r.away_score if final else None)}"
            f"{team('home', r.home, r.proj_home, r.home_score if final else None)}"
            f"<div class='mc-sum'>{total} · P(7+) <b>{r.p7:.0%}</b></div>{bd}"
            f"<details class='mc-why'><summary>Why this call</summary><div class='why-text'>{(lineup_change(r, load_key_players(r.date)) or ('',))[0]}{matchup(r, phone=True)}"
            + (f"<details class='mu-why'><summary>Key players: top 5 attackers &amp; defenders</summary>{kpt}</details>" if kpt else "")
            + moves_html(r) + f"{game_notes(r, bool(r.flag))}</div></details></article>")


def day_cards(g):
    g = g.sort_values(["flag", "proj"], ascending=[False, False])
    return (f"<div class='cards'>{''.join(game_card(r) for r in g.itertuples())}</div>"
            "<p class='muted small legend'>Breakdown: 5v5 + PP (power play) + Oth (other situations) goals, then Gl = opposing-goalie "
            "adjustment (+ means a below-average goalie), B2B = back-to-back and Inj = injury adjustments → Proj.</p>")


def day_summary(g):
    """One line for a day, from the last pre-game run's numbers (current) and closing lines, like the rest of the page."""
    cur = current(g)
    done = cur[cur.final_total.notna()]
    flags = int(cur.flag.sum())
    parts = [f"{len(g)} games", f"<b>{flags} flag{'s' if flags != 1 else ''}</b>"]
    if len(done):
        ln = done.close_total.fillna(done.bet_total)  # the closing line, else the last pre-game one
        wl = done[ln.notna()]
        parts.append(f"<b>{(wl.final_total > ln[ln.notna()]).sum()} of {len(wl)}</b> went over the closing line")
        parts.append(f"avg <b>{done.final_total.mean():.1f}</b> goals (projected {done.proj.mean():.1f})")
        fl = closing_bets(g[g.final_total.notna()], keep_retro=True)  # paper picks, closing information only
        if len(fl):
            parts.append(f"flags <b>{(fl.res == 'W').sum()}-{(fl.res == 'L').sum()}-{(fl.res == 'P').sum()}</b> ({fl.units.sum():+.2f}u at close)")
        parts.append(call_record(done))
    return " · ".join(parts)


def call_record(done):
    """'🔨 SLAM 1-0-0 · 1U 0-1-0 · PASS 1 of 2 stayed under · AVOID 6 of 10 stayed under' for finished games (vs the logged line)."""
    res = {"SLAM": [], "1U": [], "PASS": [], "AVOID": []}
    for r in done.itertuples():
        c, o = call_result(r, _is(r.flag))
        if o:
            res[c].append(o)
    out = []
    for c in ("SLAM", "1U"):
        x = res[c]
        out.append(f"{'🔨 ' if c == 'SLAM' else ''}{c} <b>{x.count('W')}-{x.count('L')}-{x.count('P')}</b>" if x else f"{c} –")
    for c in ("PASS", "AVOID"):
        a = res[c]
        out.append(f"{c} <b>{a.count('W')} of {len(a)}</b> stayed under" if a else f"{c} –")
    return "calls: " + " · ".join(out)


RETRO_NOTE = ("<p class='retro'><b>Retroactive day:</b> added after the fact from pre-game data only (earlier games, that day's "
              "projected starters, opening lines). Shown for reference; it does not count toward the paper trading record.</p>")


def slate(d):
    day = date.today().isoformat()  # Eastern time on GitHub Actions (TZ is set in the workflow)
    g = d[d.date == day]
    if g.empty:
        return f"<p class='muted'>{pd.Timestamp(day):%A, %B %-d}: no games logged for today (off day, or the morning run hasn't happened yet).</p>"
    return f"""<p class='sub'>{pd.Timestamp(day):%A, %B %-d} · {day_summary(g)} · bar tick = high-scoring cutoff
      ({current(g).cutoff.iloc[0]:.2f} goals){f" · starters as of {e(g.updated_at.dropna().max())}" if g.updated_at.notna().any() else ""}</p>
      {day_view(g)}"""


def yesterday(d):
    done = d[d.final_total.notna()]
    if done.empty:
        return "<p class='muted'>No finished games yet.</p>"
    day = done.date.max()
    g = d[d.date == day]
    return f"""{RETRO_NOTE if retro(g).any() else ""}<p class='sub'>{pd.Timestamp(day):%A, %B %-d} · {day_summary(g)}
      · <a href='days/{e(day)}.html'>day page →</a></p>{day_view(g)}"""


def team_over_rows(x):
    """One row per team: games, over-under-push vs the closing total, over %, units betting the over at the closing over price
    (x needs res/units), average goals vs the close. Best units first. A game counts for both of its teams."""
    rows = []
    for t in sorted(set(x.away) | set(x.home)):
        y = x[(x.away == t) | (x.home == t)]
        o, u = int((y.res == "W").sum()), int((y.res == "L").sum())
        rows.append((t, len(y), o, u, len(y) - o - u, o / (o + u) if o + u else float("nan"), y.units.sum(),
                     (y.final_total - y.close_total).mean()))
    return pd.DataFrame(rows, columns=["team", "n", "o", "u", "p", "over", "units", "vs"]).sort_values(["units", "over"], ascending=False)


def team_tiers(v):
    """great / good / mid / bad / trash for each team: fifths of the teams by v (highest = great; tied teams share a tier)."""
    q = v.rank(pct=True, method="average")
    return [TIER_NAMES[min(4, int(x * 5 - 1e-9))] for x in q]


def team_table(t, cells, heads, sort_col, grade_by):
    """A sortable table of every team, each row shaded by its tier on grade_by (team_tiers). Clicking a header (not Team)
    re-sorts it (SCRIPT, table.tor-t). cells(r) -> [(sort key, html, class)], one per column after Team; heads = header HTML, Team first."""
    rows = "".join(f"<tr class='tor-row t-{g}'><td>{logo(r.team, 18)} {e(r.team)}</td>"
                   + "".join(f"<td class='{c}' data-k='{k}'>{h}</td>" for k, h, c in cells(r)) + "</tr>"
                   for r, g in zip(t.itertuples(), team_tiers(t[grade_by])))
    th = "".join(f"<th class='{c}'>{h}</th>" for h, c in heads)
    return (f"<div class='scroll'><table class='rec-t type-t tor-t' data-sort='{sort_col}'><thead><tr>{th}</tr></thead>"
            f"<tbody>{rows}</tbody></table></div>")


def team_over_table(t, games):
    cells = lambda r: [(r.n, r.n, "c"), (r.o, f"{r.o}-{r.u}", "c"),
                       (f"{r.over:.4f}" if r.over == r.over else -1, f"{r.over:.0%}" if r.over == r.over else "–", "c"),
                       (f"{r.units:.4f}", f"{r.units:+.2f}u", f"r {'pos' if r.units > 0 else 'neg' if r.units < 0 else ''}"),
                       (f"{r.vs:.4f}", f"{r.vs:+.2f}", "r")]
    heads = [("Team", ""), (games, "c"), (tip("Over-under", "Final goals vs the closing total of 6.5 (no pushes at 6.5).", "tr"), "c"),
             ("Over %", "c"), (tip("Units", "Betting the over at the closing consensus over price, 1 unit each game.", "tr"), "r"),
             (tip("vs close", "Average goals scored above (+) or below (−) the closing total.", "tr"), "r")]
    return team_table(t, cells, heads, 4, "units")


def team_7_rows(x):
    """One row per team over every finished game, whatever its line: games, 7+ goals (over 6.5) vs 6 or fewer, 7+ %,
    average total goals. Highest 7+ % first (then more goals). A game counts for both of its teams."""
    rows = []
    for t in sorted(set(x.away) | set(x.home)):
        y = x[(x.away == t) | (x.home == t)]
        o = int((y.final_total >= 7).sum())
        rows.append((t, len(y), o, len(y) - o, o / len(y), y.final_total.mean()))
    return pd.DataFrame(rows, columns=["team", "n", "o", "u", "over", "goals"]).sort_values(["over", "goals"], ascending=False)


def team_7_table(t):
    cells = lambda r: [(r.n, r.n, "c"), (r.o, f"{r.o}-{r.u}", "c"), (f"{r.over:.4f}", f"{r.over:.0%}", "c"),
                       (f"{r.goals:.4f}", f"{r.goals:.2f}", "r")]
    heads = [("Team", ""), ("Games", "c"), (tip("Over-under", "7+ goals (over 6.5) vs 6 or fewer, whatever the game’s line was.", "tr"), "c"),
             ("Over %", "c"), (tip("Avg goals", "Average total goals in the team’s games.", "tr"), "r")]
    return team_table(t, cells, heads, 3, "over")


def team_records(d):
    """Games over 6.5 by team (7+ goals, every finished game whatever its line) and SLAM + 1U records by team (6.5 closes)."""
    g = d[d.final_total.notna()]
    if g.empty:
        return "<p class='muted'>No finished games yet.</p>"
    s = closing_bets(d)
    s = s[[call(r, True) in ("SLAM", "1U") and r.close_total == 6.5 for r in s.itertuples()]]
    picks = (team_over_table(team_over_rows(s), "Picks") if len(s) else "<p class='muted'>No SLAM or 1U picks have settled yet.</p>")
    sl = s[[call(r, True) == "SLAM" for r in s.itertuples()]]
    slams = (team_over_table(team_over_rows(sl), "Picks") if len(sl) else "<p class='muted'>No SLAM picks have settled yet.</p>")
    return f"""<div class='acc-grid g3'>
        <div><h3>Games over 6.5 · any line</h3>{team_7_table(team_7_rows(g))}</div>
        <div><h3>🔨 SLAM + 1U picks by team · 6.5</h3>{picks}</div>
        <div><h3>🔨 SLAM picks by team · 6.5</h3>{slams}</div>
      </div>
      <div class='tier-key'>Row color:{''.join(f"<span class='t-{t}'>{t}</span>" for t in reversed(TIER_NAMES))}</div>
      <ul class='notes'><li><b>Games over 6.5:</b> every finished game ({len(g)} so far, {g.date.min()} to {g.date.max()}), over = 7+ goals,
      whatever the game's line was. A game counts for both teams.</li>
      <li><b>Sort:</b> click a column header to sort by it (highest first; ties go to the higher Avg goals, or vs close in the SLAM tables); click again to flip it.</li>
      <li><b>Row colors</b> grade each team against the others, in fifths: Over % in the Games over 6.5 table, Units in the SLAM tables (great = top fifth, trash = bottom fifth; tied teams share a color).</li>
      <li><b>SLAM + 1U</b> are the flagged picks in the paper record below that closed at 6.5, graded at the closing price
      (1 unit each), by team. The SLAM table counts only the SLAM picks.</li>
      <li>About 15 games a team is a small sample: early-season team records are mostly noise.</li></ul>"""


def accuracy(d):
    """How the projections did: summary tiles, then by projected total and by call (last pre-game projection)."""
    s = current(d[d.final_total.notna()])
    if s.empty:
        return "<p class='muted'>No finished games yet.</p>"
    s["call"] = [call(r, bool(r.flag)) for r in s.itertuples()]
    s["band"] = pd.cut(s.proj, [0, 5.5, 6.0, 6.5, 99], labels=["under 5.5", "5.5 – 6.0", "6.0 – 6.5", "6.5+"], right=False)

    def rows(groups):
        out = []
        for name, x in groups:
            if not len(x):
                continue
            diff = x.final_total.mean() - x.proj.mean()
            out.append(f"<tr><td>{name}</td><td class='num'>{len(x)}</td><td class='num'>{x.proj.mean():.2f}</td>"
                       f"<td class='num'>{x.final_total.mean():.2f}</td><td class='num {'pos' if diff > 0 else 'neg'}'>{diff:+.2f}</td>"
                       f"<td class='num'>{x.p7.mean():.0%}</td><td class='num'>{(x.final_total >= 7).mean():.0%}</td></tr>")
        return "".join(out)
    head = ("<thead><tr><th>{}</th><th class='num'>Games</th><th class='num'>Proj</th><th class='num'>Actual</th>"
            f"<th class='num'>{tip('Diff', 'Actual minus projected total goals. Games before Oct 8 were projected ~0.2 low (shorthanded and shootout goals were added then); P(7+) corrects for it either way.', 'tr')}</th>"
            f"<th class='num'>{tip('Model 7+', 'Average model chance of 7+ goals.', 'tr')}</th>"
            f"<th class='num'>{tip('Actual 7+', 'How often those games actually had 7+ goals. Calibrated = close to Model 7+.', 'tr')}</th></tr></thead>")
    by_band = rows((str(b), x) for b, x in s.groupby("band", observed=True))
    by_call = rows((('🔨 ' if c == 'SLAM' else '') + c, s[s.call == c]) for c in ("SLAM", "1U", "PASS", "AVOID"))
    team_err = pd.concat([(s.away_score - s.proj_away).abs(), (s.home_score - s.proj_home).abs()]).mean()
    n_retro = int(retro(s).sum())
    return f"""<div class='tiles'>
      <div class='tile'><div class='label'>{tip('Games settled', 'Finished games in the log (live + retroactive).', 'tl')}</div><div class='num-big'>{len(s)}</div><div class='muted'>{n_retro} retroactive</div></div>
      <div class='tile'><div class='label'>{tip('Avg projected total', 'Average projected total (last run before puck drop) vs average actual goals.', 'tl')}</div><div class='num-big'>{s.proj.mean():.2f}</div><div class='muted'>actual {s.final_total.mean():.2f}</div></div>
      <div class='tile'><div class='label'>{tip('Model P(7+)', 'Average predicted chance of 7+ goals vs how often it actually happened. If the model is calibrated they match.', 'tl')}</div><div class='num-big'>{s.p7.mean():.0%}</div><div class='muted'>actual 7+ rate {(s.final_total >= 7).mean():.0%}</div></div>
      <div class='tile'><div class='label'>{tip('Team goals error', 'Average miss between a team’s projected and actual goals. Hockey is random; ~1.3–1.9 is normal.', 'tl')}</div><div class='num-big'>{team_err:.2f}</div><div class='muted'>avg miss per team</div></div></div>
      <div class='acc-grid'>
        <div><h3>By projected total</h3><div class='scroll'><table class='acc-t'>{head.format('Projected')}<tbody>{by_band}</tbody></table></div></div>
        <div><h3>By call</h3><div class='scroll'><table class='acc-t'>{head.format('Call')}<tbody>{by_call}</tbody></table></div></div>
      </div>
      <div class='cal-sec'>{calibration(s)}</div>
      <ul class='notes'><li>The test that matters is <b>Model 7+ vs Actual 7+</b>: if the model is calibrated they match, higher
      projection bands should score more, and SLAM should score more than 1U, PASS and AVOID.</li>
      <li>Uses each game's last projection and call before puck drop. Single-game misses are big in hockey, so judge this after
      a few hundred games, not a few nights.</li></ul>"""


def archive(d):
    if d.empty:
        return ""
    rows = []
    for day in sorted(d.date.unique(), reverse=True):
        g = d[d.date == day]
        rows.append(f"<li><a href='days/{e(day)}.html'><b>{pd.Timestamp(day):%a %b %-d}</b></a> · {day_summary(g)}"
                    f"{' · <i>retroactive</i>' if retro(g).any() else ''}</li>")
    return f"<ul class='archive'>{''.join(rows)}</ul>"


def day_page(d, day, days):
    g = d[d.date == day]
    i = days.index(day)
    prev_ = f"<a href='{days[i - 1]}.html'>← {pd.Timestamp(days[i - 1]):%b %-d}</a>" if i > 0 else "<span></span>"
    next_ = f"<a href='{days[i + 1]}.html'>{pd.Timestamp(days[i + 1]):%b %-d} →</a>" if i < len(days) - 1 else "<span></span>"
    body = f"""<header class='hero small-hero'><h1>{pd.Timestamp(day):%A, %B %-d, %Y}</h1>
      <p>{day_summary(g)}</p></header>
      <nav class='daynav'>{prev_}<a href='../index.html'>Dashboard</a>{next_}</nav>
      {RETRO_NOTE if retro(g).any() else ""}<section>{day_view(g)}</section>"""
    return shell(f"NHL Total Model · {day}", body, root="../")


def closing_bets(d, keep_retro=False):
    """The paper record, closing information only: games still flagged at the last run before puck drop,
    graded at the closing consensus total and over price. Retroactive days never count toward the record
    (keep_retro=True for a day's own summary)."""
    g = current(d if keep_retro else d[~retro(d)])
    g = g[g.flag & g.final_total.notna() & g.close_total.isin([6.0, 6.5]) & g.close_over.notna()].copy()  # bets are 6 / 6.5 only
    g["res"] = np.where(g.final_total > g.close_total, "W", np.where(g.final_total < g.close_total, "L", "P"))
    g["units"] = np.where(g.res == "W", grade.payout(g.close_over), np.where(g.res == "L", -1.0, 0.0))
    return g


def rec_row(r, label, side, total, odds, units):
    """One row of the record tables: date, game, call, closing line (total over price), goals, result, units."""
    return (f"<tr><td><span class='d-long'>{e(r.date)}</span><span class='d-short'>{e(r.date[5:].replace('-', '/'))}</span></td>"
            f"<td class='matchup'>{logo(r.away, 22)}{logo(r.home, 22)} {e(r.away)} @ {e(r.home)}</td><td class='rc-call'>{label}</td>"
            f"<td class='c rc-ln'><b>{side}{line(total)}</b><span class='rc-px'>{price(odds)}</span></td>"
            f"<td class='c'>{int(r.final_total)}</td><td class='c res {e(r.res)}'>{e(r.res)}</td>"
            f"<td class='r {'pos' if units > 0 else 'neg' if units < 0 else ''}'>{units:+.2f}</td></tr>")


def rec_table(rows, label):
    return (f"<div class='scroll'><table class='rec-t'><thead><tr><th>Date</th><th>Game</th><th>{label}</th>"
            f"<th class='c'>Close</th><th class='c'>Goals</th><th class='c'>Result</th><th class='r'>Units</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>")


TRACKED = {"Top total": ("Top total", "Each day's game with the highest projected total (last run before puck drop), flagged or not, as an over at the closing line."),
           "Top P(7+)": ("Top P(7+)", "Each day's game with the highest P(7+), flagged or not, as an over at the closing line. Often the same game as Top total."),
           "P(7+) 50%+": ("P(7+) over 50%", "Every game with P(7+) above 50% (last run before puck drop), flagged or not, as an over at the closing line."),
           "AVOID": ("AVOID", "Every AVOID game as an UNDER at the closing total and under price: W = stayed under (avoiding the over was right).")}


def tracked_bets(d):
    """Tracked records beside the flagged picks (retroactive days excluded), graded at the closing line: each day's top
    projected total and top P(7+) and every P(7+) over 50% as overs, every AVOID as an under. One row per game and side ('o' / 'u'), its labels joined."""
    cur = current(d[~retro(d)])
    picks = []
    for _, g in cur.groupby("date"):
        picks.append(g.sort_values(["proj", "p7"], ascending=False).head(1).assign(kind="Top total", side="o"))
        picks.append(g.sort_values(["p7", "proj"], ascending=False).head(1).assign(kind="Top P(7+)", side="o"))
    picks.append(cur[cur.p7 > 0.5].assign(kind="P(7+) 50%+", side="o"))
    avoid = cur[[call(r, bool(r.flag)) == "AVOID" for r in cur.itertuples()]]
    picks.append(avoid.assign(kind="AVOID", side="u"))
    t = pd.concat(picks) if picks else cur.assign(kind="", side="")
    priced = np.where(t.side == "o", t.close_over.notna(), t.close_under.notna())  # the price of the side graded
    t = t[t.final_total.notna() & t.close_total.notna() & priced].copy()
    if t.empty:
        return t.assign(res=[], units=[])
    over = np.sign(t.final_total - t.close_total) * np.where(t.side == "o", 1, -1)
    t["res"] = np.where(over > 0, "W", np.where(over < 0, "L", "P"))
    t["units"] = np.where(t.res == "W", grade.payout(np.where(t.side == "o", t.close_over, t.close_under)),
                          np.where(t.res == "L", -1.0, 0.0))
    return t


def tracked_table(t):
    """Collapsed list of the tracked picks, newest first (a game that was both Top total and Top P(7+) is one row)."""
    if t.empty:
        return ""
    keys = ["date", "away", "home", "side"]
    g = t.groupby(keys, sort=False).agg(kind=("kind", " · ".join), **{c: (c, "first") for c in
                                        ("close_total", "close_over", "close_under", "final_total", "res", "units")}).reset_index()
    rows = "".join(rec_row(r, e(r.kind), r.side, r.close_total, r.close_over if r.side == "o" else r.close_under, r.units)
                   for r in g.sort_values("date", ascending=False, kind="stable").itertuples())
    return f"<details class='tracked'><summary>Every tracked pick ({len(g)})</summary>{rec_table(rows, 'Tracked')}</details>"


def type_table(groups):
    """Over-under-push at the closing line, over %, and units as bet (an over, or the under for AVOID) per group."""
    rows = ""
    for label, x, side, why in groups:
        o, u = (x.final_total > x.close_total).sum(), (x.final_total < x.close_total).sum()
        p_ = len(x) - o - u
        units = x.units.sum() if len(x) else 0.0
        rows += (f"<tr><td>{tip(label, why, 'tl')}</td><td class='c'>{len(x)}</td><td class='c'>{o}-{u}-{p_}</td>"
                 f"<td class='c'>{f'{o / (o + u):.0%}' if o + u else '–'}</td>"
                 f"<td class='r {'pos' if units > 0 else 'neg' if units < 0 else ''}'>{f'{units:+.2f}u' if len(x) else '–'}</td></tr>")
    return (f"<div class='scroll'><table class='rec-t type-t'><thead><tr><th>Type</th><th class='c'>Games</th>"
            f"<th class='c'>{tip('Over-under-push', 'Final goals vs the closing total.', 'tr')}</th><th class='c'>Over %</th>"
            f"<th class='r'>{tip('Units', 'As bet at the closing price, 1 unit each: the over, except AVOID = the under.', 'tr')}</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>")


RECORD_CALLS = ("SLAM", "1U", "PASS", "AVOID")  # a tile each: every flagged pick lands in one, so they add up to the record


def record(d):
    cur = current(d[~retro(d)])
    f = cur[cur.flag]
    s = closing_bets(d)
    dec = s[s.res != "P"]
    w, l, p = (s.res == "W").sum(), (s.res == "L").sum(), (s.res == "P").sum()
    calls = [call(r, True) for r in s.itertuples()]
    s["call"] = calls
    by = {c: s[s.call == c] for c in RECORD_CALLS}  # AVOID = flagged, but both teams faced strong goalies (Nov 1 2026: MIN@WSH)
    bets = s[s.call.isin(["SLAM", "1U"])]  # what the owner actually bets (PASS / AVOID are not bets)
    off = cur[cur.flag & cur.final_total.notna() & cur.close_total.notna() & ~cur.close_total.isin([6.0, 6.5])]
    tiles = [
        ("Flagged picks", f"{len(f)}", f"{len(s)} settled · {len(off)} closed off 6/6.5"),
        ("Record", f"{w}-{l}-{p}" if len(s) else "–", f"{(dec.res == 'W').mean():.1%} wins" if len(dec) else "no results yet"),
        ("ROI · closing line", pct(s.units.mean() * 100) if len(s) else "–", f"{s.units.sum():+.2f}u" if len(s) else "&nbsp;"),
        ("Bets · SLAM + 1U", f"{(bets.res == 'W').sum()}-{(bets.res == 'L').sum()}-{(bets.res == 'P').sum()}" if len(bets) else "–",
         f"{bets.units.sum():+.2f}u · ROI {pct(bets.units.mean() * 100)}" if len(bets) else "&nbsp;"),
    ] + [(f"{'🔨 ' if c == 'SLAM' else ''}{c}", f"{(x.res == 'W').sum()}-{(x.res == 'L').sum()}-{(x.res == 'P').sum()}" if len(x) else "–",
          f"{x.units.sum():+.2f}u" if len(x) else "&nbsp;") for c, x in by.items()]
    rec_tips = {"Flagged picks": "Live OVER FLAG picks: games still flagged at the last model run before puck drop (retroactive days excluded). A pick whose line closed off 6 / 6.5 (5.5 or 7) is not graded: counted here.",
                "Record": "Wins-losses-pushes of every flagged over at the closing consensus total, including PASS and AVOID calls (not bets). Your bets: the SLAM + 1U tile.",
                "Bets · SLAM + 1U": "The picks that are bets (SLAM and 1U), at the closing consensus line and price, 1 unit each.",
                "ROI · closing line": "Profit per unit risked at the closing consensus over price. Break-even at −110 needs 52.4% wins.",
                "🔨 SLAM": "Flagged picks the last pre-game call made a SLAM, at the closing line.",
                "1U": "Flagged picks the last pre-game call made a 1U, at the closing line.",
                "PASS": "Flagged picks the last pre-game call made a PASS (no bet): how they would have done at the closing line.",
                "AVOID": "Flagged picks the last pre-game call made an AVOID because both teams faced a Strong or Good goalie (no bet): how they would have done at the closing line."}
    tiles_html = lambda ts, tips: "".join(f"<div class='tile'><div class='label'>{tip(a, tips.get(a), 'tl')}</div><div class='num-big'>{b}</div>"
                                          f"<div class='muted'>{c_}</div></div>" for a, b, c_ in ts)
    tr = tracked_bets(d)
    by_type = [("🔨 SLAM", by["SLAM"], "o", "Flagged picks the last pre-game call made a SLAM."),
               ("1U", by["1U"], "o", "Flagged picks the last pre-game call made a 1U.")]
    by_type += [(lab, tr[tr.kind == k] if len(tr) else tr, "u" if k == "AVOID" else "o", t) for k, (lab, t) in TRACKED.items()]
    by_type = by_type[:2] + by_type[-1:] + by_type[2:-1]  # SLAM, 1U, AVOID, then the slate's top games
    if len(s):
        rows = "".join(rec_row(r, f"{'🔨 ' if r.call == 'SLAM' else ''}{e(r.call)}", "o", r.close_total, r.close_over, r.units)
                       for r in s.sort_values("date", ascending=False).itertuples())
        table = rec_table(rows, "Call")
    else:
        table = "<p class='muted'>No live flagged picks have settled yet. Judge the rule after 50–75 flagged picks, not before.</p>"
    return f"""<h3 class='rec-h'>Flagged overs</h3>
      <div class='tiles t4'>{tiles_html(tiles, rec_tips)}</div>{table}
      <h3 class='rec-h'>Record by type</h3>
      <p class='sub rec-sub'>Did the game go over the closing line? SLAM and 1U are the flagged picks above; the rest are not bets.</p>
      {type_table(by_type)}{tracked_table(tr)}
      <ul class='notes'>
        <li><b>Closing information only.</b> A flagged pick counts if the game was still flagged at the last model run before
        puck drop. Everything is graded at the closing consensus total and price, 1 unit per pick; picks count only when
        the close is 6 or 6.5 (the lines bet). When the odds feed's closing line is an in-game line (a long-shot price, or
        more than half a goal off), the last line before puck drop is used instead. When the consensus feed is down at
        settling, the last pre-game line is used and the feed is retried for 3 days, so a recent day's result can still
        change. When it was down before the game, the line is DraftKings' via ESPN, or the game's last saved line (which
        can be hours old); the game's line is marked so.</li>
        <li><b>Top total / Top P(7+):</b> each day's single highest game, flagged or not. <b>P(7+) over 50%:</b> every such game.</li>
        <li><b>AVOID:</b> every AVOID game; its units are for betting the under at the closing under price.</li>
        <li>Retroactive days are left out of everything here.</li>
      </ul>"""


def rule_check():
    """SLAM rule check (src/rule_check.py), written once the log reaches 75 settled picks; '' until then."""
    path = paths.data("rule_check.json")
    if not os.path.exists(path):
        return ""
    import json
    rc = json.load(open(path))
    b, lv = rc["backtest"], rc["live"]
    names = {"current": "Current: SLAM both good/great, 1U needs a great team", "combined": f"Combined 5v5 above {rc['alt_ev_sum']:.2f}"}
    alt_lines = ", ".join(f"{s}-{int(s) % 100 + 1:02d} {v['alt']:.2f}" for s, v in rc["cutoffs"].items())
    cols = ("2021-26 at close", "2021-23 close", "2023-26 close", "2021-26 at open", "This season (live)")

    def cell(x, col, units=True):  # data-l: the column's name, shown beside the value when a phone stacks the table
        if not x or not x["n"]:
            return f"<td class='num' data-l='{col}'>–</td>"
        roi = x["roi"] * 100
        return (f"<td class='num' data-l='{col}'><span>{x['w']}-{x['l']}-{x['p']}<br><span class='muted small'>{x['over']:.1%} · "
                f"<span class='{'pos' if roi > 0 else 'neg'}'>{pct(roi)}</span>{f' · {x['units']:+.1f}u' if units else ''}</span></span></td>")
    rows = ""
    for c in ("SLAM", "1U", "PASS"):
        for rule in ("current", "combined"):
            k = f"{rule}|{c}"
            if c == "PASS" and rule == "combined":
                continue
            rows += (f"<tr><td><b>{c}</b> · {names[rule]}</td>{cell(b.get(k + '|close|all'), cols[0])}"
                     f"{cell(b.get(k + '|close|2021-23'), cols[1], False)}{cell(b.get(k + '|close|2023-26'), cols[2], False)}"
                     f"{cell(b.get(k + '|open|all'), cols[3])}{cell(lv.get(k), cols[4])}</tr>")
    return f"""<p class='sub'>Run {e(rc['date'])}, when the paper log reached {rc['picks']} settled picks. Report only: the calls
      on this page still use the current rule.</p>
      <div class='scroll'><table class='rc-t'><thead><tr><th>Call · SLAM rule</th>{''.join(f'<th>{h}</th>' for h in cols)}</tr></thead>
      <tbody>{rows}</tbody></table></div>
      <ul class='notes'><li>Each cell: won-lost-push over the line, then over %, ROI and units (1 unit per bet).</li>
      <li>Same flag and goalie AVOID for both rules. The combined rule has no PASS: every other flagged game is SLAM or 1U by combined 5v5. PASS rows count as overs (how they would have done if bet).</li>
      <li>This season = last pre-game call at its line, as the results table grades it.</li>
      <li>Backtest seasons are graded fairly: each uses tier cutoffs from the two seasons before it only, the way this
      season's come from 2024-26, for both rules. The combined rule's {rc['alt_ev_sum']:.2f} is the top part of
      2024-26 games, so each season uses the same top part of its two earlier seasons: {e(alt_lines)}.</li></ul>"""


RANK_STATS = [  # (key, header, decimals, explanation); per game, all situations unless noted
    ("goals", "Goals", 2, "Goals per game"), ("xg", "xG", 2, "Expected goals per game: every unblocked shot weighted by its chance of scoring (distance, angle, type, rebound)"),
    ("sog", "SOG", 1, "Shots on goal per game"), ("att", "Att", 1, "Shot attempts per game (on goal + missed + blocked)"),
    ("hd", "HD", 1, "High-danger shots per game (slot and crease)"), ("hdxg", "HD xG", 2, "Expected goals from high-danger shots only"),
    ("ppg", "PPG", 2, "Power-play goals per game (5-on-4)"), ("reb", "Reb", 1, "Rebound shots per game"),
    ("rebg", "Reb G", 2, "Rebound goals per game")]
# the rankings tables show the nine stats in three labelled groups (header row above the column names)
RANK_GROUPS = (("Scoring", ("goals", "ppg", "rebg")), ("Shot quality", ("xg", "hdxg", "hd")), ("Shot volume", ("sog", "att", "reb")))


def load_rankings(day=None):
    """data/team_rankings.csv (written by each model run) with rank columns r_*, or with day= the rankings
    saved for that game day (data/team_rankings_history.csv); None when missing."""
    path = paths.data("team_rankings.csv" if day is None else "team_rankings_history.csv")
    if not os.path.exists(path):
        return None
    r = pd.read_csv(path)
    if day is not None:
        r = r[r.date == day]
        if r.empty:
            return None
    best_high = {"gf": True, "ga": False, "gf_ev": True, "gf_pp": True, "ga_ev": False, "ga_pp": False,
                 "gf_adj": True, "ga_adj": False, "opp_d": False, "opp_o": True,
                 "score_off": True, "score_def": False, "score_off_adj": True, "score_def_adj": False}
    best_high |= {f"{k}F": True for k, *_ in RANK_STATS} | {f"{k}A": False for k, *_ in RANK_STATS}
    for c, hi in best_high.items():
        if c in r and r[c].notna().all():
            r[f"r_{c}"] = r[c].rank(ascending=not hi, method="min").astype(int)
    return r


def matchup(r, phone=False):
    """Matchup table for the why section: each team's attack (OFF) vs the opponent's defense (OPP DEF) and the goals
    the model projects from it, for 5-on-5 and the power play. Ratings are goals a game vs an average opponent with the
    rank of 32 underneath, as of game day, colored for that team's scoring (top attack / weak opposing defense = green)."""
    day_rk = rank_lookup(r.date)
    n_ = len(day_rk) - 1
    if n_ < 2 or "r_gf_ev" not in day_rk.get(r.home, {}) or "r_gf_ev" not in day_rk.get(r.away, {}):
        return ""

    def cell(team, col, extra=""):
        x = day_rk[team]
        rk = int(x[f"r_{col}"])
        good = rk if col.startswith("gf") else n_ + 1 - rk  # 1 = best for the scoring team
        t = TIER_NAMES[4 - min(4, (good - 1) * 5 // n_)]
        return f"<td class='mu-v t-{t}{extra}' title='{t}'><b>{x[col]:.2f}</b><span class='mu-rk'>#{rk} of {n_}</span></td>"

    def proj(side, kind, extra=""):
        v = getattr(r, f"{side}_{kind}", float("nan"))
        if pd.isna(v):
            return f"<td class='mu-v mu-p muted{extra}'>–</td>"
        t = tier(kind, v)
        return f"<td class='mu-v mu-p{extra}{' t-' + t if t else ''}'><b>{v:.2f}</b><span class='mu-rk'>goals</span></td>"

    rows = "".join(
        f"<tr><td class='mu-tm'>{logo(me, 20)}<b>{e(me)}</b></td>{cell(me, 'gf_ev', ' mu-g')}{cell(op, 'ga_ev')}{proj(side, 'ev')}"
        f"{cell(me, 'gf_pp', ' mu-g')}{cell(op, 'ga_pp')}{proj(side, 'pp')}</tr>"
        for side, me, op in (("away", r.away, r.home), ("home", r.home, r.away)))
    head = (f"<tr class='mu-sec'><th class='mu-tm' rowspan='2'>{tip('Team', TIPS['Unit ranks'], 'tl')}</th>"
            f"<th class='mu-g' colspan='3'>5-on-5</th><th class='mu-g' colspan='3'>Power play</th></tr><tr>"
            + "".join(f"<th class='{'mu-g' if k in ('5v5 OFF', 'PP OFF') else ''}'>{tip(lbl, TIPS[k])}</th>"
                      for lbl, k in (("OFF", "5v5 OFF"), ("OPP DEF", "5v5 OPP DEF"), ("Proj", "5v5"),
                                     ("OFF", "PP OFF"), ("OPP DEF", "PP OPP DEF"), ("Proj", "PP"))) + "</tr>")
    if phone:  # stacked: 5-on-5 table, then power play table (no sideways scrolling on an iPhone)
        out = []
        for name, unit, kind, k in (("5-on-5", "ev", "ev", "5v5"), ("Power play", "pp", "pp", "PP")):
            body = "".join(f"<tr><td class='mu-tm'>{logo(me, 20)}<b>{e(me)}</b></td>{cell(me, f'gf_{unit}', ' mu-g')}"
                           f"{cell(op, f'ga_{unit}')}{proj(side, kind)}</tr>"
                           for side, me, op in (("away", r.away, r.home), ("home", r.home, r.away)))
            hd = (f"<tr class='mu-sec'><th class='mu-tm' rowspan='2'>{tip('Team', TIPS['Unit ranks'], 'tl')}</th>"
                  f"<th class='mu-g' colspan='3'>{name}</th></tr><tr><th class='mu-g'>{tip('OFF', TIPS[f'{k} OFF'])}</th>"
                  f"<th>{tip('OPP DEF', TIPS[f'{k} OPP DEF'])}</th><th>{tip('Proj', TIPS[k])}</th></tr>")
            out.append(f"<div class='mu-box'><table class='mu-t'><thead>{hd}</thead><tbody>{body}</tbody></table></div>")
        return f"<div class='mu mu-phone'>{''.join(out)}</div>"
    return f"<div class='mu'><div class='mu-box'><table class='mu-t'><thead>{head}</thead><tbody>{rows}</tbody></table></div></div>"


KP_STATUS = {"in": ("Plays", "kp-in"), "out": ("OUT", "kp-out"), "dtd": ("Day-to-day", "kp-q"), "gtd": ("Game-time", "kp-q"),
             "": ("–", "muted")}


KP_SIMILAR = 110  # RGB distance under which two team colors count as the same look


KP_REBUILT_NOTE = ("Rebuilt after the fact (no pre-game snapshot was saved that day): Played = dressed for the game "
                   "(NHL box score), effects as of that game day.")
KP_DEFENSE_NOTE = ("Defender numbers are a rough guide: tested on 2021-26 lineups, the defensive side of the injury adjustment "
                   "is too small and noisy to prove on its own (it swings season to season). Attacker numbers hold up every season.")


def load_key_players(day):
    """data/key_players/<day>.json (written by each model run, each team frozen at puck drop; 'rebuilt' days were
    filled in afterwards from who dressed) or {}."""
    path = paths.data(f"key_players/{day}.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def lineup_change(r, kp):
    """(why-row HTML, tooltip text) when a top-3 attacker's status changed since the day's first run, else None."""
    ch = kp.get("changes", {}) if kp.get("date") == r.date else {}
    items = [(t, c) for t in (r.away, r.home) for c in ch.get(t, [])]
    if not items:
        return None
    lab = lambda st: KP_STATUS.get(st, KP_STATUS[""])[0]
    since = kp.get("baseline", {}).get("at", "the first run")
    parts = [f"{e(c['name'])} now <b>{lab(c['to'])}</b> (was {lab(c['from'])}, seen {e(c['at'])}) · {e(t)} "
             f"{'−' if c['to'] == 'out' else '±' if c['to'] in ('dtd', 'gtd') else '+'}{c['impact'] * 100:.1f}%" for t, c in items]
    moved = "" if pd.isna(getattr(r, "first_proj", float("nan"))) else f" · projection {r.first_proj:.2f} → {r.proj:.2f}"
    html_ = (f"<div class='lu-line'><b>⚠ Lineup change since {e(since)}</b>: {'; '.join(parts)}{moved}</div>")
    text = (f"Top-3 attacker status changed since the day's first run ({since}): "
            + "; ".join(f"{c['name']} {lab(c['from'])} → {lab(c['to'])} ({t}, {c['impact'] * 100:.1f}% of its goals)" for t, c in items)
            + (f". Projection {r.first_proj:.2f} → {r.proj:.2f}." if moved else "."))
    return html_, text


KP_ALSO_MIN = 0.02  # 'Also out' under Key players: someone outside the top 5 who is out and worth this many goals


def also_out(r, teams):
    """'Also out' line under Key players: players outside the top 5 who are out tonight and move a team's goals by
    KP_ALSO_MIN+ (from the injury list the projection used; display only). '' when there are none."""
    import unicodedata
    key = lambda n: " ".join(unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode().replace(".", "").lower().split())
    parts = []
    for me, own, opp, outs in ((r.away, r.proj_away, r.proj_home, r.away_out), (r.home, r.proj_home, r.proj_away, r.home_out)):
        listed = [p for side in ("off", "def") for p in teams.get(me, {}).get(side, [])]
        full = {key(p["name"]) for p in listed}
        last = {key(p["name"]).split()[-1] for p in listed if p["status"] == "out"}  # nickname spellings (Matt / Matthew)
        found = []
        for item in ([] if pd.isna(outs) else str(outs).split(";")):
            bits = item.strip().split("|")
            if len(bits) != 3:
                continue
            name, d_off, d_def = bits[0].strip(), float(bits[1]), float(bits[2])
            tag = name[name.index("(") + 1:-1] if name.endswith(")") and "(" in name else ""
            name = name[:name.index("(")].strip() if tag else name
            k = key(name)
            if k in full or (k.split() and k.split()[-1] in last):
                continue  # already in the table
            g_off, g_def = d_off * own, d_def * opp
            if max(g_off, g_def) < KP_ALSO_MIN:
                continue
            eff = ", ".join(x for x in ((f"{-d_off * 100:+.1f}% attack" if abs(d_off) >= 0.0005 else ""),
                                        (f"{d_def * 100:+.1f}% defense" if abs(d_def) >= 0.0005 else "")) if x)
            found.append((max(g_off, g_def), f"{e(name)}{f' <span class=muted>({e(tag)})</span>' if tag else ''} <span class='muted'>{eff}</span>"))
        if found:
            parts.append(f"<b>{e(me)}</b>: " + "; ".join(t for _, t in sorted(found, key=lambda x: -x[0])))
    if not parts:
        return ""
    return (f"<p class='kp-also'>{tip('Also out', f'Out tonight but outside the top 5, and worth at least {KP_ALSO_MIN:.2f} goals. The projection already counts them (it counts everyone out).')}"
            f": {' · '.join(parts)}</p>")


def back_in(r):
    """'Back / new' line under Key players: players dressing tonight whom the team's rating has barely seen (back after
    missing games, or new in an in-season trade; injuries.arrivals) and who move a team's goals by KP_ALSO_MIN+
    (display only: the projection already counts them). '' when there are none."""
    parts = []
    for side, me, own, opp in (("away", r.away, r.proj_away, r.proj_home), ("home", r.home, r.proj_home, r.proj_away)):
        found = []
        for item in str(getattr(r, f"{side}_back", "") or "").split(";"):
            bits = item.strip().split("|")
            if len(bits) != 3:
                continue
            name, up_off, up_def = bits[0].strip(), float(bits[1]), float(bits[2])
            kind = name[name.rindex("(") + 1:-1] if name.endswith(")") else ""
            name = name[:name.rindex("(")].strip() if kind else name
            g = max(up_off * own, up_def * opp)
            if g < KP_ALSO_MIN:
                continue
            eff = ", ".join(x for x in ((f"{up_off * 100:+.1f}% attack" if up_off >= 0.0005 else ""),
                                        (f"{-up_def * 100:+.1f}% defense" if up_def >= 0.0005 else "")) if x)
            found.append((g, f"{e(name)}{f' <span class=muted>({e(kind)})</span>' if kind else ''} <span class='muted'>{eff}</span>"))
        if found:
            parts.append(f"<b>{e(me)}</b>: " + "; ".join(t for _, t in sorted(found, key=lambda x: -x[0])))
    if not parts:
        return ""
    text = ("Playing tonight, but mostly missing from his team's rating, which adds up the whole season: back after missing games, "
            "or new in a trade this season. The projection adds back the part of him the rating hasn't seen yet (players better than "
            f"a replacement only); listed when worth at least {KP_ALSO_MIN:.2f} goals. A player traded away is under Also out as (traded).")
    return f"<p class='kp-also'>{tip('Back / new', text)}: {' · '.join(parts)}</p>"


def moves_html(r):
    """'How the projection moved' box: a log of every run for this game (data/moves/<day>.json, frozen at puck drop):
    the change in the total and its causes, anything else picked up (goalie status, day-to-day, lineup, line), or
    'no change'; '' until the game has been run at least twice."""
    import moves
    hist = moves.load(r.date).get(f"{r.away}@{r.home}", [])
    if len(hist) < 2:
        return ""
    items = [f"<li><b>{e(hist[0]['at'])}</b> {hist[0]['proj']:.2f} <span class='muted'>first run</span></li>"]
    notes = [[]]  # per run, plain text: what moved it and what else was picked up (the chart's dot tooltips)
    for prev, cur in zip(hist, hist[1:]):
        d = cur["proj"] - prev["proj"]
        causes = (moves.explain(prev, cur, r.away, r.home) or [("rounding", None)]) if moves.moved(prev, cur) else []
        news = moves.news(prev, cur, r.away, r.home)
        notes.append([t if g is None else f"{t} {g:+.2f}" for t, g in causes] + news)
        why = [e(t) if g is None else f"{e(t)} <b>{g:+.2f}</b>" for t, g in causes] + [e(t) for t in news]
        delta = (f"<span class='mv-d {'mv-up' if d > 0 else 'mv-dn'}'>{d:+.2f}</span>" if abs(d) >= moves.MIN_MOVE
                 else " <span class='muted'>no change</span>" if not why else "")
        items.append(f"<li><b>{e(cur['at'])}</b> {cur['proj']:.2f} {delta}"
                     + (f"<span class='mv-why'>{'; '.join(why)}</span>" if why else "") + "</li>")
    when = "on game day" if pd.notna(getattr(r, "final_total", np.nan)) else "today"
    return (f"<details class='mu-why'><summary>How the projection moved {when} ({hist[0]['proj']:.2f} → {hist[-1]['proj']:.2f})</summary>"
            f"{moves_chart(hist, notes)}<ul class='mv'>{''.join(items)}</ul><p class='muted small kp-note'>{e(TIPS['Moves'])}</p></details>")


def moves_chart(hist, notes):
    """Line chart of the projected total at each run (one dot per run, x = run times, evenly spaced); the y-axis
    runs from the lowest to the highest total any run has ever projected (moves.all_time_range). Hovering / tapping
    a dot shows that run (the page's .tip box): time, total, change, and notes[i] (its causes and news)."""
    import moves
    ps = [h["proj"] for h in hist]
    lo, hi = moves.all_time_range() or (min(ps), max(ps))
    lo, hi = min(lo, *ps), max(hi, *ps)
    if hi - lo < 0.01:
        return ""
    W, H, L, R, T, B = 420, 170, 34, 12, 12, 26
    x = lambda i: L + (W - L - R) * (i / (len(ps) - 1))
    y = lambda p: T + (H - T - B) * (hi - p) / (hi - lo)
    grid = "".join(f"<line x1='{L}' x2='{W - R}' y1='{y(v):.1f}' y2='{y(v):.1f}' class='mvc-g'/>"
                   f"<text x='{L - 4}' y='{y(v) + 3.5:.1f}' text-anchor='end'>{v:.2f}</text>"
                   for v in (hi, (lo + hi) / 2, lo))
    step = -(-len(ps) // 5)  # at most ~5 time labels; first and last always shown
    ticks = "".join(f"<text x='{x(i):.1f}' y='{H - 8}' text-anchor='{'start' if i == 0 else 'end' if i == len(ps) - 1 else 'middle'}'>"
                    f"{e(h['at'])}</text>" for i, h in enumerate(hist)
                    if i in (0, len(ps) - 1) or (i % step == 0 and len(ps) - 1 - i >= step / 2))
    line = " ".join(f"{x(i):.1f},{y(p):.1f}" for i, p in enumerate(ps))
    dots = ""
    for i, (h, p) in enumerate(zip(hist, ps)):
        d = p - ps[i - 1] if i else 0.0
        cls = "mvc-up" if d >= moves.MIN_MOVE else "mvc-dn" if d <= -moves.MIN_MOVE else "mvc-0"
        tip_ = "\n".join([f"{h['at']}: {p:.2f}" + (" (first run)" if not i else f" ({d:+.2f})" if cls != "mvc-0" else " (no change)")]
                         + [f"• {t}" for t in notes[i]])
        dots += (f"<g class='tip {cls}' tabindex='0' data-tip='{e(tip_)}'><circle cx='{x(i):.1f}' cy='{y(p):.1f}' r='9' class='mvc-hit'/>"
                 f"<circle cx='{x(i):.1f}' cy='{y(p):.1f}' r='4'/></g>")
    return (f"<svg class='mvc' viewBox='0 0 {W} {H}' role='img' aria-label='Projected total at each run: "
            f"{ps[0]:.2f} to {ps[-1]:.2f}; y-axis is the lowest to highest total ever projected'>"
            f"{grid}<polyline points='{line}' class='mvc-l'/>{dots}{ticks}</svg>"
            f"<p class='muted small mvc-n'>Y-axis: lowest ({lo:.2f}) to highest ({hi:.2f}) total the model has ever projected. "
            f"Green dot = up, red = down, gray = no change. Hover or tap a dot for that run.</p>")


def key_players(r, kp, phone=False):
    """Key players table for the why section: each team's top 5 attackers and top 5 defenders, what the model
    takes off if he sits and whether he plays tonight (finished games: as of puck drop; rebuilt days: who dressed)."""
    teams = kp.get("teams", {}) if kp.get("date") == r.date else {}
    if r.away not in teams or r.home not in teams:
        return ""
    team_of = {id(p): t for t, v in teams.items() for side in ("off", "def") for p in v[side]}
    rebuilt = bool(kp.get("rebuilt"))
    when = "Played?" if rebuilt else "Pre-game" if not pd.isna(r.final_total) else "Tonight"
    status = dict(KP_STATUS, **{"in": ("Played", "kp-in"), "out": ("Didn't play", "kp-out")}) if rebuilt else KP_STATUS
    note = KP_DEFENSE_NOTE + (" " + KP_REBUILT_NOTE if rebuilt else "")

    rgb = lambda c: [int(c[i:i + 2], 16) for i in (1, 3, 5)]

    def team_fill(c):
        """Inline style: a team color, with black or white text for contrast."""
        if not c:
            return ""
        r_, g_, b_ = rgb(c)
        ink = "#111" if 0.299 * r_ + 0.587 * g_ + 0.114 * b_ > 150 else "#fff"
        return f" style='background:{c};color:{ink}'"

    ca, ch = COLORS.get(r.away), COLORS.get(r.home)
    if ca and ch and sum((x - y) ** 2 for x, y in zip(rgb(ca), rgb(ch))) ** 0.5 < KP_SIMILAR:
        ch = SECONDARY.get(r.home, ch)  # two reds, two navies...: the home team (listed second) switches
    fills = {r.away: team_fill(ca), r.home: team_fill(ch)}

    def cells(p, side, fill):
        if p is None:
            return f"<td class='kp-n mu-g'{fill}></td><td{fill}></td><td{fill}></td>"
        label, cls = status.get(p["status"], status[""])
        chg = next((c for c in kp.get("changes", {}).get(team_of.get(id(p), ""), []) if c["name"] == p["name"]), None)
        was = f"<span class='kp-was'>was {status.get(chg['from'], status[''])[0]}</span>" if chg else ""
        if p["status"] == "out" and p.get("tag") in ("IR", "scratch"):
            label += f" · {p['tag']}"
        eff = f"{(-1 if side == 'off' else 1) * p['impact'] * 100:+.1f}%" if abs(p["impact"]) >= 0.0005 else "–"
        return (f"<td class='kp-n mu-g{' kp-gone' if p['status'] == 'out' else ''}{' kp-chg' if chg else ''}'{fill}>{'⚠ ' if chg else ''}{e(p['name'])}"
                f" <span class='kp-pos'>{e(p['pos'])}</span></td><td class='mu-v'{fill}>{eff}</td>"
                f"<td{fill}><span class='kp-st {cls}'>{label}</span>{was}</td>")
    if phone:  # stacked: attackers table, then defenders table; team as a header row (no sideways scrolling)
        out = []
        for side, title, key in (("off", "Top 5 attackers", "KP attack"), ("def", "Top 5 defenders", "KP defense")):
            body = "".join(f"<tr class='kp-team'><td colspan='3'>{logo(me, 18)}<b>{e(me)}</b></td></tr>"
                           + "".join(f"<tr>{cells(p, side, fills[me])}</tr>" for p in teams[me][side])
                           for me in (r.away, r.home))
            hd = (f"<tr class='mu-sec'><th colspan='3'>{title}</th></tr><tr><th class='mu-g'>Player</th>"
                  f"<th>{tip('If out', TIPS[key])}</th><th>{when}</th></tr>")
            out.append(f"<div class='mu-box'><table class='mu-t kp-t'><thead>{hd}</thead><tbody>{body}</tbody></table></div>")
        return f"<div class='mu mu-phone'>{''.join(out)}</div>{also_out(r, teams)}{back_in(r)}<p class='muted small kp-note'>{note}</p>"
    rows = []
    for me in (r.away, r.home):
        t, fill = teams[me], fills[me]
        for i in range(5):
            o = t["off"][i] if i < len(t["off"]) else None
            d = t["def"][i] if i < len(t["def"]) else None
            tm = f"<td class='mu-tm' rowspan='5'>{logo(me, 20)}<b>{e(me)}</b></td>" if i == 0 else ""
            rows.append(f"<tr{' class=kp-first' if i == 0 and me == r.home else ''}>{tm}{cells(o, 'off', fill)}{cells(d, 'def', fill)}</tr>")
    head = (f"<tr class='mu-sec'><th class='mu-tm' rowspan='2'>Team</th><th class='mu-g' colspan='3'>Top 5 attackers</th>"
            f"<th class='mu-g' colspan='3'>Top 5 defenders</th></tr><tr>"
            f"<th class='mu-g'>Player</th><th>{tip('If out', TIPS['KP attack'])}</th><th>{when}</th>"
            f"<th class='mu-g'>Player</th><th>{tip('If out', TIPS['KP defense'])}</th><th>{when}</th></tr>")
    return (f"<div class='mu'><div class='mu-box'><table class='mu-t kp-t'><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table></div></div>"
            f"{also_out(r, teams)}{back_in(r)}<p class='muted small kp-note'>{note}</p>")


def unit_ranks(x):
    """'5v5 #3 OFF · #10 DEF  |  PP #7 OFF · #21 DEF' from a rankings row (r_gf_ev, r_ga_ev, r_gf_pp, r_ga_pp)."""
    return f"5v5 #{x['r_gf_ev']} OFF · #{x['r_ga_ev']} DEF  |  PP #{x['r_gf_pp']} OFF · #{x['r_ga_pp']} DEF"


def rank_tags(day=None):
    """{team: '#3 OFF / #10 DEF'} (current, or as of game day with day=); {} when there are no rankings.
    Total Offense / Total Defense ranks; days saved before those existed use the model's goals ranks."""
    r = load_rankings(day) if day is not None else None
    r = load_rankings() if r is None and (day is None or day == date.today().isoformat()) else r
    if r is None:
        return {}
    o, d_ = ("r_score_off", "r_score_def") if "r_score_off" in r else ("r_gf", "r_ga")
    return {x["team"]: f"#{x[o]} OFF / #{x[d_]} DEF" for _, x in r.iterrows()}


TEAM_GAMES = 10


def team_panels(d):
    """{team: HTML panel of its last TEAM_GAMES finished games this season}: projected vs actual goals, the game total
    vs the line, and the last pre-game call and how it did (the same call and line the dashboard grades)."""
    g = current(d[d.final_total.notna()])
    now = rank_lookup(date.today().isoformat())
    out = {}
    for t in sorted(set(g.away) | set(g.home)):
        x = g[(g.away == t) | (g.home == t)].sort_values(["date", "start_utc"], ascending=False).head(TEAM_GAMES)
        rows, pg, ag = [], [], []
        for r in x.itertuples():
            home = r.home == t
            opp = r.away if home else r.home
            proj, goals = (r.proj_home, r.home_score) if home else (r.proj_away, r.away_score)
            pg.append(proj); ag.append(goals)
            o_ = rank_lookup(r.date).get(opp)  # the opponent's ranks on that game day
            o_ev = "–" if o_ is None or "r_gf_ev" not in o_ else f"#{o_['r_gf_ev']} / #{o_['r_ga_ev']}"
            o_pp = "–" if o_ is None or "r_gf_pp" not in o_ else f"#{o_['r_gf_pp']} / #{o_['r_ga_pp']}"
            c, res = call_result(r, bool(r.flag))
            if res is None:
                outcome = "<span class='muted'>no line</span>"
            elif c in ("PASS", "AVOID"):
                outcome = {"W": "<span class='res W'>✓ under</span>", "L": "<span class='res L'>✗ over</span>"}.get(res, "<span class='res P'>push</span>")
            else:
                outcome = f"<span class='res {res}'>{res}</span>"
            back = " <span class='muted' title='Backfilled Oct 2 from pre-game data (opening line); not in the paper record'>†</span>" if "retroactively" in str(r.logged_at) else ""
            rows.append(f"<tr><td>{pd.Timestamp(r.date):%b %-d}{back}</td><td class='tm'>{'vs' if home else '@'} {logo(opp, 18)}<b>{e(opp)}</b></td>"
                        f"<td class='num tg-x'>{o_ev}</td><td class='num tg-x'>{o_pp}</td><td class='num'>{proj:.2f}</td><td class='num'><b>{int(goals)}</b></td>"
                        f"<td class='num tg-x'>{r.proj:.2f}</td><td class='num'><b>{int(r.final_total)}</b></td>"
                        f"<td class='num'>{'–' if pd.isna(r.bet_total) else line(r.bet_total)}</td>"
                        f"<td><span class='callpill c-{c.lower()}'>{c}</span><span class='tg-res-m'> {outcome}</span></td><td class='tg-x'>{outcome}</td></tr>")
        n = len(x)
        seven = int((x.final_total >= 7).sum())
        summ = (f"Last {n} game{'s' if n != 1 else ''} this season: scored <b>{np.mean(ag):.2f}</b> a game vs <b>{np.mean(pg):.2f}</b> projected; "
                f"{seven} of {n} went 7+ goals.")
        mine = now.get(t)
        ranks = (f"<p class='tg-ranks'>{tip('Ranks now', TIPS['Unit ranks'], 'tl')}: <b>{e(unit_ranks(mine))}</b></p>"
                 if mine is not None and "r_gf_ev" in mine else "")
        out[t] = (f"<div class='tg'>{ranks}<p class='tg-sum'>{summ}</p><div class='scroll'><table class='tg-t'><thead><tr><th>Date</th><th>Opponent</th>"
                  f"<th class='num tg-x'>{tip('Opp 5v5 OFF / DEF', 'The opponent’s 5-on-5 ranks on that game day: goals scored / goals allowed (1 = best of 32).')}</th>"
                  f"<th class='num tg-x'>{tip('Opp PP OFF / DEF', 'The opponent’s power-play ranks on that game day: power-play goals / power-play goals allowed (1 = best of 32).')}</th>"
                  f"<th class='num'>{tip('Proj', f'{TEAMS.get(t, t)} projected goals (last run before the game).')}</th><th class='num'>Goals</th>"
                  f"<th class='num tg-x'>{tip('Proj tot', 'Projected game total (last run before the game).')}</th><th class='num'>Total</th>"
                  f"<th class='num'>{tip('Line', 'Last pre-game line, the one the dashboard grades.')}</th><th>Call</th><th class='tg-x'>Result</th></tr></thead>"
                  f"<tbody>{''.join(rows)}</tbody></table></div></div>")
    return out


CAL_EDGES = (0.40, 0.45, 0.50)  # P(7+) bins: under 40%, 40-45%, 45-50%, 50%+ (tails beyond are ~10 games a season)


def calibration_bins(p7, hit):
    """[(label, games, mean predicted, share that went 7+)] per P(7+) bin, skipping empty bins."""
    p7, hit = np.asarray(p7, float), np.asarray(hit, float)
    edges = (0.0,) + CAL_EDGES + (1.01,)
    out = []
    for lo, hi in zip(edges, edges[1:]):
        m_ = (p7 >= lo) & (p7 < hi)
        if m_.any():
            label = f"under {CAL_EDGES[0]:.0%}" if lo == 0 else f"{lo:.0%}+" if hi > 1 else f"{lo:.0%}–{hi:.0%}"
            out.append((label, int(m_.sum()), float(p7[m_].mean()), float(hit[m_].mean())))
    return out



CAL_MIN_GAMES = 10
CALIBRATION_BACKTEST = [  # (bin label, games, mean predicted P(7+), share that went 7+): research/studies/p7_calibration.py
    # (tests.yml checks these against the current model every push and prints new numbers when they drift)
    ("under 40%", 853, 0.3769, 0.3834),
    ("40%–45%", 1569, 0.4252, 0.4506),
    ("45%–50%", 1158, 0.4717, 0.4715),
    ("50%+", 356, 0.5224, 0.5309),
]


CAL_NOTE = """<div class='cal-note'><b>What this chart shows</b>
  <p>Each dot is a group of games with a similar P(7+). It compares what the model predicted with what actually happened.</p>
  <ul><li><b>On the line:</b> the model's percentages are about right.</li>
  <li><b>Above the line:</b> more games went 7+ than the model expected.</li>
  <li><b>Below the line:</b> fewer games went 7+ than the model expected.</li></ul>
  <p><b>Circles</b> are past seasons and <b>squares</b> are this season. This season's dots will jump around until there are a lot
  more games, so don't read much into them yet.</p></div>"""


def calibration(s):
    """Calibration chart + table: predicted P(7+) vs how often games went 7+, per P(7+) bin, for the 2023-26 backtest
    and this season (last pre-game P(7+) of finished games). Dots on the diagonal = the percentages can be trusted."""
    live = calibration_bins(s.p7, s.final_total >= 7)
    shown = [b for b in live if b[1] >= CAL_MIN_GAMES]  # tiny bins (a few games) stay in the table only
    series = [("Backtest 2023-26", "cal-a", "circle", CALIBRATION_BACKTEST), ("This season", "cal-b", "square", shown)]
    xlo, xhi = 0.35, 0.55
    ys = [b[3] for *_, pts in series for b in pts]
    ylo, yhi = min([0.30] + [np.floor(v * 20) / 20 for v in ys]), max([0.60] + [np.ceil(v * 20) / 20 for v in ys])
    W, H, L, R, T, B = 520, 300, 46, 120, 14, 40
    X = lambda v: L + (v - xlo) / (xhi - xlo) * (W - L - R)
    Y = lambda v: T + (yhi - v) / (yhi - ylo) * (H - T - B)
    g = "".join(f"<line class='cal-grid' x1='{L}' x2='{W - R}' y1='{Y(t):.1f}' y2='{Y(t):.1f}'/>"
                f"<text class='cal-ax' x='{L - 6}' y='{Y(t) + 4:.1f}' text-anchor='end'>{t:.0%}</text>"
                for t in np.arange(ylo, yhi + 1e-9, 0.05))
    g += "".join(f"<text class='cal-ax' x='{X(t):.1f}' y='{H - B + 16}' text-anchor='middle'>{t:.0%}</text>"
                 for t in np.arange(xlo, xhi + 1e-9, 0.05))
    d0, d1 = max(xlo, ylo), min(xhi, yhi)  # the diagonal where both axes overlap
    g += (f"<line class='cal-diag' x1='{X(d0):.1f}' y1='{Y(d0):.1f}' x2='{X(d1):.1f}' y2='{Y(d1):.1f}'/>"
          f"<text class='cal-ax' x='{X(d1) - 4:.1f}' y='{Y(d1) - 6:.1f}' text-anchor='end'>perfect</text>"
          f"<text class='cal-ax' x='{(L + W - R) / 2:.0f}' y='{H - 6}' text-anchor='middle'>Model P(7+)</text>"
          f"<text class='cal-ax' transform='rotate(-90)' x='{-(T + H - B) / 2:.0f}' y='12' text-anchor='middle'>Went 7+</text>")
    ends = []  # each line's end label: [name, x, y]
    for name, cls, shape, pts in series:
        if not pts:
            continue
        xy = [(X(b[2]), Y(b[3])) for b in pts]
        if len(xy) > 1:
            g += f"<polyline class='cal-line {cls}' points='{' '.join(f'{x:.1f},{y:.1f}' for x, y in xy)}'/>"
        for (x, y), b in zip(xy, pts):
            t = f"{name}, P(7+) {b[0]}: {b[1]} games. Model said {b[2]:.0%}, {b[3]:.0%} went 7+."
            mark = (f"<circle class='{cls}' cx='{x:.1f}' cy='{y:.1f}' r='5'/>" if shape == "circle" else
                    f"<rect class='{cls}' x='{x - 4.5:.1f}' y='{y - 4.5:.1f}' width='9' height='9' rx='1.5'/>")
            g += f"<g class='tip cal-pt' tabindex='0' data-tip='{e(t)}'><circle class='cal-hit' cx='{x:.1f}' cy='{y:.1f}' r='12'/>{mark}</g>"
        ends.append([name, xy[-1][0] + 10, xy[-1][1] + 4])
    if len(ends) == 2 and abs(ends[0][2] - ends[1][2]) < 14:  # the two end labels would overlap: 14 px apart
        mid, (up, down) = (ends[0][2] + ends[1][2]) / 2, sorted(ends, key=lambda x: x[2])
        up[2], down[2] = mid - 7, mid + 7
    g += "".join(f"<text class='cal-lbl' x='{x:.1f}' y='{y:.1f}'>{e(n)}</text>" for n, x, y in ends)
    legend = "".join(f"<span class='cal-key'><svg width='12' height='12'>{'<circle cx=6 cy=6 r=5' if sh == 'circle' else '<rect x=1.5 y=1.5 width=9 height=9 rx=1.5'} class='{c}'/></svg>{e(n)}"
                     f"{'' if pts else f' <span class=muted>(no group with {CAL_MIN_GAMES}+ games yet)</span>'}</span>" for n, c, sh, pts in series)
    lv = {b[0]: b for b in live}
    rows = "".join(f"<tr><td>{b[0]}</td><td class='num'>{b[1]:,}</td><td class='num'>{b[2]:.0%}</td><td class='num'>{b[3]:.0%}</td>"
                   + (f"<td class='num'>{lv[b[0]][1]}</td><td class='num'>{lv[b[0]][2]:.0%}</td><td class='num'>{lv[b[0]][3]:.0%}</td>"
                      if b[0] in lv else "<td class='num muted'>0</td><td class='num muted'>–</td><td class='num muted'>–</td>") + "</tr>"
                   for b in CALIBRATION_BACKTEST)
    return (f"<h3>{tip('P(7+) calibration', 'Games grouped by the model’s chance of 7+ goals. Each dot = how often those games actually went 7+. On the diagonal = the percentages can be trusted.', 'tl')}</h3>"
            f"<div class='cal-legend'>{legend}</div>"
            f"<div class='cal-row'><div class='cal-wrap'><svg class='cal' viewBox='0 0 {W} {H}' role='img' aria-label='P(7+) calibration: model chance vs how often games went 7+'>{g}</svg></div>"
            f"{CAL_NOTE}</div>"
            f"<div class='scroll'><table class='acc-t'><thead><tr><th>Model P(7+)</th><th class='num'>Backtest games</th><th class='num'>Model</th><th class='num'>Went 7+</th>"
            f"<th class='num'>This season</th><th class='num'>Model</th><th class='num'>Went 7+</th></tr></thead><tbody>{rows}</tbody></table></div>"
            f"<p class='muted small'>This season's groups appear on the chart once they have {CAL_MIN_GAMES}+ games; smaller ones are in the table only.</p>")


def rankings(d=None):
    """Total Offense / Total Defense: nine stats per game, combined by how well each predicts future goals
    (split_model.WEIGHTS), plus the model's own goals vs an average team and strength of schedule."""
    r = load_rankings()
    if r is None or "r_score_off" not in r:
        return ""
    n = len(r)
    panels = team_panels(d) if d is not None else {}

    def detail(team, stats=""):  # hidden panel row under the team's row (opened by clicking the row); the game-by-game
        # part is written once per team (a <template>, below the tables) and copied in when the row is first opened
        return f"<tr class='rk-detail' data-team='{e(team)}' hidden><td colspan='99'>{stats}<div class='rk-games'></div></td></tr>"
    templates = "".join(f"<template id='rkg-{e(t)}'>{panels.get(t, '')}</template>" for t in sorted(set(r.team)))
    templates += "<template id='rkg-none'><p class='muted tg-sum'>No finished games logged yet this season.</p></template>"

    def tcls(rank):  # rank fifths: 1st fifth = great ... last fifth = trash (green = strong unit)
        return "t-" + TIER_NAMES[4 - min(4, (rank - 1) * 5 // n)]

    stats = [s for _, keys in RANK_GROUPS for k in keys for s in RANK_STATS if s[0] == k]  # grouped order
    first = {keys[0] for _, keys in RANK_GROUPS}  # first column of each group: a divider line before it (class g1)

    def table(kind):
        side, score, model, opp = (("F", "score_off", "gf", "opp_d") if kind == "off" else ("A", "score_def", "ga", "opp_o"))
        k = "Rank OFF" if kind == "off" else "Rank DEF"
        w = split_model.WEIGHTS[side]

        def adj(x):  # Total rank after the schedule correction
            if not x["games"]:
                return "<td class='num muted' data-k='99'>–</td>"
            mv = x[f"r_{score}"] - x[f"r_{score}_adj"]
            arrow = "" if mv == 0 else f" <span class='{'pos' if mv > 0 else 'neg'} small'>{'↑' if mv > 0 else '↓'}{abs(mv)}</span>"
            return f"<td class='num {tcls(x[f'r_{score}_adj'])}' data-k='{x[f'r_{score}_adj']}'><b>#{x[f'r_{score}_adj']}</b>{arrow}</td>"

        def sched(x):  # last column
            if not x["games"]:
                return "<td class='num muted rk-x g1' data-k='99'>–</td>"
            return f"<td class='num rk-x g1' data-k='{x[f'r_{opp}']}'>#{x[f'r_{opp}']} <span class='muted small'>{x[opp] * 100:+.1f}%</span></td>"

        def phone_stats(x):  # phone only (the stat columns are hidden there): the nine stats + schedule in the panel
            items = "".join(f"<div class='rk-ms {tcls(x[f'r_{c}{side}'])}'><span>{e(h)}</span><b>{x[f'{c}{side}']:.{dec}f}</b>"
                            f"<span class='small'>#{x[f'r_{c}{side}']}</span></div>" for c, h, dec, _ in stats)
            if x["games"]:
                items += f"<div class='rk-ms'><span>Sched</span><b>#{x[f'r_{opp}']}</b><span class='small'>{x[opp] * 100:+.1f}%</span></div>"
            return f"<div class='rk-mstats'>{items}</div>"
        rows = "".join(
            f"<tr class='rk-row' data-team='{e(x['team'])}' title='Click for {e(x['team'])} game-by-game'><td class='num' data-k='{x[f'r_{score}']}'>{x[f'r_{score}']}</td><td class='tm' data-k='{e(x['team'])}'><span class='rk-caret'>▸</span>{logo(x['team'], 30)}<b title='{e(TEAMS.get(x['team'], x['team']))}'>{e(x['team'])}</b></td>"
            f"<td class='num g1 {tcls(x[f'r_{score}'])}' data-k='{x[f'r_{score}']}'><b>{x[score] * (1 if kind == 'off' else -1):+.2f}</b></td>"
            f"<td class='num {tcls(x[f'r_{model}'])}' data-k='{x[f'r_{model}']}'>{x[model]:.2f} <span class='muted small'>#{x[f'r_{model}']}</span></td>" + adj(x)
            + "".join(f"<td class='num rk-x{' g1' if c in first else ''} {tcls(x[f'r_{c}{side}'])}' data-k='{x[f'r_{c}{side}']}'>{x[f'{c}{side}']:.{dec}f} <span class='muted small'>#{x[f'r_{c}{side}']}</span></td>"
                      for c, _, dec, _ in stats)
            + sched(x) + "</tr>" + detail(x["team"], phone_stats(x))
            for _, x in r.sort_values(f"r_{score}").iterrows())
        verb = "allowed" if kind == "def" else ""
        heads = "".join(f"<th class='num rk-x{' g1' if c in first else ''}'>{tip(h, f'{expl}{(' ' + verb) if verb else ''}. Weight in the total: {w[c] * 100:.0f}%. ' + ('Rank 1 = most.' if kind == 'off' else 'Rank 1 = fewest.'), 'tr' if i > 4 else '')}</th>"
                        for i, (c, h, _, expl) in enumerate(stats))
        groups = ("<tr class='rk-g'><th></th><th></th><th class='g1' colspan='3'>Overall</th>"
                  + "".join(f"<th class='rk-x g1' colspan='{len(keys)}'>{g}</th>" for g, keys in RANK_GROUPS)
                  + "<th class='rk-x g1'>Schedule</th></tr>")
        title = "Total Offense" if kind == "off" else "Total Defense (stats allowed)"
        return (f"<div class='rk' data-kind='{'offense' if kind == 'off' else 'defense'}' hidden><h3>{title}</h3><table class='gt rk-t' data-sort='2'><thead>{groups}<tr><th class='num'>#</th><th>Team</th>"
                f"<th class='num g1'>{tip('Total', TIPS[k + ' composite'])}</th><th class='num'>{tip('Model', TIPS[k + ' total'])}</th>"
                f"<th class='num'>{tip('Adj #', TIPS['Rank adj'])}</th>{heads}"
                f"<th class='num rk-x g1'>{tip('Sched', TIPS[k + ' sched'], 'tr')}</th>"
                f"</tr></thead><tbody>{rows}</tbody></table>{how}</div>")
    def overview():
        """The first view: per team its Total Offense and Defense ranks with the model's goals for / against an average
        opponent, Form over the last 14 days and the schedule faced this season (each from its own view); sortable."""
        fw = form_frame()
        f14 = {}
        if fw is not None:
            x = fw[fw.window.astype(str) == "14"].sort_values("net", ascending=False).reset_index(drop=True)
            f14 = {w_.team: (w_.net, i + 1) for i, w_ in x.iterrows()}
        fcls = form_cls  # the Form view's colours

        def form_cell(t):
            if t not in f14:
                return "<td class='num ov muted' data-k='99'>–</td>"
            net, rk = f14[t]
            return f"<td class='num ov {fcls(net)}' data-k='{-net:.4f}'><b>{net:+.2f}</b><span class='ov-s'>#{rk} of {len(f14)}</span></td>"

        def sched_cell(x):
            if not x["games"]:
                return "<td class='num ov muted' data-k='99'>–</td>"
            chips = "".join(f"<span class='ov-c'><span class='fm-sl'>{s}</span><span class='fm-chip fm-{sched_level(c, x[c]).lower()}'>"
                            f"{SCHED_WORDS.get((c, sched_level(c, x[c])), ('', 'Avg'))[1]}</span></span>" for s, c in (("D", "opp_d"), ("O", "opp_o")))
            return f"<td class='num ov' data-k='{x['opp_d'] - x['opp_o']:.4f}'>{chips}</td>"  # toughest schedule first
        rows = "".join(
            f"<tr class='rk-row'><td class='num rk-x' data-k='{x['r_score_off']}'>{x['r_score_off']}</td>"
            f"<td class='tm' data-k='{e(x['team'])}'>{logo(x['team'], 26)}<b title='{e(TEAMS.get(x['team'], x['team']))}'>{e(x['team'])}</b></td>"
            f"<td class='num ov {tcls(x['r_score_off'])}' data-k='{x['r_score_off']}'><b>#{x['r_score_off']}</b><span class='ov-s'>{x['gf']:.2f} for</span></td>"
            f"<td class='num ov {tcls(x['r_score_def'])}' data-k='{x['r_score_def']}'><b>#{x['r_score_def']}</b><span class='ov-s'>{x['ga']:.2f} against</span></td>"
            + form_cell(x["team"]) + sched_cell(x) + "</tr>"
            for _, x in r.sort_values("r_score_off").iterrows())
        heads = (f"<th class='num rk-x'>#</th><th>Team</th><th class='num'>{tip('Offense', TIPS['Rank OFF composite'])}</th>"
                 f"<th class='num'>{tip('Defense', TIPS['Rank DEF composite'])}</th>"
                 f"<th class='num'>{tip('Form, last 14', 'Goals a game better (+) or worse (−) than the model expected over the last 14 days, both ends together, and its rank (the Form view). Context only: not in the projection.', 'tr')}</th>"
                 f"<th class='num'>{tip('Schedule', 'How good the defenses (D) and scoring teams (O) this team has faced this season were: Good / Avg / Bad (the Sched column of the Offense and Defense views).', 'tr')}</th>")
        note = ("<details class='mu-why rk-how'><summary>How to read this</summary><ul class='notes'>"
                "<li><b>Offense / Defense</b> = the team's Total rank in those views (#1 = scores the most / allows the fewest), with "
                "the goals the model projects it to score and allow against a league-average opponent (what the picks use).</li>"
                "<li><b>Form, last 14</b> = goals a game better or worse than the model expected over the last 14 days (the Form view). "
                "Context only: it isn't in the projection.</li>"
                "<li><b>Schedule</b> = how tough the defenses (D) and offenses (O) faced this season have been.</li>"
                "<li>Colors: green = strong, red = weak. Click a column to sort; Offense, Defense and Form have the details.</li></ul></details>")
        return (f"<div class='rk' data-kind='overview'><h3>Overview</h3><table class='gt rk-t ov-t' data-sort='2'><thead><tr>{heads}</tr></thead>"
                f"<tbody>{rows}</tbody></table>{note}</div>")
    form = form_view()
    wf = split_model.WEIGHTS
    fmt = lambda side: ", ".join(f"{h} {wf[side][c] * 100:.0f}%" for c, h, *_ in sorted(RANK_STATS, key=lambda t: -wf[side][t[0]]))
    how = ("<details class='mu-why rk-how'><summary>How to read this</summary><ul class='notes'><li><b>Total</b> = the nine stats "
           "combined, each weighted by how well it predicted a team's future goals in 2021-26 (half a season vs the other half, "
           "320 team-halves). Offense: " + fmt("F") + ". Defense: " + fmt("A") + ".</li>"
           "<li><b>Scoring</b> = goals, power-play goals and rebound goals; <b>Shot quality</b> = expected goals (all, and from "
           "high-danger shots) and high-danger shots; <b>Shot volume</b> = shots on goal, shot attempts and rebound shots.</li>"
           "<li>Stats are per game and built like the model's ratings: last season pulled a third of the way to league average "
           "and worth 15 games, then this season's games. Early in the season they are mostly last season.</li>"
           "<li><b>Model</b> = the goals the model projects against a league-average opponent (what the picks use). "
           "<b>Sched</b> = how tough the opponents faced have been, judged by their Total Defense (for offense) or Total Offense "
           "(for defense) scores. <b>Adj #</b> = the Total rank after correcting every stat for that schedule.</li>"
           "<li>Colors = rank fifths, green = strong, red = weak. The #OFF / #DEF tags on the dashboard use these Total ranks.</li>"
           f"<li>Click a team to see its last {TEAM_GAMES} games this season: projected vs actual goals, the total vs the line, "
           "and the model's last pre-game call. † = backfilled day (opening line), not in the paper record.</li></ul></details>")
    switch = ("<div class='rk-switch' role='tablist'><button type='button' data-show='overview' class='on'>Overview</button>"
              "<button type='button' data-show='offense'>Offense</button><button type='button' data-show='defense'>Defense</button>"
              + ("<button type='button' data-show='form'>Form</button>" if form else "") + "</div>")
    return f"{switch}<div class='rk-wrap rk-stack'>{overview()}{table('off')}{table('def')}{form}</div>{templates}"


FORM_COLS = (  # (column, header, explanation); every number is per game, + = good for the team
    ("net", "Overall", "Scoring + Defense: goals a game better (+) or worse (−) than the model expected, both ends combined."),
    ("scoring", "Scoring", "Goals scored a game minus what the model projected before each game. + = scored more than expected."),
    ("allowing", "Defense", "Goals the model projected against minus goals actually allowed, a game. + = allowed fewer than expected (good defense)."),
    ("finishing", "Shooting luck", "Goals scored minus expected goals (xG), a game, vs the league average. + = finishing chances better than usual (skill or hot shooting; usually fades)."),
    ("goaltending", "Goalie luck", "Expected goals against minus goals allowed, a game, vs the league average. + = goalies stopping more than expected (usually fades)."),
)
FORM_WINDOWS = (("season", "Season"), ("30", "Last 30"), ("14", "Last 14"), ("7", "Last 7"))
FORM_SCHED = (  # schedule faced in the window (trends.team_form with rankings), judged by today's Total ranks
    ("opp_d", "Defenses faced", "How good the defenses this team played in this window were. <b>Good defenses</b> = they allow 3%+ fewer goals "
     "than an average defense, <b>Bad defenses</b> = 3%+ more, else <b>Average</b>. Tap a cell for how many games were against a top-10 "
     "Total Defense or one of the 5 worst, and each opponent with its rank. Scoring already accounts for this (each game's "
     "projection includes the opponent); Finish doesn't."),
    ("opp_o", "Offenses faced", "How good the scoring teams this team played in this window were. <b>Good scorers</b> = they score 3%+ more goals "
     "than an average offense, <b>Bad scorers</b> = 3%+ fewer. Tap a cell for how many games were against a top-10 Total Offense or one "
     "of the 5 worst, and each opponent with its rank. Allowing already accounts for this; Goalie doesn't."),
)
SCHED_EDGE = 0.03  # 3% more / fewer goals than average = Tough / Easy
SCHED_WORDS = {("opp_d", "Tough"): ("Good defenses", "Good"), ("opp_d", "Easy"): ("Bad defenses", "Bad"),  # (desktop, phone)
               ("opp_o", "Tough"): ("Good scorers", "Good"), ("opp_o", "Easy"): ("Bad scorers", "Bad")}
BOTTOM5_RANK = 28  # Total rank 28-32 of 32 = a bottom-5 defense / offense


def bottom5(r, c):
    """Games in the window against a bottom-5 defense (c = 'opp_d') or offense ('opp_o'), from the opponents' ranks."""
    k = 1 if c == "opp_d" else 2
    return sum(float(o.split(":")[k]) >= BOTTOM5_RANK for o in str(r.opps).split(";") if o.count(":") == 2)


def sched_level(c, v):
    """'Tough' / 'Average' / 'Easy' for the defenses (opp_d: − = good defenses) or offenses (opp_o: + = good offenses) faced."""
    hard = -v if c == "opp_d" else v
    return "Tough" if hard >= SCHED_EDGE else "Easy" if hard <= -SCHED_EDGE else "Average"


def sched_tip(r, c):
    """Hover / tap text: each opponent (newest first) with its rank, and the goals vs average."""
    which, k = ("Defenses", 1) if c == "opp_d" else ("Offenses", 2)
    opps = [o.split(":") for o in str(r.opps).split(";") if o]
    lst = ", ".join(f"{o[0]} #{o[k]}" for o in opps)
    v = getattr(r, c)
    more = "allow" if c == "opp_d" else "score"
    top = int(getattr(r, "top10_d" if c == "opp_d" else "top10_o"))
    return (f"{which} faced, newest first (#1 = best): {lst}. On average they {more} {abs(v) * 100:.0f}% "
            f"{'more' if v > 0 else 'fewer'} goals than average. {top} of {r.gp} games vs a top-10, {bottom5(r, c)} vs a bottom-5.")


def form_notes(x, label, f):
    """'Right now' notes for one window of the Form view, written from that window's numbers."""
    if x.empty:
        return ""
    team = lambda r: f"{e(TEAMS.get(r.team, r.team))} ({r.net:+.2f})"
    top, bottom = x.head(3), x.tail(3).iloc[::-1]
    items = [f"<li><b>Most above expectations</b>: {', '.join(team(r) for r in top.itertuples())}.</li>",
             f"<li><b>Most below expectations</b>: {', '.join(team(r) for r in bottom.itertuples())}.</li>"]
    why = []
    for r in pd.concat([top, bottom]).itertuples():  # what drives the biggest movers
        part = max((("goaltending", "its goalies", r.goaltending), ("finishing", "its finishing", r.finishing)), key=lambda t: abs(t[2]))
        if abs(r.net) >= 0.3 and abs(part[2]) >= 0.5 * abs(r.net) and np.sign(part[2]) == np.sign(r.net):
            why.append(f"{e(r.team)} is mostly {part[1]} ({part[2]:+.2f})")
    if why:
        items.append(f"<li><b>Why</b>: {'; '.join(why)}.</li>")
    split = [f"{e(r.team)} (scoring {r.scoring:+.2f}, goalie {r.goaltending:+.2f})" for r in x.itertuples()
             if abs(r.scoring) >= 0.75 and abs(r.goaltending) >= 0.75 and np.sign(r.scoring) != np.sign(r.goaltending)]
    if split:
        items.append(f"<li><b>Scoring and goaltending pulling opposite ways</b>: {', '.join(split)}.</li>")
    if "opp_d" in x and x.opp_d.notna().any():  # schedule faced, in words
        sd = x.dropna(subset=["opp_d"])
        fmt = lambda r: f"{e(r.team)} ({int(r.top10_d)} of {r.gp} vs top-10, {bottom5(r, 'opp_d')} vs bottom-5)"
        tough, easy = sd[sd.opp_d <= -SCHED_EDGE].sort_values("opp_d"), sd[sd.opp_d >= SCHED_EDGE].sort_values("opp_d", ascending=False)
        if len(tough):
            items.append(f"<li><b>Toughest defenses faced</b>: {', '.join(fmt(r) for r in tough.head(3).itertuples())}.</li>")
        if len(easy):
            items.append(f"<li><b>Easiest defenses faced</b>: {', '.join(fmt(r) for r in easy.head(3).itertuples())}.</li>")
        good = [f"{e(r.team)} ({r.scoring:+.2f}, {int(r.top10_d)} of {r.gp} vs top-10)" for r in tough.itertuples() if r.scoring >= 0.5]
        bad = [f"{e(r.team)} ({r.scoring:+.2f})" for r in easy.itertuples() if r.scoring <= -0.5]
        if good:
            items.append(f"<li><b>Scoring well against tough defenses</b>: {', '.join(good)}.</li>")
        if bad:
            items.append(f"<li><b>Scoring poorly even against easy defenses</b>: {', '.join(bad)}.</li>")
    windows = f.groupby("window").gp.sum()
    if label != "Season" and "season" in windows and windows.get(next(w for w, l in FORM_WINDOWS if l == label)) == windows["season"]:
        items.append("<li class='muted'>Same games as the season so far (the season is younger than this window).</li>")
    gp = x.gp
    items.append(f"<li class='muted'>{gp.min()}-{gp.max()} games per team in this window.</li>")
    return f"<h4 class='fm-h'>Right now ({e(label.lower())})</h4><ul class='notes fm-notes'>{''.join(items)}</ul>"


def form_frame():
    """data/team_form.csv (written by each model run) as the Form view shows it: finishing / goaltending vs the league
    average in each window. None when missing. Also the game notes' form numbers (src/notes.py)."""
    path = paths.data("team_form.csv")
    if not os.path.exists(path):
        return None
    f = pd.read_csv(path)
    if f.empty:
        return None
    for c in ("finishing", "goaltending"):  # vs the league average in that window (league-wide G - xG drifts by season)
        f[c] = f[c] - f.groupby("window")[c].transform(lambda v: np.average(v, weights=f.loc[v.index, "gp"]))
    return f


def form_cls(v):
    """Form numbers (goals a game vs what the model expected): green = better, red = worse, darker = bigger; within ±0.2 =
    no colour. Also the Overview's Form cell and the game notes' Form numbers (src/notes.py)."""
    return "" if -0.2 < v < 0.2 else "t-" + ("great" if v >= 0.5 else "good" if v > 0 else "trash" if v <= -0.5 else "bad")


TREND_EDGE = 0.3  # Last 14 Overall this much above / below the season = Heating up / Cooling off


def form_trend(f, cls, sched, sched_cell, sched_phone):
    """Form view 'Trend' table: each team's Overall (goals a game vs what the model expected) in every window side by side,
    plus Heating up / Cooling off and the defenses / scoring teams faced, both over the last 14 days. cls, sched_cell and
    sched_phone = the Form view's cell colour and schedule cells."""
    w = f.assign(window=f.window.astype(str)).pivot(index="team", columns="window", values=["net", "gp"])
    x = pd.DataFrame({"team": w.index, **{k: w[("net", k)].values for k, _ in FORM_WINDOWS},
                      **{f"gp{k}": w[("gp", k)].values for k, _ in FORM_WINDOWS}}).sort_values("season", ascending=False).reset_index(drop=True)
    x["trend"] = x["14"] - x["season"]

    def trend(v):
        if pd.isna(v):
            return "<td class='num muted' data-k='99'>–</td>"
        hot, cold = v >= TREND_EDGE, v <= -TREND_EDGE
        long, short, c = (("▲ Heating up", "▲ Up", "fm-hot") if hot else ("▼ Cooling off", "▼ Down", "fm-cold") if cold
                          else ("Steady", "–", "fm-steady"))
        chip = f"<span class='fm-trend {c}'><span class='fm-long'>{long}</span><span class='fm-short'>{short}</span></span>"
        return f"<td class='num' data-k='{-v:.4f}'>{tip(chip, f'Last 14 days {v:+.2f} goals a game vs its season.', 'tr')}</td>"

    def cell(r, k):
        v, gp = getattr(r, f"w{k}"), getattr(r, f"gp{k}")
        if pd.isna(v):
            return "<td class='num muted' data-k='99'>–</td>"
        return f"<td class='num {cls(v)}' data-k='{-v:.4f}'><b>{v:+.2f}</b><span class='fm-g'>{int(gp)} gp</span></td>"
    y = x.rename(columns={k: f"w{k}" for k, _ in FORM_WINDOWS})  # w30 etc.: row fields can't start with a digit
    last14 = f[f.window.astype(str) == "14"].set_index("team")

    def faced(team):  # the defenses / scoring teams faced over the last 14 days (same cells as the window tables)
        if not sched:
            return ""
        if team not in last14.index:
            return "<td class='num muted fm-sd g1' data-k='99'>–</td><td class='num muted fm-sd' data-k='99'>–</td><td class='num muted fm-sm g1' data-k='99'>–</td>"
        r = last14.loc[team]
        return "".join(sched_cell(r, c) for c, _, _ in sched) + sched_phone(r)
    rows = "".join(f"<tr class='rk-row'><td class='num rk-x' data-k='{i + 1}'>{i + 1}</td><td class='tm' data-k='{e(r.team)}'>"
                   f"{logo(r.team, 26)}<b>{e(r.team)}</b></td>" + "".join(cell(r, k) for k, _ in FORM_WINDOWS) + trend(r.trend)
                   + faced(r.team) + "</tr>" for i, r in enumerate(y.itertuples()))
    heads = "".join(f"<th class='num{' g1' if k == 'season' else ''}'>{lbl}</th>" for k, lbl in FORM_WINDOWS)
    heads += f"<th class='num g1'>{tip('Trend', 'Last 14 days vs the season: Heating up = Overall 0.3+ goals a game better than its season, Cooling off = 0.3+ worse, else Steady.', 'tr')}</th>"
    if sched:
        heads += ("".join(f"<th class='num fm-sd{' g1' if j == 0 else ''}'>{tip(h, ex, 'tr')}</th>" for j, (_, h, ex) in enumerate(sched))
                  + f"<th class='num fm-sm g1'>{tip('Faced', 'Last 14 days: D = the defenses faced, O = the scoring teams faced. Good / Avg / Bad; tap a cell for the opponents.', 'tr')}</th>")
    t = x.dropna(subset=["trend"]).sort_values("trend", ascending=False)
    name = lambda r: f"{e(TEAMS.get(r.team, r.team))} ({r.trend:+.2f})"
    up, down = t[t.trend >= TREND_EDGE].head(3), t[t.trend <= -TREND_EDGE].iloc[::-1].head(3)
    notes = ([f"<li><b>Heating up most</b>: {', '.join(name(r) for r in up.itertuples())}.</li>"] if len(up) else []) \
        + ([f"<li><b>Cooling off most</b>: {', '.join(name(r) for r in down.itertuples())}.</li>"] if len(down) else []) \
        + ["<li class='muted'>Trend = the last 14 days vs the season (Last 7 is only about 3 games, mostly noise). "
           "Each cell shows its games (gp).</li>"]
    return (f"<div class='fm-win' data-win='trend' hidden><div class='fm-now'><h4 class='fm-h'>Right now (trend)</h4>"
            f"<ul class='notes fm-notes'>{''.join(notes)}</ul></div>"
            f"<table class='gt rk-t fm-t fm-tr' data-sort='2'><thead><tr class='rk-g'><th class='rk-x'></th><th></th>"
            f"<th class='g1' colspan='{len(FORM_WINDOWS)}'>Overall: goals a game vs what the model expected</th><th class='g1'></th>"
            + ("<th class='fm-sd g1' colspan='2'>who they played, last 14 days</th><th class='fm-sm g1'>last 14</th>" if sched else "") + "</tr>"
            f"<tr><th class='num rk-x'>#</th><th>Team</th>{heads}</tr></thead><tbody>{rows}</tbody></table></div>")


def form_view():
    """Team rankings 'Form' view: over / under performance vs the model and vs xG for the season and the last 30 /
    14 / 7 days (data/team_form.csv, written by each model run). Context only, not in the projection."""
    f = form_frame()
    if f is None:
        return ""

    cls = form_cls
    sched = FORM_SCHED if "opp_d" in f else ()

    def chip(c, v, short=False):  # colour by Tough / Average / Easy; words say good / bad defenses or scoring teams
        lv = sched_level(c, v)
        long, brief = SCHED_WORDS.get((c, lv), ("Average", "Avg"))
        return f"<span class='fm-chip fm-{lv.lower()}'>{brief if short else long}</span>"

    def sched_cell(r, c):  # desktop: Tough / Average / Easy; the top-10 / bottom-5 counts and each opponent on hover / tap
        g1 = " g1" if c == "opp_d" else ""
        v = getattr(r, c)
        if pd.isna(v):
            return f"<td class='num muted fm-sd{g1}' data-k='99'>–</td>"
        hard = -v if c == "opp_d" else v
        return f"<td class='num fm-sd{g1}' data-k='{-hard:.4f}'>{tip(chip(c, v), sched_tip(r, c), 'tr')}</td>"

    def sched_phone(r):  # phones: both in one stacked cell (D over O), sorted by the defenses faced
        if not sched:
            return ""
        if pd.isna(r.opp_d):
            return "<td class='num muted fm-sm g1' data-k='99'>–</td>"
        d = tip("<span class='fm-sl'>D</span>" + chip("opp_d", r.opp_d, True), sched_tip(r, "opp_d"), "tr")
        o = tip("<span class='fm-sl'>O</span>" + chip("opp_o", r.opp_o, True), sched_tip(r, "opp_o"), "tr")
        return f"<td class='num fm-sm g1' data-k='{r.opp_d:.4f}'>{d}<br>{o}</td>"
    season = f[f.window == "season"].sort_values("net", ascending=False).reset_index(drop=True)
    season_rk = {t: i + 1 for i, t in enumerate(season.team)}
    season = season.set_index("team")

    def delta(v, digits=2):  # change vs the season (last 30 / 14 / 7); ▲ = better for the team
        if v is None or pd.isna(v):
            return ""
        if round(abs(v), digits) == 0:
            return "<span class='fm-d'>=</span>"
        return f"<span class='fm-d {'fm-up' if v > 0 else 'fm-dn'}' title='vs the team’s season number'>{'▲' if v > 0 else '▼'}{abs(v):.{digits}f}</span>"
    tables, same = [], {}
    for win, label in FORM_WINDOWS:
        x = f[f.window == win].sort_values("net", ascending=False).reset_index(drop=True)
        vs = win != "season" and not x.set_index("team").gp.equals(season.gp.reindex(x.team))  # same games as the season = no change to show
        same[win] = win != "season" and not vs

        def d(r, c):  # the change vs the season, under the number
            return delta(getattr(r, c) - season[c].get(r.team, np.nan)) if vs else ""

        def drk(r, i):
            return delta(season_rk[r.team] - (i + 1), 0) if vs and r.team in season_rk else ""
        g1 = ("net", "finishing")  # first column of 'vs the model' / 'luck check': a divider line before it
        rows = "".join(
            f"<tr class='rk-row'><td class='num rk-x' data-k='{i + 1}'>{i + 1}{drk(r, i)}</td><td class='tm' data-k='{e(r.team)}'>{logo(r.team, 26)}<b>{e(r.team)}</b>"
            + (f"<span class='fm-rkm'>#{i + 1} {drk(r, i)}</span>" if vs else "") + "</td>"
            + "".join(f"<td class='num{' g1' if c in g1 else ''} {cls(getattr(r, c))}' data-k='{-getattr(r, c):.4f}'>{'<b>' if c == 'net' else ''}{getattr(r, c):+.2f}{'</b>' if c == 'net' else ''}{d(r, c)}</td>"
                      for c, _, _ in FORM_COLS)
            + "".join(sched_cell(r, c) for c, _, _ in sched) + sched_phone(r)
            + f"<td class='num muted fm-gp' data-k='{-r.gp}'>{r.gp}</td></tr>"
            for i, r in enumerate(x.itertuples()))
        short = {"Scoring": "Score", "Defense": "Def", "Shooting luck": "Shoot luck"}  # phones: narrower headers (no sideways scrolling at 375 px)
        hlabel = lambda h: f"<span class='fm-long'>{h}</span><span class='fm-short'>{short[h]}</span>" if h in short else h
        heads = "".join(f"<th class='num{' fm-sd' if j >= len(FORM_COLS) else ''}{' g1' if c in g1 or j == len(FORM_COLS) else ''}'>{tip(hlabel(h), ex, 'tr' if j > 2 else '')}</th>"
                        for j, (c, h, ex) in enumerate(FORM_COLS + sched))
        heads += (f"<th class='num fm-sm g1'>{tip('Faced', 'How tough the schedule was in this window: D = the defenses faced, O = the scoring teams faced. Good / Avg / Bad; tap a cell for the opponents.', 'tr')}</th>"
                  if sched else "")
        groups = ("<tr class='rk-g'><th class='rk-x'></th><th></th><th class='g1' colspan='3'>vs what the model expected</th><th class='g1' colspan='2'>luck (usually fades)</th>"
                  + ("<th class='fm-sd g1' colspan='2'>schedule faced</th><th class='fm-sm g1'>schedule</th>" if sched else "")
                  + "<th class='fm-gp'></th></tr>")
        tables.append(f"<div class='fm-win' data-win='{win}'{'' if win == 'season' else ' hidden'}><div class='fm-now'>{form_notes(x, label, f)}</div>"
                      f"<table class='gt rk-t fm-t' data-sort='2'><thead>{groups}<tr>"
                      f"<th class='num rk-x'>#</th><th>Team</th>{heads}<th class='num fm-gp'>{tip('GP', 'Games in this window.', 'tr')}</th></tr></thead><tbody>{rows}</tbody></table></div>")
    tables.append(form_trend(f, cls, sched, sched_cell, sched_phone))
    sub = "<div class='fm-switch'>" + "".join(
        f"<button type='button' data-win='{w}'{' class=on' if w == 'season' else ''}>{lbl}{' <span class=fm-same>= season</span>' if same.get(w) else ''}</button>"
        for w, lbl in FORM_WINDOWS + (("trend", "Trend: all windows"),)) + "</div>"
    key = ("<p class='fm-key'>Every number = <b>goals per game</b> better (+) or worse (−) than the model expected. "
           "<span class='fm-sw fm-swg'>green</span> = better, <span class='fm-sw fm-swr'>red</span> = worse, darker = bigger, "
           "no colour = about as expected. In Last 30 / 14 / 7 the small ▲ / ▼ under a number = the change from that team's season number.</p>")
    cols = "".join(f"<li><b>{h}</b>: {ex}</li>" for _, h, ex in FORM_COLS + sched)
    cols += ("<li><b>▲ / ▼</b> (Last 30 / 14 / 7): under each number, how much better (▲) or worse (▼) it is than the team's "
             "season number; under # (under the team on phones), how many spots the team moved up (▲) or down (▼) from its season "
             "rank. = means no change. A window marked '= season' has the same games as the season so far.</li>")
    return (f"<div class='rk' data-kind='form' hidden><h3>Form: over / under performing</h3>{sub}{key}{''.join(tables)}"
            "<details class='mu-why rk-how'><summary>How to read this</summary>"
            "<p class='fm-gl'><b>vs what the model expected</b> = Overall, Scoring, Defense: how the team did against the model's own projection. "
            "<b>luck</b> = Shooting luck, Goalie luck: goals vs expected goals, the part that usually doesn't last. "
            "<b>Trend</b> = Overall in every window side by side; Heating up / Cooling off compares the last 14 days with the season. "
            "<b>schedule faced</b> = how tough its opponents were.</p>"
            f"<h4 class='fm-h'>What the columns mean</h4><ul class='notes fm-notes'>{cols}<li>Every number is per game; + (green) = good for "
            "that team, − (red) = bad. Click a column to sort by it.</li></ul>"
            "<h4 class='fm-h'>How to read it</h4><ul class='notes fm-notes'>"
            "<li><b>Context only, not in the projection.</b> Tested on 2021-26 (research/studies/recent_form.py): a team scoring above or "
            "below the model does not keep doing it in the next games (mostly luck), and xG-based form carries over only ~7%, so the model "
            "keeps using season-long ratings.</li>"
            "<li><b>Shooting luck and Goalie luck say why.</b> A team far above expectations mostly because of Goalie luck (or Shooting luck) is riding hot "
            "goaltending (or shooting), which usually cools off.</li>"
            "<li><b>Small windows are noisy.</b> Over 7 days a team plays about 3 games, so Last 7 is mostly noise; Last 30 and the season "
            "mean more.</li></ul></details></div>")


def backtest():
    def roi(v):
        return "<td class='num'>–</td>" if v is None else f"<td class='num {'pos' if v > 0 else 'neg'}'>{pct(v)}</td>"
    rows = "".join(f"<tr><td>{s}</td><td class='num'>{'–' if ob is None else ob}</td>{roi(oroi)}<td class='num'>{cb}</td>{roi(croi)}</tr>"
                   for s, ob, oroi, cb, croi in BACKTEST)
    return f"""<div class='scroll'><table><thead><tr><th>Season</th><th>{tip('Bets at open', 'Flagged overs if bet at the opening line (the first number books post).', 'down')}</th>
      <th>{tip('ROI at open', 'Profit per unit risked betting at the opening line.', 'down')}</th>
      <th>{tip('Bets at close', 'Flagged overs if bet at the closing line (right before puck drop). Counts differ because lines move into or out of 6/6.5.', 'down')}</th>
      <th>{tip('ROI at close', 'Profit per unit risked betting at the closing line.', 'down tr')}</th></tr></thead>
      <tbody>{rows}<tr class='total'><td>{tip('2022–26', 'The headline: seasons where the model started from a full season of history. 2021-22 (half of all 2021-26 bets) was flagged against a cutoff from 2020-21, the cold-start season.', 'down')}</td>
      <td class='num'>{BACKTEST_HEADLINE[0]}</td>{roi(BACKTEST_HEADLINE[1])}<td class='num'>{BACKTEST_HEADLINE[2]}</td>{roi(BACKTEST_HEADLINE[3])}</tr>
      <tr class='total sub-total'><td>2021–26</td><td class='num'>{BACKTEST_TOTAL[0]}</td>{roi(BACKTEST_TOTAL[1])}
      <td class='num'>{BACKTEST_TOTAL[2]}</td>{roi(BACKTEST_TOTAL[3])}</tr></tbody></table></div>
      <ul class='notes'>
        <li><b>2022–26 is the headline.</b> In 2021-22 (about half of all 2021-26 bets: {BACKTEST[0][2]:+.1f}% open, {BACKTEST[0][4]:+.1f}% close) the model had just
            started (2020-21 had no history), so its cutoff is the least like today's. 2022-26 is higher partly because it
            leaves that season out; its opening-line number is thin (no 2022-23 opening lines, few 2023-24 flags).</li>
        <li><b>Open</b> = betting the first line books post; <b>close</b> = the final line before puck drop. Counts differ
            because lines move into or out of 6 / 6.5 during the day.</li>
        <li>55–56% wins; uncertainty about ±3–4% ROI, so the past edge is small and not proven. Line shopping added about
            <b>+2.2 pts</b> on the same picks. Goalie ratings are calibrated to match how goalies actually play.</li>
        <li><b>Injuries in the flag.</b> The table above is the rule without injuries. Live, the injury adjustment is in
            each team's projection before the cutoff test; with injuries from who actually dressed (the best case: live
            only knows the projected lineup) the live rule went 817 bets <b>+3.5%</b> at the close and 562 +3.7% at the open
            in 2021-26, within noise of the table as it was then (848 / +3.0%, 585 / +2.8%: the model before Dec 9 2026's
            5-on-5 change; research/studies/flag_injuries.py, Nov 10 2026).</li>
        <li><b>Settings chosen with these results.</b> Most research studies judged ideas on accuracy and on these same
            seasons' units, and a few were kept or rejected partly on units, which makes the table somewhat optimistic.
            New studies are judged on accuracy first, with units shown with error bars.</li>
        <li><b>Fitted on these same seasons</b>, so the backtest is somewhat optimistic: the SLAM / 1U rule (chosen on 2021-26)
            and its tier cutoffs (2024-26), team speed (2022-26), back-to-back factors (2022-24), the 'other goals' amount
            (2021-26 average) and the late-season elimination factor (2021-26). 2023-24 had very few flags, so its ROI is
            mostly noise.</li>
        <li>No 2022-23 opening lines in the data. With pre-2020 data the same rule was about break-even (2016–21).</li>
      </ul>"""


SCRIPT = """<script>
(function(){  // Team over records: click a header (not Team) to sort, highest first; click again to flip
  document.querySelectorAll('table.tor-t').forEach(function(t){
    var ths = t.tHead.rows[0].cells, body = t.tBodies[0];
    function sort(i, rev){
      var rows = Array.prototype.slice.call(body.querySelectorAll('tr.tor-row'));
      var last = ths.length - 1;  // ties: broken by the last column (Avg goals; vs close in the SLAM + 1U table), then the order on load
      rows.forEach(function(r, k){ if (r.dataset.o === undefined) r.dataset.o = k; });
      rows.sort(function(a, b){
        var k = function(r, j){ return parseFloat(r.cells[j].dataset.k); };
        var c = (k(b, i) - k(a, i)) || (k(b, last) - k(a, last));
        return (rev ? -c : c) || (a.dataset.o - b.dataset.o);
      });
      rows.forEach(function(r){ body.appendChild(r); });
      Array.prototype.forEach.call(ths, function(h, j){ h.classList.toggle('sorted', j === i); h.classList.toggle('rev', j === i && rev); });
      t.dataset.sort = i; t.dataset.rev = rev ? '1' : '';
    }
    Array.prototype.forEach.call(ths, function(h, i){
      if (i === 0) return;  // Team name: not sortable
      h.classList.add('sortable');
      h.addEventListener('click', function(){ sort(i, String(t.dataset.sort) === String(i) && !t.dataset.rev); });
    });
    var start = +t.dataset.sort;
    Array.prototype.forEach.call(ths, function(h, j){ h.classList.toggle('sorted', j === start); });
  });
})();
(function(){  // Team rankings: click a column header (not Team) to sort by it (best first), click again to reverse
  document.querySelectorAll('table.rk-t').forEach(function(t){
    var ths = t.tHead.rows[t.tHead.rows.length - 1].cells;  // the column names (a group-label row may sit above them)
    function sort(i, rev){
      var body = t.tBodies[0], rows = Array.prototype.slice.call(body.querySelectorAll('tr.rk-row'));
      rows.sort(function(a, b){
        var x = a.cells[i].dataset.k, y = b.cells[i].dataset.k, nx = parseFloat(x), ny = parseFloat(y);
        var c = (isNaN(nx) || isNaN(ny)) ? x.localeCompare(y) : nx - ny;
        return rev ? -c : c;
      });
      rows.forEach(function(r, k){
        var p = body.querySelector('tr.rk-detail[data-team="' + r.dataset.team + '"]');
        r.classList.toggle('alt', k % 2 === 1); body.appendChild(r); if (p) body.appendChild(p);
      });
      if (t.classList.contains('ov-t')) {  // Overview: # = rank in the sorted column (ties share a rank; # itself = Offense)
        var c = i === 0 ? 2 : i, asc = rev ? rows.slice().reverse() : rows, last = null, rk = 0;
        asc.forEach(function(r, k){
          var cell = r.cells[c];
          if (cell.classList.contains('muted')) { r.cells[0].textContent = '–'; return; }
          if (cell.dataset.k !== last) { rk = k + 1; last = cell.dataset.k; }
          r.cells[0].textContent = rk;
        });
      }
      Array.prototype.forEach.call(ths, function(h, j){ h.classList.toggle('sorted', j === i); h.classList.toggle('rev', j === i && rev); });
      t.dataset.sort = i; t.dataset.rev = rev ? '1' : '';
    }
    Array.prototype.forEach.call(ths, function(h, i){
      if (i === 1) return;  // Team name: not sortable
      h.classList.add('sortable');
      h.addEventListener('click', function(){ sort(i, String(t.dataset.sort) === String(i) && !t.dataset.rev); });
    });
    t.tBodies[0].addEventListener('click', function(e){  // click a team's row: open / close its game-by-game panel
      var r = e.target.closest('tr.rk-row'); if (!r) return;
      var p = t.tBodies[0].querySelector('tr.rk-detail[data-team="' + r.dataset.team + '"]'); if (!p) return;
      var g = p.querySelector('.rk-games');  // the team's game-by-game panel, written once per page, copied in on first open
      if (g && !g.childNodes.length) {
        var tp = document.getElementById('rkg-' + r.dataset.team);
        if (!tp || !tp.content.childNodes.length) tp = document.getElementById('rkg-none');
        if (tp) g.appendChild(tp.content.cloneNode(true));
      }
      p.hidden = !p.hidden; r.classList.toggle('open', !p.hidden);
    });
    sort(2, false);  // always start sorted by Total
    window.addEventListener('pageshow', function(e){ if (e.persisted) sort(2, false); });  // also when restored from the back/forward cache
  });
})();
(function(){  // Team rankings: Overview / Offense / Defense / Form switch (remembers the choice in the address, e.g. #defense)
  var sw = document.querySelector('.rk-switch'); if (!sw) return;
  function show(k){
    document.querySelectorAll('.rk[data-kind]').forEach(function(t){ t.hidden = t.dataset.kind !== k; });
    sw.querySelectorAll('button').forEach(function(b){ b.classList.toggle('on', b.dataset.show === k); b.setAttribute('aria-selected', b.dataset.show === k); });
  }
  sw.addEventListener('click', function(e){ var b = e.target.closest('button'); if (!b) return; show(b.dataset.show); history.replaceState(null, '', '#' + b.dataset.show); });
  var k = location.hash.slice(1);
  show(['offense', 'defense', 'form'].indexOf(k) >= 0 && document.querySelector('.rk[data-kind="' + k + '"]') ? k : 'overview');
})();
(function(){  // Form view: Season / Last 30 / 14 / 7 days
  var sw = document.querySelector('.fm-switch'); if (!sw) return;
  sw.addEventListener('click', function(e){
    var b = e.target.closest('button'); if (!b) return;
    document.querySelectorAll('.fm-win').forEach(function(t){ t.hidden = t.dataset.win !== b.dataset.win; });
    sw.querySelectorAll('button').forEach(function(x){ x.classList.toggle('on', x === b); });
  });
})();
// one floating explanation box, placed next to the hovered/tapped label (fixed, so tables can't clip it)
const box = document.createElement("div"); box.id = "tipbox"; document.body.appendChild(box);
document.addEventListener("mouseover", show); document.addEventListener("focusin", show);
document.addEventListener("mouseout", hide); document.addEventListener("focusout", hide);
window.addEventListener("scroll", () => box.classList.remove("on"), {passive: true});
function show(ev) {
  const t = ev.target.closest && ev.target.closest(".tip"); if (!t) return;
  box.textContent = t.dataset.tip; box.classList.add("on");
  const r = t.getBoundingClientRect(), b = box.getBoundingClientRect();
  const left = Math.max(8, Math.min(r.left + r.width / 2 - b.width / 2, window.innerWidth - b.width - 8));
  const top = r.top - b.height - 8 >= 8 ? r.top - b.height - 8 : r.bottom + 8;
  box.style.left = left + "px"; box.style.top = top + "px";
}
function hide(ev) {
  const t = ev.target.closest && ev.target.closest(".tip");
  if (t && !(ev.relatedTarget && t.contains(ev.relatedTarget))) box.classList.remove("on");
}
document.querySelectorAll(".runstale").forEach(function (m) {
  // hourly runs 11:17 AM-10:17 PM Eastern: quiet for 2.5 h in that window = stopped; overnight (12:01 AM, then 11:17 AM) 12 h
  const h = (Date.now() - Date.parse(m.dataset.at)) / 3.6e6;
  const et = new Date().toLocaleString("en-US", {timeZone: "America/New_York", hour: "numeric", minute: "numeric", hour12: false}).split(":");
  const mins = (+et[0] % 24) * 60 + (+et[1]);
  const limit = (mins >= 11 * 60 + 45 && mins <= 23 * 60 + 30) ? 2.5 : 12;
  if (h > limit) { m.textContent = "No model run for " + (h < 10 ? h.toFixed(1) : Math.floor(h)) + " hours: check GitHub Actions"; m.hidden = false; }
});
</script>
"""

CSS = """
:root{--bg:#f3f5f8;--card:#fff;--ink:#0f1a2a;--muted:#5f6b7a;--line:#dfe4ea;--ice:#e8eef5;
  --accent:#1f6feb;--accent-soft:#c9dbf7;--gold:#c99700;--gold-soft:#fff4cc;--red:#c8102e;--pos:#1a7f37;--neg:#c62828;--cal-a:#1f6feb;--cal-b:#c99700}
@media (prefers-color-scheme:dark){:root{--bg:#0b1119;--card:#131c27;--ink:#e8edf3;--muted:#93a1b2;--line:#233040;--ice:#18222f;
  --accent:#58a6ff;--accent-soft:#1d3554;--gold:#e3b341;--gold-soft:#2b2410;--red:#ff5a6e;--pos:#3fb950;--neg:#f85149;--cal-a:#4493f8;--cal-b:#bb8009;color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1360px;margin:0 auto;padding:0 16px 64px}
/* hero: night ice - a rink seen from above (red center line, blue lines, faceoff circle) with faint skate scratches
   and a cold glow from below; the lines are soft so the title stands out; the edges and bottom fade into the dark page colour (--bg #0b1119), so it has no hard box edges */
.hero{position:relative;overflow:hidden;margin:0 -16px;padding:34px 24px 30px;color:#fff;
  background:linear-gradient(90deg,#0b1119,rgba(11,17,25,0) 7%,rgba(11,17,25,0) 93%,#0b1119),
    linear-gradient(180deg,rgba(11,17,25,0) 55%,#0b1119),
    repeating-linear-gradient(115deg,rgba(255,255,255,.03) 0 1px,transparent 1px 9px),
    repeating-linear-gradient(25deg,rgba(255,255,255,.02) 0 1px,transparent 1px 13px),
    radial-gradient(ellipse at 50% 140%,rgba(147,197,253,.10),transparent 55%),
    linear-gradient(90deg,transparent calc(50% - 2px),rgba(200,16,46,.55) calc(50% - 2px),rgba(200,16,46,.55) calc(50% + 2px),transparent calc(50% + 2px)),
    linear-gradient(90deg,transparent 30%,rgba(59,130,246,.45) 30%,rgba(59,130,246,.45) calc(30% + 6px),transparent calc(30% + 6px),
      transparent calc(70% - 6px),rgba(59,130,246,.45) calc(70% - 6px),rgba(59,130,246,.45) 70%,transparent 70%),
    radial-gradient(circle at 50% 50%,transparent 58px,rgba(59,130,246,.45) 59px,rgba(59,130,246,.45) 61px,transparent 62px),
    linear-gradient(180deg,#1d4573,#13304f 40%,#0d1a2b 75%,#0b1119)}
.hero:has(>.lastrun){display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:8px 16px}
.lastrun{position:relative;margin:-20px -6px 0 auto;text-align:right;font-size:11px;line-height:1.35;color:#c9d6e6;z-index:2}
.lastrun b{display:block;font-size:13px;color:#fff;font-weight:700}
.lrgrp+.lrgrp{margin-top:7px}.runsub{display:block;font-size:11px;color:#9fb3c8}
.runok,.runbad{display:inline-block;margin-left:6px;font-size:12px;line-height:18px;width:18px;height:18px;border-radius:50%;text-align:center;cursor:help}
.runok{background:#1f9d55;color:#fff}.runmsg{display:block;margin-top:4px;font-size:11.5px;font-weight:700;color:#fbbf24}.runmsg[hidden]{display:none}.runtodo{color:#93c5fd}.runbad{background:#d97706;color:#fff}.lastrun .tip{border-bottom-color:rgba(255,255,255,.45)}
@media (max-width:600px){.lastrun{flex-basis:100%;text-align:left;margin:8px 0 0}}
.why-text .tt{display:block;margin:3px 0;padding-left:10px;border-left:3px solid var(--line)}
.ai-note{margin:2px 0 6px;color:var(--ink);font-size:13.5px;line-height:1.55}.gt .why-text .ai-note{color:var(--ink)}
.nv{padding:0 4px;border-radius:4px;font-weight:700;color:var(--ink);white-space:nowrap}
.nv.t-great{background:rgba(22,163,74,.50)}.nv.t-good{background:rgba(22,163,74,.22)}.nv.t-mid{background:rgba(234,179,8,.28)}
.nv.t-bad{background:rgba(220,38,38,.22)}.nv.t-trash{background:rgba(220,38,38,.50)}
.nv.hot{background:rgba(249,115,22,.42)}.nv.cold{background:rgba(59,130,246,.42)}.nv.even{background:color-mix(in srgb,var(--muted) 22%,transparent)}
.form-strip{font-size:12px;color:var(--muted);margin:2px 0 5px}.form-strip b{color:var(--ink)}.form-strip .sep{opacity:.45;margin:0 6px}
.mcards{display:none}
.rk-tag{margin-left:6px;font-size:10px;font-weight:700;color:var(--muted);white-space:nowrap}.mu{margin:4px 0 10px;overflow-x:auto}.mu-box{display:inline-block;border:3px solid color-mix(in srgb,var(--muted) 60%,transparent);border-radius:10px;overflow:hidden;background:var(--card)}details.mu-why{margin:0 0 8px}details.mu-why>summary{cursor:pointer;font-weight:700;font-size:12.5px;color:var(--accent)}table.mu-t{border-collapse:separate;border-spacing:0;width:auto;font-size:12px;font-variant-numeric:tabular-nums;background:var(--card)}table.mu-t th,table.mu-t td,.gt tr.whyrow table.mu-t th,.gt tr.whyrow table.mu-t td{padding:5px 12px!important;text-align:center!important;white-space:nowrap;border:none!important;border-radius:0!important;height:auto!important;vertical-align:middle!important;line-height:1.25!important;box-shadow:inset -1px 0 0 var(--line),inset 0 -1px 0 var(--line)}table.mu-t tbody tr:last-child td{box-shadow:inset -1px 0 0 var(--line)}table.mu-t tr>*:last-child{box-shadow:inset 0 -1px 0 var(--line)}table.mu-t tbody tr:last-child td:last-child{box-shadow:none}table.mu-t th{font-size:10px;color:var(--muted);font-weight:800;text-transform:uppercase;letter-spacing:.05em;background:var(--ice)}table.mu-t tr.mu-sec th{color:var(--ink);font-size:10.5px}.gt tr.whyrow table.mu-t .mu-g,table.mu-t .mu-g{box-shadow:inset 8px 0 0 var(--muted),inset -1px 0 0 var(--line),inset 0 -1px 0 var(--line);padding-left:20px!important}.gt table.mu-t tbody tr:last-child td.mu-g,table.mu-t tbody tr:last-child td.mu-g{box-shadow:inset 8px 0 0 var(--muted),inset -1px 0 0 var(--line)}table.mu-t .mu-tm,.gt tr.whyrow table.mu-t .mu-tm{text-align:left!important;min-width:64px}table.mu-t td.mu-tm b{font-size:13.5px;vertical-align:middle}table.mu-t td.mu-tm img,table.mu-t td.mu-tm picture{vertical-align:middle;margin-right:6px}table.mu-t td.mu-v{min-width:62px;line-height:1.15}table.mu-t td.mu-v b{display:block;font-size:13.5px}.mu-rk{display:block;font-size:9.5px;font-weight:600;opacity:.75}table.mu-t td.mu-p b{font-size:14px}table.kp-t td.kp-n,.gt tr.whyrow table.kp-t td.kp-n{text-align:left!important;font-weight:600}.kp-note{margin:4px 0 8px;max-width:760px}.lu-flag .tip{display:inline-block;font-size:10.5px;font-weight:800;padding:2px 7px;border-radius:999px;background:#eab308;color:#111;border:none}.lu-line{margin:0 0 8px;padding:6px 10px;border-left:4px solid #eab308;background:color-mix(in srgb,#eab308 14%,transparent);border-radius:6px;color:var(--ink);font-size:12.5px}.kp-was{display:block;margin-top:3px;font-size:9.5px;font-weight:700;opacity:.9}td.kp-chg{box-shadow:inset 0 0 0 2px #eab308!important}.mu-phone{overflow:visible}.mu-phone .mu-box{display:block;margin:0 0 8px}.mu-phone table.mu-t{width:100%}.mu-phone table.mu-t th,.mu-phone table.mu-t td{padding:5px 6px!important}.mu-phone table.kp-t td.kp-n{white-space:normal;font-size:12px}.mu-phone table.kp-t .mu-g,.gt tr.whyrow .mu-phone table.kp-t .mu-g,.mu-phone table.kp-t tbody tr:last-child td.mu-g{box-shadow:inset -1px 0 0 var(--line),inset 0 -1px 0 var(--line);padding-left:10px!important}.mu-phone .kp-st{font-size:10px;padding:2px 6px}table.kp-t tr.kp-team td{text-align:left!important;background:var(--ice);font-size:12.5px}table.kp-t tr.kp-team img,table.kp-t tr.kp-team picture{vertical-align:middle;margin-right:6px}.kp-pos{font-size:9.5px;font-weight:700;opacity:.75}td.kp-gone{text-decoration:line-through}.kp-st{font-size:10.5px;font-weight:800;padding:2px 7px;border-radius:999px;white-space:nowrap}.kp-in{opacity:.85}.kp-out{background:#dc2626;color:#fff;box-shadow:0 0 0 1.5px #fff}.kp-q{background:#eab308;color:#111;box-shadow:0 0 0 1.5px #fff}table.kp-t tr.kp-first>*{box-shadow:inset 0 3px 0 color-mix(in srgb,var(--muted) 60%,transparent),inset -1px 0 0 var(--line),inset 0 -1px 0 var(--line)}table.kp-t tr.kp-first>.mu-g{box-shadow:inset 0 3px 0 color-mix(in srgb,var(--muted) 60%,transparent),inset 8px 0 0 var(--muted),inset 0 -1px 0 var(--line)}.rk-sm{display:block;font-size:9.5px;font-weight:600;opacity:.75;line-height:1.05}.tg-ranks{font-size:12.5px;margin:0 0 4px}@media (min-width:1280px){.mu-pair{display:grid;grid-template-columns:minmax(0,max-content) minmax(max-content,1fr);column-gap:24px;align-items:start}.mu-m .mu-box{display:block}.mu-m table.mu-t{width:100%}.mu-pair .kp-also,.mu-pair .kp-note{width:0;min-width:100%}.gt tr.whyrow .mu-pair table.kp-t td.kp-n{white-space:normal}}
.b2b-sq{display:inline-block;width:9px;height:9px;background:#dc2626;border-radius:2px;margin-right:5px;vertical-align:middle}
table.tor-t tr.t-great td{background:rgba(22,163,74,.50)}table.tor-t tr.t-good td{background:rgba(22,163,74,.22)}table.tor-t tr.t-mid td{background:rgba(234,179,8,.28)}table.tor-t tr.t-bad td{background:rgba(220,38,38,.22)}table.tor-t tr.t-trash td{background:rgba(220,38,38,.50)}table.tor-t td.pos,table.tor-t td.neg{color:var(--ink)}.acc-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:18px;margin-top:16px}.acc-grid h3{margin:0 0 6px;font-size:15px}@media (min-width:761px){.acc-grid.g3{grid-template-columns:repeat(3,minmax(0,1fr))}.acc-grid.g3 table.tor-t td,.acc-grid.g3 table.tor-t th{padding-left:5px;padding-right:5px}}table.acc-t{width:100%}table.acc-t td,table.acc-t th{padding:6px 8px}
.rk-switch{display:inline-flex;gap:4px;padding:4px;margin:0 0 14px;background:var(--ice);border:1px solid var(--line);border-radius:999px}
.rk-switch button{font:inherit;font-size:14px;font-weight:800;padding:7px 22px;border:0;border-radius:999px;background:transparent;color:var(--muted);cursor:pointer}
.fm-switch{display:flex;flex-wrap:wrap;gap:4px;margin:0 0 10px}.fm-switch button{font:inherit;font-size:12.5px;font-weight:700;padding:5px 12px;border:1px solid var(--line);border-radius:999px;background:transparent;color:var(--muted);cursor:pointer}.fm-switch button.on{background:var(--card);color:var(--ink);border-color:var(--muted)}.fm-note{max-width:820px}.fm-h{margin:14px 0 4px;font-size:13.5px}.fm-notes{max-width:820px;margin-top:4px}@media (max-width:760px){table.fm-t td.tm img,table.fm-t td.tm picture{display:none}table.fm-t th,table.fm-t td{padding:5px 3px!important;font-size:11.5px}table.fm-t th{white-space:normal;font-size:9px;letter-spacing:0}table.fm-t .fm-p,table.fm-t .fm-gp,table.fm-t .fm-sd{display:none}table.fm-t th,table.fm-t td{padding:5px 2px!important}table.fm-t td.fm-sm,table.fm-t th.fm-sm{display:table-cell;line-height:1.25}table.fm-t th .fm-long{display:none}table.fm-t th .fm-short{display:inline}}table.fm-t .fm-sm,table.fm-t .fm-short{display:none}.fm-sl{color:var(--muted);font-size:9px;margin-right:3px}.fm-d{display:block;font-size:10px;font-weight:600;opacity:.8;line-height:1.2;white-space:nowrap}.fm-rkm{display:none}@media (max-width:760px){.fm-d{font-size:8.5px}.fm-rkm{display:block;font-size:8.5px;color:var(--muted);white-space:nowrap}.fm-rkm .fm-d{display:inline}}.mv{list-style:none;margin:4px 0 4px;padding:0;font-size:12.5px;max-width:820px}.mv li{padding:4px 0;border-bottom:1px solid var(--line)}.mv li b{font-variant-numeric:tabular-nums}.mv-d{font-weight:800;margin:0 6px}.mv-up{color:#15803d}.mv-dn{color:#b91c1c}.mv-why{display:block;color:var(--muted);font-size:12px;margin-top:1px}.mvc{display:block;width:100%;max-width:520px;height:auto;margin:6px 0 0;overflow:visible}.mvc text{font-size:10.5px;fill:var(--muted);font-variant-numeric:tabular-nums}.mvc-g{stroke:var(--line);stroke-width:1}.mvc-l{fill:none;stroke:var(--muted);stroke-width:2;stroke-linejoin:round}.mvc circle{stroke:var(--card);stroke-width:2}.mvc circle.mvc-hit{fill:transparent;stroke:none}.mvc .tip{cursor:pointer;outline:none}.mvc .tip:focus circle:not(.mvc-hit),.mvc .tip:hover circle:not(.mvc-hit){r:6}.mvc-up circle{fill:#15803d}.mvc-dn circle{fill:#b91c1c}.mvc-0 circle{fill:#9ca3af}.mvc-n{margin:2px 0 4px}.kp-also{margin:8px 0 2px;font-size:13px;line-height:1.5}.fm-key{margin:0 0 8px;font-size:12.5px;color:var(--muted);max-width:900px}.fm-sw{display:inline-block;padding:0 6px;border-radius:4px;color:var(--ink)}.fm-swg{background:rgba(22,163,74,.5)}.fm-swr{background:rgba(220,38,38,.5)}
.fm-g{display:block;font-size:9.5px;font-weight:600;opacity:.65}.fm-trend{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11.5px;font-weight:800;white-space:nowrap}
.fm-hot{background:rgba(22,163,74,.5);color:var(--ink)}.fm-cold{background:rgba(220,38,38,.5);color:var(--ink)}.fm-steady{color:var(--muted);border:1px solid var(--line)}
table.fm-t td .fm-short{display:none}@media (max-width:760px){table.fm-t td .fm-long{display:none}table.fm-t td .fm-short{display:inline}.fm-g{font-size:8px}table.fm-tr th{font-size:9px}}
.fm-chip{display:inline-block;padding:1px 7px;border-radius:999px;font-size:11px;font-weight:700;line-height:1.5}.fm-tough{background:#6d28d9;color:#fff}.fm-average{background:transparent;color:var(--muted);border:1px solid var(--line)}.fm-easy{background:rgba(14,165,233,.30);color:var(--ink)}@media (max-width:760px){.fm-chip{padding:0 3px;font-size:9px;letter-spacing:-.1px}.fm-sl{margin-right:1px}}
.rk-switch button.on{background:var(--card);color:var(--ink);box-shadow:0 1px 3px rgba(0,0,0,.25)}
.rk[hidden]{display:none!important}
table.rk-t th.sortable{cursor:pointer;user-select:none}table.tor-t th.sortable{cursor:pointer;user-select:none}table.tor-t th.sorted{color:var(--ink)}table.tor-t th.sorted::after{content:" ▼";font-size:9px}table.tor-t th.sorted.rev::after{content:" ▲"}table.rk-t th.sorted{color:var(--ink)}
table.rk-t th.sorted::after{content:" ▲";font-size:9px}table.rk-t th.sorted.rev::after{content:" ▼"}
.rk-wrap{display:flex;flex-wrap:wrap;gap:16px}.rk-stack{flex-direction:column}.rk-stack .rk{flex:0 0 auto;width:100%;max-width:100%}.rk{flex:1 1 360px;min-width:0;overflow-x:auto}.rk h3{margin:0 0 8px;font-size:15px}
table.gt.rk-t{table-layout:auto;font-size:13px}table.gt.rk-t td.tm b{font-size:16px;letter-spacing:.01em}table.gt.rk-t td.tm img{margin-right:8px;vertical-align:middle}table.gt.rk-t td,table.gt.rk-t th{padding:4px 8px;white-space:nowrap;overflow:visible;text-overflow:clip}
@media (max-width:760px){table.gt.rk-t{font-size:11.5px}table.gt.rk-t td,table.gt.rk-t th{padding:4px 3px}table.gt.rk-t td.tm b{font-size:14px}table.gt.rk-t td.tm picture,table.gt.rk-t td.tm img{width:24px!important;height:24px!important}table.gt.rk-t .small{font-size:9.5px}}
table.rk-t tbody tr.rk-row.alt td:not([class*=t-]){background:color-mix(in srgb,var(--ice) 50%,transparent)}
table.rk-t tr.rk-row{cursor:pointer}table.rk-t tr.rk-row:hover td.tm b{text-decoration:underline}
.rk-caret{display:inline-block;width:14px;margin-right:2px;color:var(--muted);font-size:15px;line-height:1;text-align:center;transition:transform .15s}tr.rk-row.open .rk-caret{transform:rotate(90deg)}
table.rk-t tr.rk-detail>td{padding:6px 10px 12px;background:var(--ice);white-space:normal}
.tg-sum{margin:2px 0 6px;font-size:13px}.tg .scroll{overflow-x:auto}
table.tg-t{border-collapse:collapse;font-size:12.5px;width:auto}table.tg-t th,table.tg-t td{padding:3px 10px;white-space:nowrap;border-bottom:1px solid var(--line)}
table.tg-t th{font-size:11px;color:var(--muted);font-weight:700;text-align:left}table.tg-t th.num,table.tg-t td.num{text-align:right}
table.tg-t td.tm img,table.tg-t td.tm picture{vertical-align:middle;margin:0 4px}
@media (max-width:760px){table.tg-t{font-size:11px}table.tg-t th,table.tg-t td{padding:3px 5px}}
@media (max-width:520px){.scroll table th,.scroll table td{padding:5px 3px;font-size:11px}.scroll table th .tip{white-space:normal}.scroll table th{white-space:normal;font-size:9.5px;letter-spacing:.02em;vertical-align:bottom}.scroll td.matchup picture,.scroll td.matchup img{display:none}.scroll table td{white-space:normal}.d-long{display:none}.d-short{display:inline!important}}
.rk-mstats{display:none}.tg-res-m{display:none}@media (max-width:760px){table.rk-t .rk-x,table.tg-t .tg-x{display:none}table.tg-t th,table.tg-t td{padding:4px 3px!important;font-size:11px}table.tg-t th{white-space:normal;font-size:9px;letter-spacing:0}table.tg-t td.tm img,table.tg-t td.tm picture{display:none}.tg-res-m{display:block;margin-top:2px}table.tg-t td{white-space:normal}table.tg-t .callpill{font-size:9.5px;padding:1px 5px}tr.rk-detail>td{padding-left:4px!important;padding-right:4px!important}.rk-mstats{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;margin:4px 0 10px}.rk-ms{display:flex;align-items:baseline;gap:6px;padding:5px 8px;border-radius:6px;background:var(--ice);font-size:12px}.rk-ms span:first-child{flex:1;color:var(--ink);font-weight:600}.rk-ms .small{opacity:.8}.rk-ms.t-great{background:rgba(22,163,74,.50)}.rk-ms.t-good{background:rgba(22,163,74,.22)}.rk-ms.t-mid{background:rgba(234,179,8,.28)}.rk-ms.t-bad{background:rgba(220,38,38,.22)}.rk-ms.t-trash{background:rgba(220,38,38,.50)}}
@media (max-width:380px){.scroll table th,.scroll table td{padding:4px 2px}.scroll table td{font-size:10.5px}.scroll table th{font-size:8.5px;letter-spacing:0}}
@media (max-width:760px){.gtable,.legend.tbl-only{display:none}.mcards{display:grid;gap:12px;grid-template-columns:minmax(0,1fr)}.mc{min-width:0}}
@media (max-width:760px){.scroll table.rc-t,.scroll table.rc-t tbody,.scroll table.rc-t tr,.scroll table.rc-t td{display:block;width:auto}.scroll table.rc-t thead{display:none}.scroll table.rc-t tr{padding:8px 0;border-bottom:1px solid var(--line)}.scroll table.rc-t td{border:0;padding:3px 2px;white-space:normal;font-size:13px}.scroll table.rc-t td.num{display:flex;justify-content:space-between;align-items:baseline;gap:12px;text-align:right}.scroll table.rc-t td.num::before{content:attr(data-l);color:var(--muted);font-size:12px;text-align:left;flex:none}}
.mc{background:var(--card);border:2px solid color-mix(in srgb,var(--muted) 45%,transparent);border-radius:12px;padding:12px 12px 8px}
.mc.flagged{border-color:var(--gold)}
.mc-top{display:flex;align-items:center;justify-content:space-between;gap:8px}.mc-top .gtime{font-size:15px}
.mc-status{margin:6px 0 4px;font-size:13px;line-height:1.35}
.mc-team{display:grid;grid-template-columns:auto auto 1fr auto auto;align-items:center;gap:6px;padding:6px 0;border-top:1px solid var(--line)}
.mc-team b{font-size:19px}.mc-team .b2b{justify-self:start}
.mc-score{font-size:18px;font-weight:800;grid-column:4}.mc-proj{grid-column:5;font-weight:700;font-variant-numeric:tabular-nums}
.mc-proj.hot{color:var(--accent)}.mc-gl{grid-column:1/-1;font-size:12.5px;color:var(--muted)}
.mc-sum{font-size:13px;padding:6px 0;border-top:1px solid var(--line)}.mc-sum .big-total{font-size:18px}
table.gt.mc-bd{table-layout:auto;font-size:11px;margin:2px 0 6px}table.gt.mc-bd td,table.gt.mc-bd th{padding:4px 2px;overflow:visible;text-overflow:clip;white-space:nowrap}
table.gt.mc-bd th{font-size:9.5px}table.gt.mc-bd td:first-child{font-weight:700;padding-right:4px}
.mc-why summary{cursor:pointer;font-size:13px;color:var(--muted);padding:4px 0}.mc-why .why-text{font-size:13px;line-height:1.45}
.hero h1{margin:0;font-size:clamp(28px,5vw,44px);letter-spacing:-.02em;position:relative}.hero h1 .brand{height:1.9em;width:auto;vertical-align:-.6em;margin:-.2em .25em -.2em -.1em}
.hero p{margin:6px 0 0;color:#c9d6e6;position:relative}
.hero .stats{display:flex;gap:12px;flex-wrap:wrap;margin-top:18px;position:relative}
.hero .stat{background:rgba(255,255,255,.1);backdrop-filter:blur(4px);border:1px solid rgba(255,255,255,.18);border-radius:10px;padding:8px 14px}
.hero .stat b{font-size:22px;display:block}.hero .stat span{font-size:12px;color:#c9d6e6;text-transform:uppercase;letter-spacing:.05em}
section{margin-top:28px}
h2{margin:0 0 4px;font-size:21px;letter-spacing:-.01em}
.sub{margin:0 0 14px;color:var(--muted)}.muted{color:var(--muted)}
.rule{background:var(--card);border:1px solid var(--line);border-left:5px solid var(--gold);border-radius:10px;padding:12px 16px}
.retro{border-left:4px solid var(--muted);padding:8px 14px;border-radius:8px;background:var(--ice);margin:0 0 12px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:14px}
.card{position:relative;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 14px 12px;
  display:flex;flex-direction:column}
.card.flagged{border:2px solid var(--gold);background:linear-gradient(180deg,var(--gold-soft),var(--card) 55%)}
.flagbar{margin:-14px -14px 8px;padding:6px 14px;min-height:29px;border-radius:12px 12px 0 0;background:var(--gold);color:#1a1200;font-size:12px;font-weight:800;letter-spacing:.05em}
.flagbar.empty{background:transparent;padding:0;min-height:0;margin-bottom:0}
.team{display:flex;align-items:center;gap:10px;padding:6px 0;min-height:78px}
.team+.team{border-top:1px dashed var(--line)}
.logo{display:inline-block;flex:none}.logo img{width:100%;height:100%;display:block}
.tname{flex:1;min-width:0}.full{font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.goalie{font-size:12px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bar{position:relative;height:6px;border-radius:3px;background:var(--ice);margin-top:5px}
.bar .fill{height:100%;border-radius:3px;background:var(--accent-soft)}.bar .fill.hot{background:var(--accent)}
.bar .cut{position:absolute;top:-3px;width:2px;height:12px;background:var(--ink);opacity:.55;border-radius:1px}
.pg{text-align:right;min-width:62px}.pg b{font-size:20px;font-variant-numeric:tabular-nums}
.hot-tag{display:block;font-size:10px;font-weight:800;color:var(--accent);letter-spacing:.06em}
.score{font-size:28px;font-weight:800;min-width:40px;text-align:right;font-variant-numeric:tabular-nums;line-height:1.1}
.score small{display:block;font-size:11px;font-weight:600;color:var(--muted);white-space:nowrap}
.meta{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px 12px;align-items:start;margin-top:10px;padding-top:10px;border-top:1px solid var(--line)}
.meta .kv b{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.meta .kv.wide{grid-column:span 2}
.kv{display:flex;flex-direction:column;min-width:0}.kv>span{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);white-space:nowrap}
.kv b{font-variant-numeric:tabular-nums}.kv small{color:var(--muted);font-weight:500}
.big-total{font-size:22px;font-weight:800;line-height:1}
.pill{display:inline-block;font-size:12px;font-weight:800;padding:3px 10px;border-radius:999px;background:var(--ice);letter-spacing:.03em}
.pill.over{background:var(--pos);color:#fff}.pill.under{background:var(--neg);color:#fff}.muted-pill{color:var(--muted)}
.res.W{color:var(--pos)}.res.L{color:var(--neg)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:16px}@media (min-width:760px){.tiles.t4{grid-template-columns:repeat(4,minmax(0,1fr))}}
.tile{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px}
.tile .label{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}
.num-big{font-size:28px;font-weight:800;font-variant-numeric:tabular-nums}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);font-weight:700}
.num{text-align:right;font-variant-numeric:tabular-nums}tr.total td{font-weight:800}tr.sub-total td{font-weight:500}
.pos{color:var(--pos)}.neg{color:var(--neg)}td.matchup{display:flex;align-items:center;gap:4px}.d-short{display:none}
table th.fm-sd,table td.fm-sd{text-align:center}
/* rankings: group labels above the column names, a divider before each group, the Overview's stacked cells, Form's 'Right now' box */
table.rk-t tr.rk-g th{font-size:9.5px;font-weight:800;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);text-align:center;padding:7px 5px 3px;border-bottom:1px solid var(--line)}
table.rk-t .g1{border-left:2px solid var(--line)}
table.ov-t td.ov,table.ov-t th.num:not(.rk-x){text-align:center}table.ov-t td.ov{line-height:1.2}table.ov-t td.ov b{display:block;font-size:15px}table.ov-t td.ov .ov-s{display:block;font-size:10.5px;opacity:.75;white-space:nowrap}
table.ov-t td.ov .ov-c{display:inline-flex;align-items:center;gap:2px;margin:0 3px;white-space:nowrap}
table.ov-t tr.rk-row{cursor:default}table.ov-t tr.rk-row:hover td.tm b{text-decoration:none}
@media (max-width:760px){.rk-switch{display:flex;width:100%;box-sizing:border-box}.rk-switch button{flex:1 1 0;padding:7px 4px;font-size:13px}
  table.rk-t .g1{border-left:0}table.rk-t tr.rk-g th{white-space:normal;letter-spacing:.02em;font-size:8.5px;padding:4px 2px 2px;line-height:1.15}
  table.ov-t td.tm img,table.ov-t td.tm picture{display:none}table.ov-t td.ov .ov-c{display:flex;margin:1px 0}table.ov-t td.ov b{font-size:13px}table.ov-t td.ov .ov-s{font-size:9px}}
.fm-now{background:var(--ice);border:1px solid var(--line);border-radius:10px;padding:4px 14px 8px;margin:0 0 12px}.fm-now .fm-h{margin:6px 0 2px}
.fm-now .fm-notes{max-width:none;columns:2 360px;column-gap:28px;margin:0}.fm-now .fm-notes li{break-inside:avoid}
.fm-same{font-weight:600;opacity:.65}.fm-gl{max-width:820px;margin:6px 0 0;font-size:13px}details.rk-how{margin-top:12px}
ul.notes{margin:12px 0 0;padding-left:20px;color:var(--muted)}
table.rec-t{width:100%}@media (min-width:521px){table.rec-t:not(.type-t){table-layout:fixed}table.rec-t:not(.type-t) th:nth-child(1){width:13%}table.rec-t:not(.type-t) th:nth-child(2){width:21%}table.rec-t:not(.type-t) th:nth-child(3){width:20%}table.rec-t:not(.type-t) th:nth-child(4){width:16%}table.rec-t:not(.type-t) th:nth-child(5),table.rec-t:not(.type-t) th:nth-child(6),table.rec-t:not(.type-t) th:nth-child(7){width:10%}}table.rec-t th.c,table.rec-t td.c{text-align:center}table.rec-t th.r,table.rec-t td.r{text-align:right}.scroll table.rec-t td{font-variant-numeric:tabular-nums;white-space:nowrap}.scroll table.rec-t td.rc-call{white-space:normal}.rc-px{color:var(--muted);margin-left:6px;font-size:.92em}@media (max-width:520px){table.rec-t td.rc-ln b,table.rec-t td.rc-ln .rc-px{display:block;margin:0}.scroll table.rec-t td.rc-call{min-width:44px}}
.rec-h{margin:22px 0 10px;font-size:16px}.rec-h:first-child{margin-top:4px}.rec-sub{margin:-4px 0 10px}details.tracked{margin-top:12px}details.tracked summary{cursor:pointer;font-weight:600;padding:6px 0}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin:12px 0 0}
dl div{background:var(--ice);border-radius:10px;padding:10px 12px}dt{font-weight:800}dd{margin:2px 0 0;color:var(--muted)}
footer{margin-top:32px;font-size:13px;color:var(--muted)}a{color:var(--accent)}
.small{font-size:12px}
.gb{display:inline-block;font-size:10px;font-weight:800;letter-spacing:.03em;padding:1px 6px;border-radius:999px;margin-left:4px;vertical-align:1px}
.gb.ok{background:rgba(26,127,55,.15);color:var(--pos)}.gb.likely{background:rgba(201,151,0,.18);color:var(--gold)}
.gb.proj{background:var(--ice);color:var(--muted)}.gb.conflict{background:rgba(220,38,38,.18);color:var(--neg)}.gb.chg{background:var(--neg);color:#fff}.gb.g-strong{background:#b91c1c;color:#fff}.gb.g-good{background:rgba(220,38,38,.22);color:var(--ink)}.gb.g-mid{background:rgba(234,179,8,.28);color:var(--ink)}.gb.g-ok{background:rgba(22,163,74,.22);color:var(--ink)}.gb.g-trash{background:#15803d;color:#fff}
.goalie{white-space:normal;min-height:34px}
.injuries{min-height:16px;font-size:11px;line-height:1.35;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.inj.out{color:var(--neg);font-weight:700}.inj.dtd{color:var(--muted)}
.b2b{display:inline-block;font-size:10px;font-weight:800;padding:1px 6px;border-radius:4px;background:var(--red);color:#fff;
  margin-left:4px;vertical-align:2px;letter-spacing:.04em}
.why{margin-top:auto;padding-top:10px;border-top:1px solid var(--line)}
.meta+.why{margin-top:auto}.card .meta{margin-bottom:10px}
.why-h{font-size:11px;font-weight:800;text-transform:uppercase;letter-spacing:.05em;color:var(--accent)}
.card.flagged .why-h{color:var(--gold)}
.why table{font-size:12px;margin-top:4px}.why th,.why td{padding:4px 3px}.why th{font-size:10px}
.why td:first-child{white-space:nowrap}
.why td:first-child .logo{vertical-align:-4px;margin-right:2px}
.small-hero{padding:24px 24px 20px}.small-hero h1{font-size:clamp(22px,4vw,32px)}
.tabs{display:flex;gap:6px;margin:14px 0 4px;border-bottom:2px solid var(--line)}
.tab{padding:8px 16px;font-weight:700;font-size:14px;color:var(--muted);text-decoration:none;border-radius:8px 8px 0 0;margin-bottom:-2px;border:2px solid transparent}
.tab:hover{color:var(--ink)}@media (max-width:760px){.tabs{gap:0}.tab{padding:7px 6px;font-size:12.5px;text-align:center;line-height:1.2}}.tab.on{color:var(--ink);background:var(--card);border-color:var(--line);border-bottom-color:var(--card)}
.daynav{display:flex;justify-content:space-between;align-items:center;margin:16px 0 0;font-weight:700}
.legend{margin:8px 0 0}
/* table layout: two rows per game, sized to fit a desktop screen */
.gtable{background:var(--card);border:4px solid color-mix(in srgb,var(--muted) 60%,transparent);border-radius:12px;overflow-x:auto}
table.gt{font-size:12.5px;border-collapse:separate;border-spacing:0;width:100%;table-layout:fixed}
.gt td,.gt th{overflow:hidden;text-overflow:ellipsis}
.gt thead tr:not(.sec) th{white-space:normal;line-height:1.25;vertical-align:bottom}
.gt td[rowspan]{white-space:normal}.gt td[rowspan].nowrap,.gt td[rowspan].tot{white-space:nowrap}
.gt td.tot{padding-left:3px;padding-right:3px}.gt td.linecell{white-space:normal;overflow:visible;text-overflow:clip;text-align:center}
.gt td.pickcell{line-height:1.15;padding-top:2px;padding-bottom:2px}.gt td.pickcell .small{font-size:10.5px}.gt td.pickcell .flagpill{margin-bottom:1px}
.gt td.tm{white-space:nowrap}.gt td.stm{white-space:normal;line-height:1.1}.gt td.stm b{font-size:18px;letter-spacing:.01em;vertical-align:middle}.gt td.stm .rk-tag{font-size:11px;display:inline-block}.gt td.tm .b2b{margin-left:4px}.gt td.tm img,.gt td.tm picture{margin-right:5px}
.gt tbody.game tr.away td:not([rowspan]),.gt tbody.game tr.home td:not([rowspan]){height:34px;vertical-align:middle}
.gt th.num,.gt td.num{text-align:right}.gt th:not(.num),.gt td:not(.num){text-align:left}
.gt td,.gt th{vertical-align:middle}.gt thead tr:not(.sec) th{vertical-align:bottom}
.gt td.num,.gt td[rowspan]{font-variant-numeric:tabular-nums}
.gt th.projh{padding-right:15px}   /* lines the Proj header up with the numbers (room for the HIGH dot) */
.gt th{background:var(--card);padding:8px 5px;border-bottom:2px solid var(--line);font-size:10px;white-space:nowrap}
.gt td{padding:4px 5px;border-bottom:none;vertical-align:middle;white-space:nowrap}
/* each game is its own block: strong border between games */
.gt tbody.game tr.away td{border-top:4px solid color-mix(in srgb,var(--muted) 60%,transparent)}
.gt thead + tbody.game tr.away td{border-top:none}
.gt tbody.game tr.away td:not([rowspan]){padding-top:8px}.gt tbody.game tr.home td:not([rowspan]){padding-bottom:8px}
.gt tbody.alt td{background:color-mix(in srgb,var(--ice) 45%,transparent)}
.gt tbody.flagged td{background:var(--gold-soft)}
.gt tbody.flagged tr.away td:first-child,.gt tbody.flagged tr.home td:first-child{box-shadow:inset 4px 0 0 var(--gold)}
.gt td.tm,.gt thead tr:not(.sec) th:first-child{padding-left:10px}.gt td.tm img,.gt td.tm picture{vertical-align:middle;margin-right:6px}
.gt tbody td.t-great,table.mu-t td.t-great,.tier-key .t-great{background:rgba(22,163,74,.50)}.gt tbody td.t-good,table.mu-t td.t-good,.tier-key .t-good{background:rgba(22,163,74,.22)}
.gt tbody td.t-bad,table.mu-t td.t-bad,.tier-key .t-bad{background:rgba(220,38,38,.22)}.gt tbody td.t-trash,table.mu-t td.t-trash,.tier-key .t-trash{background:rgba(220,38,38,.50)}
.tier-key{display:flex;gap:6px;flex-wrap:wrap;align-items:center;font-size:12px;color:var(--muted);margin:6px 0}
.tier-key span{padding:1px 8px;border-radius:4px;color:var(--ink)}
.gt tbody td.t-mid,table.mu-t td.t-mid,.tier-key .t-mid{background:rgba(234,179,8,.28)}
.gt td.proj{font-weight:800;font-size:13px}.gt td.proj.hot{color:var(--accent)}
.hot-dot{display:inline-block;width:10px;text-align:right;color:var(--accent);font-size:9px;vertical-align:2px}.hot-dot.off{visibility:hidden}
/* every column gets its own border; sections get a stronger one */
.gt th,.gt td{border-left:3px solid var(--line)}
.gt tr > :first-child{border-left:none}
.gt tbody.game tr.home td:not([rowspan]){border-top:3px solid var(--line)}
.gt tr.srcrow td{border-left:none;border-top:1px dashed color-mix(in srgb,var(--line) 70%,transparent)}
.gt td.gcol,.gt th.gcol,.gt td.bcol,.gt th.bcol{border-left:4px solid color-mix(in srgb,var(--muted) 60%,transparent)}
.gt tr.sec th{border-left:none}.gt tr.sec th.gcol,.gt tr.sec th.bcol{border-left:4px solid color-mix(in srgb,var(--muted) 60%,transparent)}
.gt thead tr:not(.sec) th{border-bottom:4px solid color-mix(in srgb,var(--muted) 60%,transparent)}
.gt td[rowspan],.gt td[rowspan].num,.gt th.ctr{text-align:center}
.gt tr.sec th{font-size:10.5px;font-weight:800;letter-spacing:.08em;color:var(--ink);text-align:left;padding:7px 8px 5px;
  border-bottom:1px solid var(--line);background:color-mix(in srgb,var(--ice) 60%,var(--card))}
.gt tr.sec th:first-child{border-top-left-radius:12px}.gt tr.sec th:last-child{border-top-right-radius:12px}
.gt td[rowspan]{vertical-align:middle;font-weight:600}.gt td.p7{font-weight:800;font-size:clamp(12.5px,1.4vw,21px)}   /* P(7+) fills its box: 21px on a full-width page, never under 12.5px (fits down to the 760px phone switch) */
.gt td.big-total{font-size:18px;font-weight:800}
.gt td.tot .big-total{display:inline-block;width:2.1ch;text-align:right;font-size:18px;margin-right:6px;vertical-align:-2px}
.gt .score-cell{font-size:15px;font-weight:800}
.gt td.gl{white-space:normal}.gt .gc{white-space:normal;line-height:1.5}.gt .gc .gb{margin-left:2px;white-space:nowrap}
.gt td.outs{white-space:normal;padding-top:5px;padding-bottom:5px}
.gt .pill{font-size:11px;padding:2px 7px}
.was{font-size:9.5px;color:var(--muted);white-space:nowrap}.was .tip{border-bottom-style:dotted}
.gtime{font-size:13px;font-weight:800;color:var(--ink);white-space:nowrap}
.callpill{display:inline-block;font-size:10px;font-weight:800;padding:1px 8px;border-radius:999px;margin-bottom:2px;letter-spacing:.04em}
.callpill.c-slam{background:var(--gold);color:#1a1200}.callpill.c-1u{border:1.5px solid var(--gold);color:var(--ink)}
.callpill.c-pass{border:1px dashed var(--gold);color:var(--muted);font-weight:700}
.cal-sec{margin-top:18px}.cal-sec h3{margin:0 0 6px}.cal-legend{display:flex;gap:16px;font-size:12.5px;color:var(--muted);margin-bottom:4px}.cal-key{display:inline-flex;align-items:center;gap:6px}.cal-wrap{max-width:560px;flex:0 1 560px;min-width:0}.cal-row{display:flex;flex-wrap:wrap;gap:12px 24px;align-items:center}.cal-note{flex:1 1 260px;max-width:420px;font-size:13.5px;color:var(--muted);line-height:1.5}.cal-note b{color:var(--ink)}.cal-note p{margin:6px 0}.cal-note ul{margin:6px 0;padding-left:18px}svg.cal{width:100%;height:auto;display:block}
svg.cal .cal-grid{stroke:var(--line);stroke-width:1}svg.cal .cal-diag{stroke:var(--muted);stroke-width:1;stroke-dasharray:4 4}svg.cal .cal-ax{fill:var(--muted);font-size:11px}svg.cal .cal-lbl{fill:var(--ink);font-size:11.5px;font-weight:700}
svg.cal .cal-line{fill:none;stroke-width:2;opacity:.55}.cal-line.cal-a{stroke:var(--cal-a)}.cal-line.cal-b{stroke:var(--cal-b)}circle.cal-a,rect.cal-a{fill:var(--cal-a);stroke:var(--card);stroke-width:2}circle.cal-b,rect.cal-b{fill:var(--cal-b);stroke:var(--card);stroke-width:2}.cal-key svg circle,.cal-key svg rect{stroke:none}svg.cal .cal-hit{fill:transparent;stroke:none}svg.cal .cal-pt{cursor:default;outline:none}svg.cal .cal-pt:hover circle:not(.cal-hit),svg.cal .cal-pt:hover rect,svg.cal .cal-pt:focus circle:not(.cal-hit){stroke:var(--ink)}
.near{font-size:9.5px;font-weight:700;color:var(--gold);white-space:nowrap}.near .tip{border-bottom-style:dotted}
.callpill.c-avoid{border:1px solid var(--line);color:var(--muted);font-weight:700}.callpill .tip{border-bottom:none}
.flagpill{display:inline-block;background:var(--gold);color:#1a1200;font-size:10px;font-weight:800;padding:1px 7px;border-radius:999px;margin-bottom:2px}
.gt tr.srcrow td{padding:0 8px 6px 38px;white-space:nowrap}
.gt tr.whyrow td{white-space:normal;padding:7px 14px 9px;text-align:left!important}
.gt .why-text{font-size:12.5px;line-height:1.5;color:var(--muted);max-width:none}.gt .why-text b{color:var(--ink)}.gt tr.srcrow .lineup-src{margin-top:1px;font-size:10.5px}
.lineup-src{margin-top:6px;font-size:11px;color:var(--muted);line-height:1.35}
.tip{position:relative;cursor:help;border-bottom:1px dotted currentColor;outline:none}
#tipbox{position:fixed;left:0;top:0;max-width:260px;white-space:pre-line;font-size:12px;font-weight:500;line-height:1.4;
  text-align:left;color:#f2f5f9;background:#0f1a2a;border:1px solid rgba(255,255,255,.18);padding:7px 10px;border-radius:8px;
  box-shadow:0 8px 22px rgba(0,0,0,.3);opacity:0;visibility:hidden;transition:opacity .12s;z-index:100;pointer-events:none}
#tipbox.on{opacity:1;visibility:visible}
.tip.injwrap{display:block;border-bottom:none}.tip.injwrap .injuries{text-decoration:underline dotted;text-underline-offset:2px}
.gb .tip,.b2b .tip,.flagbar .tip,.hot-tag .tip{border-bottom-color:rgba(127,127,127,.6)}
ul.archive{list-style:none;margin:0;padding:0}ul.archive li{padding:8px 0;border-bottom:1px solid var(--line)}
ul.archive li:last-child{border-bottom:none}
/* light mode: solid fills and darker text for contrast (audit m6); dark mode keeps the translucent look */
@media (prefers-color-scheme:dark){.mv-up{color:#4ade80}.mv-dn{color:#f87171}.mvc-up circle{fill:#4ade80}.mvc-dn circle{fill:#f87171}.mvc-0 circle{fill:#6b7280}.fm-tough{background:rgba(124,58,237,.45)}.gb.g-strong{background:rgba(220,38,38,.50)}.gb.g-trash{background:rgba(22,163,74,.50)}}
"""


def tabs(active, has_rankings):
    """Tab bar between the dashboard, tomorrow's preview, the team rankings page and yesterday's results."""
    if not has_rankings:
        return ""
    t = [("dash", "index.html", "Dashboard"), ("prev", "preview.html", "Tomorrow preview"), ("rank", "rankings.html", "Team rankings"), ("yest", "yesterday.html", "Yesterday's results")]
    return ("<nav class='tabs'>" + "".join(f"<a href='{u}' class='tab{' on' if k == active else ''}'>{n}</a>" for k, u, n in t)
            + "</nav>")


# site logo (crossed sticks, O/U plate, puck); the same file is the browser-tab icon
BRAND = "<img class='brand' src='favicon.svg' alt='' width='100' height='106'>"


def shell(title, body, root=""):
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(title)}</title>
<link rel="icon" type="image/svg+xml" href="{root}favicon.svg">
<link rel="icon" type="image/png" sizes="32x32" href="{root}favicon-32.png">
<link rel="apple-touch-icon" href="{root}apple-touch-icon.png"><style>{CSS}</style></head>
<body><div class="wrap">{body}
{SCRIPT}
<footer>Paper trading only, not betting advice · Team logos © NHL and its teams ·
<a href="https://github.com/Prezbo8/NHL-total-model">github.com/Prezbo8/NHL-total-model</a><br>
Stats: <a href="https://moneypuck.com">MoneyPuck.com</a> · Schedule, scores &amp; rosters: NHL · Odds: Action Network ·
Goalies &amp; lineups: DailyFaceoff, Rotowire, GoaliePost · Injuries: ESPN, Rotowire</footer>
</div></body></html>"""


def preview(d):
    """Tomorrow's games from data/preview.json (model.py preview, after each run): an early look, never logged."""
    path = paths.data("preview.json")
    if not os.path.exists(path):
        return "<p class='muted'>No preview yet: it is made after each model run.</p>"
    with open(path) as f:
        p = json.load(f)
    day = pd.Timestamp(p["date"])
    if p["date"] <= date.today().isoformat():
        return f"<p class='muted'>No preview for tomorrow yet (the last one was for {day:%A, %B %-d}).</p>"
    if not p["rows"]:
        return f"<p class='muted'>{day:%A, %B %-d}: no regular-season games.</p>"
    g = pd.DataFrame(p["rows"]).reindex(columns=list(dict.fromkeys([*d.columns, *p["rows"][0]])))
    return (f"<p class='sub'>{day:%A, %B %-d} · {day_summary(g)} · made {e(p['made'])}</p>"
            "<p class='retro'><b>Early look:</b> goalies are DailyFaceoff's projections (rarely confirmed a day ahead), lines "
            "may not be posted yet and injuries can change. Nothing here counts toward the paper trading record: these games "
            "are projected again, and logged, on game day.</p>"
            f"{day_view(g)}")


def last_run():
    """'Sat, Oct 3 · 5:17 PM EDT' from the last model run (data/last_run.txt); falls back to the log's latest update."""
    try:
        t = pd.Timestamp(open(paths.data("last_run.txt")).read().strip().rsplit(" ", 1)[0])
        tz = open(paths.data("last_run.txt")).read().strip().rsplit(" ", 1)[1]
    except (OSError, ValueError, IndexError):
        u = paper.read_log().updated_at.dropna()
        if u.empty:
            return ""
        t, tz = pd.Timestamp(u.max()), "ET"
    return f"{t:%a, %b %-d} · {t:%-I:%M %p} {tz}"


def run_status():
    """✓ (every data source worked) or ⚠ (which ones failed) for the latest run, from data/last_run_status.json,
    plus a line naming the failing sources. data-at feeds the browser check for runs that stopped altogether."""
    try:
        st = json.load(open(paths.data("last_run_status.json")))
        at, bad = st["at"], [b for b in st["failed"] if b != "Daily stats"]  # that one shows on the MoneyPuck line
    except (OSError, ValueError, KeyError):
        return ""
    t, z = at.rsplit(" ", 1)
    iso = pd.Timestamp(t).isoformat() + {"EST": "-05:00", "EDT": "-04:00"}.get(z, "")
    stale = f"<span class='runmsg runstale' data-at='{e(iso)}' hidden></span>"
    if not bad:
        return f"<span class='runok' title='{e('Last run succeeded: every data source worked.')}'>✓</span>{stale}"
    return (f"<span class='runbad' title='{e('Last run: still failing after retries: ' + ', '.join(bad))}'>⚠</span>"
            f"<span class='runmsg'>Not working: {e(', '.join(bad))}</span>{stale}")


def stats_status(path=None):
    """The once-a-day MoneyPuck run (data/stats_status.json, src/model.py daily_stats): its time + ✓, the newest game
    in the data, or ⚠ + what failed (also when it hasn't worked for 30 hours, model.STATS_MAX_AGE)."""
    try:
        st = json.load(open(path or paths.data("stats_status.json")))
        t = pd.Timestamp(st["at"]).tz_convert("America/New_York")
    except (OSError, ValueError, KeyError):
        return ""
    posted = pd.Timestamp(st["posted"]).tz_convert("America/New_York") if st.get("posted") else None
    # main line: when MoneyPuck posted the data the model uses; "checked" = the run's own time (Nov 4 2026: a re-check that
    # found nothing new showed as "9:16 AM" and read like that's when the data came in)
    shown = posted or t
    checked = (f" · checked {t:%-I:%M %p}" if t.date() == posted.date() else f" · checked {t:%a %-I:%M %p}") if posted else ""
    games = f"games through {pd.Timestamp(st['latest_game']):%a, %b %-d}" if st.get("latest_game") else ""
    sub = f"<span class='runsub'>{games}{checked}</span>" if games or checked else ""
    hours = (pd.Timestamp.now(tz="America/New_York") - t).total_seconds() / 3600
    bad = st.get("failed") or ([f"no update for {int(hours)} hours"] if hours > 30 else [])
    when = f"{shown:%a, %b %-d} · {shown:%-I:%M %p %Z}"
    if not bad:
        return f"<b>{e(when)}<span class='runok' title='{e('MoneyPuck data is current: the once-a-day run worked.')}'>✓</span></b>{sub}"
    return (f"<b>{e(when)}<span class='runbad' title='{e('Once-a-day MoneyPuck run: ' + ', '.join(bad))}'>⚠</span></b>{sub}"
            f"<span class='runmsg'>Not working: {e(', '.join(bad))}</span>")


CHECK_LABELS = {  # each data check (named as it fails) -> what it means when it passes
    "Goalie starts out of date": "Goalie starts cover every game", "Goalie stats out of date": "Goalie stats cover every game",
    "Skater stats out of date": "Skater stats cover every game", "Team speed out of date": "Every team has last season's speed",
    "Results not settled": "Past games settled", "Actual starters not recorded": "Actual starters recorded",
    "DailyFaceoff goalies incomplete": "DailyFaceoff named the starters", "Rotowire goalies incomplete": "Rotowire named the starters",
    "GoaliePost goalies incomplete": "GoaliePost named the starters",
    "Starting goalie unknown at puck drop": "Every starter known at puck drop", "DailyFaceoff lineups out of date": "DailyFaceoff lineups current",
    "Consensus line off your books": "Consensus line matches your books",
    "Action Network and ESPN lines disagree": "Action Network matches ESPN (DraftKings)",
    "Team rankings": "Team rankings saved", "Team form": "Form view saved", "Game notes form": "Game notes form saved",
    "Key players": "Key players saved", "Projection moves": "Projection moves saved"}


def data_checks(stats_path=None, run_path=None):
    """Header 'Data checks': the data itself checked, not just whether each download worked (Nov 20 - Dec 16 2026 the
    goalie files sat at Nov 19 while every run worked). ✓ when every check of the once-a-day run (model.stale_inputs) and
    of the latest hourly run (selfcheck + the dashboard extras) passed; its tooltip lists each one. The once-a-day checks
    count as failing once that run is 30+ hours old (as the MoneyPuck line)."""
    import health
    import selfcheck
    try:
        ms = json.load(open(stats_path or paths.data("stats_status.json")))
        hs = json.load(open(run_path or paths.data("last_run_status.json")))
        m_at = pd.Timestamp(ms["at"]).tz_convert("America/New_York")
        h_at = pd.Timestamp(hs["at"].rsplit(" ", 1)[0])
    except (OSError, ValueError, KeyError):
        return ""
    old = (pd.Timestamp.now(tz="America/New_York") - m_at).total_seconds() / 3600 > 30
    groups = (("Once-a-day run", m_at, set(ms.get("failed") or []), "Data freshness check", selfcheck.MORNING, old),
              ("Hourly run", h_at, set(hs.get("failed") or []), "Self-check", selfcheck.NAMES + selfcheck.LINES, False))
    lines, bad, n = [], 0, 0
    for title, at, failed, crash, names, stale in groups:
        why = " — not run for 30+ hours" if stale else " — the check itself failed" if crash in failed else ""
        lines.append(f"\n{title}, {at:%a %-I:%M %p}{why}:")
        for name in names + ([] if title.startswith("Once") else list(health.SIDE)):
            ok = name not in failed and not stale and not (crash in failed and name in names)
            lines.append(f"{'✓' if ok else '✗'} {CHECK_LABELS.get(name, name)}")
            bad, n = bad + (not ok), n + 1
    head = (f"All {n} passing<span class='runok'>✓</span>" if not bad
            else f"{bad} of {n} failing<span class='runbad'>⚠</span>")
    text = ("Checks the data itself, not only that each download worked: every input must cover the games played, "
            "every source the teams that played, and tonight's lines must agree with your books and with ESPN. "
            "A failing check shows ⚠ here and opens an alert after 2 runs.\n" + "\n".join(lines))
    return f"<div class='lrgrp'>{tip('Data checks', text, 'tr down')}<b>{head}</b></div>"


DONE = paths.data("checkpoints_done.txt")  # one key per line (e.g. pace-100) hides that reminder once it's done


def checkpoints(d):
    """Reminders for the manual rechecks, shown by 'Last model run' as soon as they're due, until listed in DONE."""
    try:
        done = set(open(DONE).read().split())
    except OSError:
        done = set()
    today = date.today()
    n = len(closing_bets(d))
    due = [("pace-100", n >= 100, f"{n} settled picks: recheck the pace study"),
           ("shrink-2026", date(2027, 5, 1) <= today < date(2027, 10, 1), "Season over: recheck the goalie shrink (150 vs 200)"),
           ("hd-2027", split_model.season_of(today) >= 2027 and today.month >= 10,
            "New season: revisit the goalie high-danger study (MoneyPuck's new definition)")]
    return "".join(f"<span class='runmsg runtodo'>{e(msg)}</span>" for key, on, msg in due if on and key not in done)


def build():
    d = paper.read_log()
    lr, mp = last_run(), stats_status()
    stamp = ("<div class='lastrun'>"
             + (f"<div class='lrgrp'>{tip('MoneyPuck data', 'When MoneyPuck posted the data the model uses (team stats, goalie history, skater stats; also in the Supabase daily tables); checked = when the once-a-day run last looked for newer data. It runs from 8:00 AM Eastern and checks every 10 minutes until MoneyPuck has posted last night’s games (by 11:10 AM, before the 11:17 AM run), and again whenever an hourly run sees MoneyPuck has newer data. A model run starts right after it brings in new data. Games through = the newest game in that data.', 'tr down')}{mp}</div>" if mp else "")
             + f"<div class='lrgrp'>{tip('Odds, lineups & projections', 'When the hourly run last re-checked odds, goalies, lineups and injuries, and re-projected every game that had not started. It runs at 12:01 AM, every hour from 11:17 AM to 10:17 PM Eastern, and 15 minutes before each game.', 'tr down')}"
             f"<b>{e(lr)}{run_status()}</b></div>{data_checks()}{checkpoints(d)}</div>") if lr else ""
    rk = rankings(d)
    body = f"""
<header class="hero"><h1>{BRAND}NHL Total Model</h1>{stamp}</header>
{tabs("dash", bool(rk))}

<section><h2>Today's slate</h2>{slate(d)}</section>

<section><h2>Team over records</h2><div class="panel">{team_records(d)}</div></section>

<section><h2>Paper trading record</h2>{record(d)}</section>

{f"<section><h2>SLAM rule check · 75 picks</h2><div class='panel'>{rc}</div></section>" if (rc := rule_check()) else ""}

<section><h2>Projection accuracy</h2><div class="panel">{accuracy(d)}</div></section>

<section><h2>Archive</h2><div class="panel">{archive(d)}</div></section>

<section><h2>Backtest · frozen rule, 2020+ data only</h2><div class="panel">{backtest()}</div></section>

<section><h2>How it works</h2><div class="panel">
<p style="margin:0">Each team's goals are projected separately for <b>5-on-5</b> (expected goals + actual goals for/against per 60; the opposing defense's distance from average counts 1.3×,
and a penalty-heavy matchup's extra power-play minutes come out of its 5-on-5 minutes) and the
<b>power play</b> (PP and PK efficiency × penalties drawn and taken), plus other situations. The opposing <b>starting goalie's</b>
goals saved above expected scales goals allowed, <b>back-to-backs</b> cut the tired team's scoring ~8% (opponent +6.5%), and
<b>team skating speed</b> nudges fast teams up (+2% per step) and their opponents down (−1.7%). From about March, a team already
<b>eliminated</b> from the playoffs allows ~4% more goals (and scores 1% fewer).
Data from the 2020-21 season onward only (MoneyPuck, NHL API, DailyFaceoff, Action Network). Runs on GitHub Actions: MoneyPuck stats once a day (8:00–11:10 AM ET, as soon as MoneyPuck posts last night’s games), with a model run right after new data comes in; odds, goalies, lineups and projections at 12:01 AM, every hour from 11:17 AM to 10:17 PM ET, and 15 minutes before each game.</p>
<dl>
<div><dt>Projected goals bar</dt><dd>Each team's projected goals on a 0–4.5 scale. The tick marks the high-scoring cutoff; a solid bar means past it.</dd></div>
<div><dt>P(7+)</dt><dd>Model's chance of 7+ total goals, from the projected total and how evenly matched the teams are (close games get more overtime, shootout and empty-net goals): wins an over 6.5 and an over 6 (exactly 6 pushes an over 6). NHL average ≈ 45%.</dd></div>
<div><dt>OVER FLAG</dt><dd>Both teams past the cutoff and the line is 6 or 6.5. These are the picks that count in the record.</dd></div>
<div><dt>Goalie badges</dt><dd>✓ Confirmed / Likely / Projected starter, from DailyFaceoff, Rotowire and GoaliePost combined, refreshed every hourly run. "Changed" = different from the starter the projection used.</dd></div>
<div><dt>B2B</dt><dd>Team played yesterday: its projected scoring is cut ~8% and its opponent's raised ~6.5%.</dd></div>
<div><dt>Injuries &amp; lineups</dt><dd>ESPN's injury list plus DailyFaceoff's projected lineups checked against the official NHL roster. Players who are out, on IR, suspended, or missing from tonight's lineup (scratch) are replaced by a replacement-level skater. The other way round, a player back from missing games or new in a trade this season gets back the part of him the team's rating (which adds up the whole season) hasn't seen yet, and one traded away is taken out of his old team (better-than-replacement players only). GF = change to his team's scoring, GA = change to goals against (shown for whichever is bigger; hover for both). Day-to-day players are shown but not adjusted.</dd></div>
<div><dt>Breakdown</dt><dd>Each team's goals = (5-on-5 + power play + other situations) × opposing-goalie × back-to-back × team speed × injury adjustments (× elimination, March–April). A + goalie number means the opposing goalie has been below average.</dd></div>
<div><dt>Team speed (Spd)</dt><dd>How often a team's skaters hit 20+ mph (NHL EDGE), last season vs the league. Fast teams score a little more and allow a little less, so it shifts team projections but barely changes totals.</dd></div>
</dl></div></section>"""
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write(shell("NHL Total Model", body))
    with open(os.path.join(os.path.dirname(OUT), "yesterday.html"), "w") as f:
        f.write(shell("NHL Total Model · Yesterday's results",
                      f"<header class='hero'><h1>{BRAND}Yesterday's results</h1>{stamp}</header>{tabs('yest', bool(rk))}"
                      f"<section>{yesterday(d)}</section>"))
    with open(os.path.join(os.path.dirname(OUT), "preview.html"), "w") as f:
        f.write(shell("NHL Total Model · Tomorrow preview",
                      f"<header class='hero'><h1>{BRAND}Tomorrow preview</h1>{stamp}</header>{tabs('prev', bool(rk))}"
                      f"<section><h2>Tomorrow's slate</h2>{preview(d)}</section>"))
    rk_path = os.path.join(os.path.dirname(OUT), "rankings.html")
    if rk:
        with open(rk_path, "w") as f:
            f.write(shell("NHL Total Model · Team rankings",
                          f"<header class='hero'><h1>{BRAND}Team rankings</h1>{stamp}</header>{tabs('rank', True)}"
                          f"<section><div class='panel'>{rk}</div></section>"))
    elif os.path.exists(rk_path):
        os.remove(rk_path)
    days = sorted(d.date.unique())
    os.makedirs(os.path.join(os.path.dirname(OUT), "days"), exist_ok=True)
    for day in days:
        with open(os.path.join(os.path.dirname(OUT), "days", f"{day}.html"), "w") as f:
            f.write(day_page(d, day, days))
    print(f"wrote {OUT} + {len(days)} day pages")


if __name__ == "__main__":
    build()
