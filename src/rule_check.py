"""One-time SLAM rule check, run by the daily job: once the paper log has 75 settled flagged picks, re-run the
backtest for the current call rule (SLAM both teams good/great at 5v5, 1U one team great, else PASS) vs
SLAM = combined 5v5 above 4.20 (no PASS), plus this season's live games, and save it to data/rule_check.json. The dashboard shows that section only once the file exists.
Report only: the call rule doesn't change by itself. Both rules' backtest seasons use cutoffs from the seasons before them only
(fair_cutoffs, Dec 21 2026 audit): the 2024-26 cutoffs on 2021-23 games graded them with information from later seasons.

  python3 src/rule_check.py          # does nothing until 75 settled picks, or if it already ran
  python3 src/rule_check.py --force  # run now regardless (for a manual re-check)
"""
import json
import os
import sys
from datetime import date

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "lib"))
import dashboard
import grade
import paper
import paths

PICKS = 75
ALT_EV_SUM = 4.20
LIVE_SEASONS = (2024, 2025)  # the seasons this season's cutoffs (dashboard.TIERS) and ALT_EV_SUM's share come from
OUT = paths.data("rule_check.json")
RULES = ("current", "combined")


def rule_call(rule, r, flagged, alt=ALT_EV_SUM):
    """SLAM / 1U / PASS / AVOID under either rule. Both share the flag and the both-goalies-strong AVOID;
    the combined rule has no PASS (every other flagged game is SLAM or 1U by combined 5v5 above `alt`)."""
    c = dashboard.call(r, flagged)
    if rule == "current" or c == "AVOID":
        return c
    return "SLAM" if r.away_ev + r.home_ev > alt else "1U"


def fair_cutoffs(p, seasons):
    """{season: ({'ev', 'gadj': quintile cutoffs}, combined-5v5 line)}, each from the TWO SEASONS BEFORE it only (2021-22:
    2020-21), as this season's come from 2024-26 (research/studies/walk_forward_tiers.py). The combined line keeps
    ALT_EV_SUM's share of the live seasons' games: 4.20 = the top X% of 2024-26 games, so each season gets its own top X%."""
    ev_sum = p.home_ev + p.away_ev
    share = float((ev_sum[p.season.isin(LIVE_SEASONS)] > ALT_EV_SUM).mean())
    out = {}
    for s in seasons:
        x = p[p.season.isin([y for y in (s - 2, s - 1) if y >= 2020])]
        tiers = {k: tuple(float(q) for q in np.quantile(np.r_[x[f"home_{k}"], x[f"away_{k}"]], (0.2, 0.4, 0.6, 0.8)))
                 for k in ("ev", "gadj")}
        out[int(s)] = (tiers, float(np.quantile(x.home_ev + x.away_ev, 1 - share)))
    return out


def fair_calls(d, fair):
    """{rule: each flagged game's call} with its season's cutoffs (fair_cutoffs); dashboard.TIERS put back after."""
    live = {k: dashboard.TIERS[k] for k in ("ev", "gadj")}
    calls = {rule: [] for rule in RULES}
    try:
        for r in d.itertuples():
            tiers, alt = fair[r.season]
            dashboard.TIERS.update(tiers)
            for rule in RULES:
                calls[rule].append(rule_call(rule, r, True, alt))
    finally:
        dashboard.TIERS.update(live)
    return {rule: np.array(c) for rule, c in calls.items()}


def settled_picks(d):
    """Settled picks as the paper record counts them (closing information only)."""
    return len(dashboard.closing_bets(d))


def summary(res, prof):
    """{'n', 'w', 'l', 'p', 'over', 'units', 'roi'} for over bets (res: +1 over, -1 under, 0 push)."""
    res, prof = np.asarray(res), np.asarray(prof, float)
    w, l = int((res > 0).sum()), int((res < 0).sum())
    return {"n": len(res), "w": w, "l": l, "p": int((res == 0).sum()), "over": w / (w + l) if w + l else None,
            "units": round(float(prof.sum()), 2), "roi": float(prof.mean()) if len(res) else None}


def backtest():
    """2021-26 seasons with odds files (open + close), split in two halves, for each rule's SLAM and 1U; each season
    graded with cutoffs from the seasons before it (fair_cutoffs). Returns (results, cutoffs by season)."""
    import history as h
    import split_model as sm
    p = sm.walk_split(sm.load_split(), known_starters=False, record_detail=True)
    d = h.flagged(p).merge(h.lines(), on=["gameDate", "home", "away"])
    d = d[(d.season >= 2021) & d.both]
    fair = fair_cutoffs(p, sorted(d.season.unique()))
    by_rule = fair_calls(d, fair)
    out = {}
    for rule in RULES:
        calls = by_rule[rule]
        for c in ("SLAM", "1U", "PASS"):
            x = d[calls == c]
            for when in ("open", "close"):
                b = h.bet_results(x, when)
                out[f"{rule}|{c}|{when}|all"] = summary(b.res, b.prof)
                for half, ss in (("2021-23", (2021, 2022)), ("2023-26", (2023, 2024, 2025))):
                    bb = b[b.season.isin(ss)]
                    out[f"{rule}|{c}|{when}|{half}"] = summary(bb.res, bb.prof)
    cutoffs = {str(s): {"ev": [round(v, 3) for v in t["ev"]], "gadj": [round(v, 3) for v in t["gadj"]], "alt": round(alt, 3)}
               for s, (t, alt) in fair.items()}
    return out, cutoffs


def live(d):
    """This season's finished games: last pre-game call at its line (what the dashboard grades)."""
    g = dashboard.current(d[~dashboard.retro(d) & d.final_total.notna() & d.bet_total.notna()])
    g = g[g.away_ev.notna() & g.home_ev.notna()]
    out = {}
    for rule in RULES:
        calls = np.array([rule_call(rule, r, bool(r.flag)) for r in g.itertuples()])
        for c in ("SLAM", "1U", "PASS"):
            x = g[calls == c]
            res = np.sign(x.final_total - x.bet_total)
            prof = np.where(res == 0, 0.0, np.where(res > 0, grade.payout(x.bet_over), -1.0))
            out[f"{rule}|{c}"] = summary(res, prof)
    return out


def main(force=False):
    if os.path.exists(OUT) and not force:
        print(f"rule check already done ({OUT})")
        return
    d = paper.read_log()
    n = settled_picks(d)
    if n < PICKS and not force:
        print(f"rule check waits for {PICKS} settled picks ({n} so far)")
        return
    bt, cutoffs = backtest()
    result = {"date": date.today().isoformat(), "picks": n, "alt_ev_sum": ALT_EV_SUM,
              "backtest": bt, "cutoffs": cutoffs, "live": live(d)}
    with open(OUT, "w") as f:
        json.dump(result, f, indent=1)
    print(f"rule check saved to {OUT} at {n} settled picks")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
