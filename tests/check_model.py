"""Component checks for the model, run against scratch copies (real data is never modified).

  python3 tests/check_model.py     # exits 1 if any check fails
"""
import os, re, json, shutil, sys, datetime, tempfile, glob, contextlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import pandas as pd
import paper, goalies, injuries, players, model as m, split_model as sm, odds, grade, dashboard
os.environ.pop("RUN_SUMMARY", None)  # the model code these checks call must not write into the Tests run's own summary
SP = tempfile.mkdtemp(prefix="nhl-check-") + "/"
results = []
def check(name, ok, detail=""):
    results.append(ok); print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  -- ' + detail) if detail else ''}")

# A few checks read real websites (ESPN, Action Network, the NHL score feed). A site that's down or resets the
# connection must not fail the code checks: it's retried, then those checks are SKIPPED with a warning. A site that
# answers with a client error (4xx, e.g. a changed API) still fails, since that's a real problem.
skipped = []
def offline(ex):
    import urllib.error
    if isinstance(ex, urllib.error.HTTPError):
        return ex.code >= 500 or ex.code == 429
    return isinstance(ex, (OSError, TimeoutError))
def live(name, fn, tries=3, wait=10, quiet=False):
    """fn() from a real website, retried; None (and a SKIP) when the site stays unreachable."""
    import time
    for i in range(tries):
        try:
            return fn()
        except Exception as ex:
            if not offline(ex):
                raise
            err = f"{type(ex).__name__}: {str(ex)[:100]}"
            if i < tries - 1:
                time.sleep(wait)
    skip(name, err, quiet)
def skip(name, why, quiet=False):
    skipped.append(name)
    if not quiet:
        print(f"  SKIP  {name}  -- site unreachable ({why}); not a code failure")
        print(f"::warning::check skipped, site unreachable: {name} ({why})")

print("paper log")
real = paper.read_log()
check("real log loads, flags are booleans", real.flag.dtype == bool and real.away_b2b.dtype == bool, f"{len(real)} rows")
paper.LOG = SP + "log.csv"
fut, past = "2099-01-01T00:00:00Z", "2000-01-01T00:00:00Z"
base = dict(date="2026-10-03", proj=6.0, proj_away=3, proj_home=3, p7=.5, cutoff=2.95, away_goalie="A (Unconfirmed)",
            home_goalie="B (Unconfirmed)", open_total=5.5, open_over=-120, away_b2b=False, home_b2b=False,
            away_goalie_now="A (Unconfirmed)", home_goalie_now="B (Unconfirmed)", updated_at="11:00",
            **{c: 0.1 for c in paper.BREAKDOWN})
print_r = paper.log_games([dict(base, start_utc=fut, away="AAA", home="BBB", flag=False, bet_total=5.5, bet_over=-120, bet_under=100, best_book="X", best_total=6.0, best_over=-110, logged_at="11:00"),
                           dict(base, start_utc=fut, away="CCC", home="DDD", flag=True, bet_total=6.5, bet_over=105, bet_under=-125, best_book="Y", best_total=6.5, best_over=110, logged_at="11:00"),
                           dict(base, start_utc=past, away="EEE", home="FFF", flag=True, bet_total=6.5, bet_over=100, bet_under=-120, logged_at="11:00")])
check("adds future games, skips started ones", print_r == (2, 0), str(print_r))
r2 = paper.log_games([dict(base, start_utc=fut, away="AAA", home="BBB", flag=True, bet_total=6.5, bet_over=110, bet_under=-130, best_book="Z", best_total=6.0, best_over=-105, logged_at="17:00", away_goalie_now="Q (Confirmed)", away_out="McDavid|0.06|0.01"),
                      dict(base, start_utc=fut, away="CCC", home="DDD", flag=True, bet_total=6.0, bet_over=-110, bet_under=-110, best_book="W", best_total=6.0, best_over=-100, logged_at="17:00")])
d = paper.read_log().set_index("away")
check("late flag upgrades at the 5 PM line", r2 == (0, 1) and d.at["AAA", "bet_total"] == 6.5 and d.at["AAA", "bet_over"] == 110)
check("latest run's numbers saved, first-logged bet kept", d.at["CCC", "bet_total"] == 6.5 and d.at["CCC", "bet_total_now"] == 6.0
      and paper.was_flagged_now(d.at["AAA", "flag_now"]) and d.at["AAA", "proj_now"] == 6.0)
cur = dashboard.current(paper.read_log()).set_index("away")
check("dashboard reads the latest run (line, flag), paper bet kept separately",
      cur.at["CCC", "bet_total"] == 6.0 and cur.at["CCC", "paper_line"] == 6.5 and bool(cur.at["AAA", "flag"]))
check("early flag keeps its 11 AM bet + best book", d.at["CCC", "bet_total"] == 6.5 and d.at["CCC", "best_book"] == "Y")
check("latest starter + injuries refresh", d.at["AAA", "away_goalie_now"] == "Q (Confirmed)" and "McDavid" in str(d.at["AAA", "away_out"]))

print("settling")
oct1 = real[real.date == "2026-10-01"].copy()
for c in ("away_score", "home_score", "final_total", "close_total", "close_over", "close_under", "result", "profit", "clv", "result_best", "profit_best"):
    oct1[c] = None
oct1.to_csv(paper.LOG, index=False)
# from saved responses (tests/fixtures: the NHL score feed and Action Network's v2 scoreboard for Oct 1 2026), so the
# exact result can't change because a website stops serving or changes old dates
import io as _io
_fxdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
_load = lambda name: json.load(open(os.path.join(_fxdir, name), encoding="utf-8"))
_real_open0, _real_board0 = paper.urllib.request.urlopen, paper.odds.scoreboard
def _saved_open(req, *a, **k):
    u = str(getattr(req, "full_url", req))
    if u.endswith("/score/2026-10-01"):
        return _io.BytesIO(json.dumps(_load("nhl_score_20261001.json")).encode())
    raise OSError(f"no saved response for {u}")
paper.urllib.request.urlopen = _saved_open
paper.odds.scoreboard = lambda d: _load(f"an_v2_{d:%Y%m%d}.json")
os.environ["RUN_SUMMARY"] = SP + "settle_summary.txt"
try:
    paper.settle()
finally:
    paper.urllib.request.urlopen, paper.odds.scoreboard = _real_open0, _real_board0
os.environ.pop("RUN_SUMMARY")
settle_note = open(SP + "settle_summary.txt", encoding="utf-8").read().strip()
s = paper.read_log()
fs = s[s.flag].iloc[0]
check("Oct 1 re-settles (saved responses): all 8 finals", s.final_total.notna().sum() == 8)
check("settle: the run's summary says what it settled", settle_note == "✓ Settled 8 finished games; bets: FLA@SJS W", settle_note)
check("Oct 1 totals match the real scores", list(s.final_total.astype(int)) == list(real[real.date == "2026-10-01"].final_total.astype(int)))
check("flagged FLA@SJS: W +1.02 at consensus, best-book scored too", fs.result == "W" and abs(fs.profit - 1.02) < 1e-9 and not pd.isna(fs.profit_best))
check("unflagged games not scored as bets", s[~s.flag].result.isna().all())
# offline: a postponed game leaves the log; a score-feed outage skips that day without failing the step
import io
two = oct1.iloc[:2].copy()
two["date"], two["away"], two["home"] = ["2026-10-05", "2026-10-06"], ["PPA", "OUA"], ["PPH", "OUH"]
two.to_csv(paper.LOG, index=False)
real_open, real_day = paper.urllib.request.urlopen, paper.odds.day_games
def fake_open(req, *a, **k):
    if str(getattr(req, "full_url", req)).endswith("2026-10-06"):
        raise OSError("outage")
    return io.BytesIO(json.dumps({"games": [{"awayTeam": {"abbrev": "PPA", "score": 0}, "homeTeam": {"abbrev": "PPH", "score": 0},
                                             "gameState": "FUT", "gameScheduleState": "PPD"}]}).encode())
paper.urllib.request.urlopen, paper.odds.day_games = fake_open, lambda *a, **k: []
try:
    paper.settle(); crash = ""
except Exception as ex:
    crash = f"{type(ex).__name__}: {ex}"
paper.urllib.request.urlopen, paper.odds.day_games = real_open, real_day
s2 = paper.read_log()
check("settle: postponed game removed, outage day kept for the next run", not crash and list(s2.away) == ["OUA"], crash or str(list(s2.away)))
# offline: a settled game the odds feed skipped gets its closing line on a later run (score and result untouched)
miss = oct1.iloc[:1].copy()
miss["date"], miss["away"], miss["home"] = (datetime.date.today() - datetime.timedelta(days=1)).isoformat(), "CLA", "CLH"
miss[["away_score", "home_score", "final_total", "flag", "bet_total", "bet_over", "bet_under", "result", "profit"]] = [3, 4, 7, True, 6.5, -110, -110, "W", 0.909]
miss.to_csv(paper.LOG, index=False)
paper.urllib.request.urlopen = lambda *a, **k: io.BytesIO(json.dumps({"games": []}).encode())
paper.odds.day_games = lambda *a, **k: [{"away": "CLA", "home": "CLH", "total": 6.5, "over": -130, "under": 110}]
try:
    paper.settle(); crash = ""
except Exception as ex:
    crash = f"{type(ex).__name__}: {ex}"
paper.urllib.request.urlopen, paper.odds.day_games = real_open, real_day
s3 = paper.read_log().iloc[0]
check("settle: missed closing line filled later, score + result kept, CLV scored",
      not crash and s3.close_total == 6.5 and s3.close_over == -130 and s3.final_total == 7 and s3.result == "W" and s3.clv == 1, crash or str(s3[["close_total", "clv"]].to_dict()))
snap = {"bet_total_now": 6.0, "bet_over_now": -115, "bet_under_now": -105}
oc = {k: paper.official_close(r_, c_)[1] for k, r_, c_ in (
    ("in-game price", snap, {"total": 5.5, "over": 181, "under": -231}),          # Oct 14 2026 DAL@COL
    ("normal close", snap, {"total": 6.0, "over": -120, "under": 100}),
    ("half-goal move", snap, {"total": 6.5, "over": 105, "under": -125}),
    ("a goal off", snap, {"total": 7.0, "over": -110, "under": -110}),
    ("no pre-game line, bad", {}, {"total": 5.5, "over": 305, "under": -400}),
    ("no pre-game line, fine", {}, {"total": 6.5, "over": -110, "under": -110}))}
check("closing lines: the odds feed's close is used when it's a pre-game line (sane prices, within half a goal of the last "
      "line before puck drop); an in-game line is replaced by that last pre-game line, or dropped if there is none",
      oc == {"in-game price": "pre-game", "normal close": "feed", "half-goal move": "feed", "a goal off": "pre-game",
             "no pre-game line, bad": "rejected", "no pre-game line, fine": "feed"}, str(oc))
bad = miss.copy()
bad[["close_total", "close_over", "close_under", "bet_total_now", "bet_over_now", "bet_under_now", "clv"]] = [5.5, 181, -231, 6.5, -120, 100, -1]
bad["close_src"] = None
fx_ = paper.recheck_closes(bad)
again = paper.recheck_closes(bad)
b0 = bad.iloc[0]
check("closing lines: a settled pick's in-game close is replaced once (CLV recomputed: 6.5 -110 -> 6.5 -120 = +1), then left alone",
      len(fx_) == 1 and again == [] and b0.close_total == 6.5 and b0.close_over == -120 and b0.close_src == "pre-game" and b0.clv == 1,
      f"{fx_} {again} {b0[['close_total', 'close_over', 'close_src', 'clv']].to_dict()}")
_log = paper.LOG  # on a copy: the Supabase checks below sync this log's settled game
shutil.copy(_log, SP + "ppd_log.csv"); paper.LOG = SP + "ppd_log.csv"
paper.remove_games(s3.date, {("XXX", "YYY")})
kept = len(paper.read_log())
paper.remove_games(s3.date, {("CLA", "CLH")})
check("a game postponed after it was logged leaves the log (others stay)", kept == 1 and paper.read_log().empty)
# offline: the odds feed is down at settling -> scores still settle, the close is the last pre-game line marked
# 'pre-game (feed down)', kept while the feed stays down or doesn't list the game, upgraded when it answers, final after 3 days
_yd2 = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()
_od = oct1.iloc[:1].copy()
_od["date"], _od["away"], _od["home"] = _yd2, "OAW", "OHM"
for _c in ("final_total", "away_score", "home_score", "result", "profit", "close_total", "close_over", "close_under", "close_src", "clv"):
    _od[_c] = None
_od[["flag", "bet_total", "bet_over", "bet_under", "bet_total_now", "bet_over_now", "bet_under_now"]] = [True, 6.5, -110, -110, 6.5, -115, -105]
_od.to_csv(paper.LOG, index=False)
_score = {"games": [{"awayTeam": {"abbrev": "OAW", "score": 3}, "homeTeam": {"abbrev": "OHM", "score": 4}, "gameState": "OFF"}]}
def _down(*a, **k):
    raise OSError("odds feed down")
_steps = []
for _feed in (_down, lambda *a, **k: [], lambda *a, **k: [{"away": "OAW", "home": "OHM", "total": 6.5, "over": -125, "under": 105}]):
    paper.urllib.request.urlopen = lambda *a, **k: io.BytesIO(json.dumps(_score).encode())
    paper.odds.day_games = _feed
    try:
        paper.settle()
    finally:
        paper.urllib.request.urlopen, paper.odds.day_games = real_open, real_day
    _r = paper.read_log().iloc[0]
    _steps.append((_r.final_total, _r.result, _r.close_over, _r.close_src, _r.clv))
paper.odds.day_games = _down
paper.urllib.request.urlopen = lambda *a, **k: io.BytesIO(json.dumps(_score).encode())
try:
    paper.settle()  # down again after the upgrade: an upgraded close stays
finally:
    paper.urllib.request.urlopen, paper.odds.day_games = real_open, real_day
_after = paper.read_log().iloc[0].close_src
_old = paper.read_log()
_old["date"], _old["close_src"] = (datetime.date.today() - datetime.timedelta(days=paper.CLOSE_RETRY_DAYS + 2)).isoformat(), paper.FEED_DOWN
_old.to_csv(paper.LOG, index=False)
paper.urllib.request.urlopen, paper.odds.day_games = (lambda *a, **k: io.BytesIO(json.dumps(_score).encode())), (lambda *a, **k: [])
try:
    paper.settle()
finally:
    paper.urllib.request.urlopen, paper.odds.day_games = real_open, real_day
_final = paper.read_log().iloc[0].close_src
check("settle with the odds feed down: scores settle (W), the close is the last pre-game line marked 'feed down', kept "
      "while the feed is down or lacks the game, upgraded with CLV when it answers; a mark older than 3 days becomes final",
      _steps[0][:4] == (7, "W", -115, paper.FEED_DOWN) and _steps[1][3] == paper.FEED_DOWN
      and _steps[2][2:] == (-125, "feed", 1) and _after == "feed" and _final == "pre-game", f"{_steps} {_after} {_final}")
paper.LOG = _log
c0 = {"total": 6.5, "over": -130, "under": 110}
check("line-move: up a full line = toward over", paper.clv(6.0, -110, -110, {"total": 6.5, "over": 100, "under": -120}) == 1)
check("line-move: same line, over got pricier = toward over", paper.clv(6.5, 100, -120, c0) == 1)
check("line-move: down a line = away", paper.clv(6.5, -110, -110, {"total": 6.0, "over": -110, "under": -110}) == -1)

print("goalies")
shutil.copy(goalies.STARTS, SP + "gs.csv"); shutil.copy(goalies.GOALIE_GAMES, SP + "gg.csv")
goalies.STARTS, goalies.GOALIE_GAMES = SP + "gs.csv", SP + "gg.csv"
gg = pd.read_csv(goalies.GOALIE_GAMES); shes = 8478048; n0 = (gg.playerId == shes).sum()
last = gg[gg.playerId == shes].gameId.max()
gg[~((gg.playerId == shes) & (gg.gameId == last))].to_csv(goalies.GOALIE_GAMES, index=False)
real_get = goalies.get
goalies.get = lambda url, *a, **k: (_ for _ in ()).throw(OSError("outage")) if "moneypuck" in url else real_get(url, *a, **k)
goalies.time.sleep = lambda s: None
got = goalies.refresh([2026])
check("MoneyPuck outage keeps goalie history", (pd.read_csv(goalies.GOALIE_GAMES).playerId == shes).sum() == n0 - 1)
check("goalie refresh reports goalies re-downloaded + still missing a game (outage: all still missing)",
      got[0] >= 1 and got[1] == got[0], str(got))
goalies.get = real_get

print("model pieces")
check("season_of: Oct -> same year, Mar -> year before", sm.season_of(datetime.date(2026, 10, 2)) == 2026 and sm.season_of(datetime.date(2027, 3, 1)) == 2026)
check("team names: Montréal / St. Louis match", m.norm_name("Montréal Canadiens") == m.norm_name("Montreal Canadiens") and m.norm_name("St. Louis Blues") == m.norm_name("St Louis Blues"))
check("back-to-back factors", m.b2b_factors(True, False) == (0.92, 1.065) and m.b2b_factors(False, False) == (1, 1))
g = sm.load_split()
check("only 2020+ data in the model", g.season.min() == 2020, f"seasons {g.season.min()}-{g.season.max()}")
p1, proj1 = sm.walk_split(g, known_starters=False, with_projector=True, live_season=2026)
lh, la, det = proj1("VAN", "EDM", None, None, False, False, detail=True)
recon = all(abs((x["ev"] + x["pp"] + x["oth"]) * (1 + x["gadj"]) * (1 + x["b2badj"]) * (1 + x.get("spd", 0)) - v) < 1e-9 for x, v in ((det["home"], lh), (det["away"], la)))
check("breakdown adds up to the projection", recon)
check("projected totals in a sane range", p1.proj.between(4, 8.5).all(), f"{p1.proj.min():.2f}-{p1.proj.max():.2f}")
cal = m.fit_calibration(p1[p1.season.between(2022, 2025)])
ps = [m.p_from(cal, 7, x, 0.3) for x in (5.0, 6.0, 7.0)]
check("P(7+) rises with projection", ps[0] < ps[1] < ps[2], ", ".join(f"{p:.0%}" for p in ps))
_st = pd.read_csv(goalies.STARTS)
check("goalie by name: the Matt Murray who last played for that team", m.goalie_id(_st, "Matt Murray", "SEA") == 8476899
      and m.goalie_id(_st, "Matt Murray", "NSH") == 8483575 and m.goalie_id(_st, "U. Luukkonen", "BUF") == 8480045)

import elimination
_st = lambda t, d, gp, pts, c="": {"teamAbbrev": {"default": t}, "conferenceAbbrev": "E", "divisionAbbrev": d,
                                   "gamesPlayed": gp, "points": pts, "clinchIndicator": c or None}
_rows = ([_st(f"A{i}", "A", 78, 100) for i in range(3)] + [_st(f"M{i}", "M", 78, 100) for i in range(5)]
         + [_st("OUT", "A", 80, 90), _st("CLOSE", "A", 78, 93), _st("FLAG", "M", 78, 80, "e")])
check("eliminated: on points (8 conference + 3 division above its max) or the NHL 'e' flag",
      elimination.out_teams(_rows) == {"OUT", "FLAG"}, str(sorted(elimination.out_teams(_rows))))
from teams import season_games
_ids = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "game_starts.csv")).gameId
_reg = _ids[(_ids // 10000) % 100 == 2]
_len = {int(s): 2 * int(n) / (31 if s == 2020 else 32) for s, n in (_reg // 1000000).value_counts().items()}
_alive = [_st(f"A{i}", "A", 78, 100) for i in range(3)] + [_st(f"M{i}", "M", 78, 100) for i in range(5)] + [_st("NEAR", "A", 80, 93)]
check("season length (teams.season_games) = the NHL schedule's (data/game_starts.csv) every season, 84 from 2026-27; elimination "
      "counts games left from it: 93 points after 80 games is out of an 82-game season, alive in an 84-game one",
      all(season_games(s) == g for s, g in _len.items()) and _len.get(2026) == 84 and _len.get(2025) == 82
      and elimination.out_teams(_alive, 2025) == {"NEAR"} and elimination.out_teams(_alive, 2026) == set(),
      f"schedule {_len}, 2025 {sorted(elimination.out_teams(_alive, 2025))}, 2026 {sorted(elimination.out_teams(_alive, 2026))}")
check("eliminated factors: out team x0.99, its opponent x1.044", elimination.factors(True, False) == (0.99, 1.044)
      and elimination.factors(False, False) == (1.0, 1.0) and abs(elimination.factors(True, True)[0] - 0.99 * 1.044) < 1e-12)

print("injuries")
inj = live("ESPN injury feed reads", injuries.fetch)
if inj is not None:
    check("ESPN injury feed reads", len(inj) > 20, f"{len(inj)} skaters")
tg = injuries.team_games_this_season(g, 2026)
mc = injuries.adjustments([{"team": "EDM", "name": "Connor McDavid", "pos": "C", "status": "Out"}], 2026, tg)["EDM"]
check("McDavid out lowers EDM scoring ~5-12%", 0.88 < mc["off"] < 0.95, f"x{mc['off']:.3f}")  # ~9-10% once his current-season games count (skaters refreshed hourly; x0.897 on Oct 29)
dtd = injuries.adjustments([{"team": "EDM", "name": "Connor McDavid", "pos": "C", "status": "Day-To-Day"}], 2026, tg)["EDM"]
check("day-to-day is not adjusted", dtd["off"] == 1.0 and dtd["dtd"] == ["Connor McDavid"])
gone = injuries.adjustments([{"team": "EDM", "name": "Connor McDavid", "pos": "C", "status": "Out"}], 2026, {"EDM": 82})["EDM"]
check("no double counting for long absences", gone["off"] > mc["off"], f"82 games without him -> x{gone['off']:.3f}")
ts = injuries.adjustments([{"team": "OTT", "name": "Tim Stützle", "pos": "C", "status": "Out"}], 2026, tg)["OTT"]
check("accented names match MoneyPuck's spelling (Stützle out is adjusted)", ts["off"] < 0.97, f"x{ts['off']:.3f}")
pt = players.player_table(2026)  # the name match itself (a depth player's effect can drop under the listing cutoff)
pt["key"], pt["key2"] = pt.name.map(m.norm_name), pt.name.map(m.squash_name)
lo = [injuries.resolve(pt, {"team": t, "name": n}) for t, n in (("NYR", "Joe Veleno"), ("DAL", "Oskar Back"))]
check("nickname / dropped-letter names match on the same team (Joe = Joseph Veleno, Back = Bck)",
      all(r is not None for r in lo) and [r["name"] for r in lo] == ["Joseph Veleno", "Oskar Bck"], str([None if r is None else r["name"] for r in lo]))
tw = injuries.adjustments([{"team": "VAN", "name": "Elias N. Pettersson", "pos": "D", "status": "Out"}], 2026, tg)["VAN"]
tf = injuries.adjustments([{"team": "VAN", "name": "Elias Pettersson", "pos": "C", "status": "Out"}], 2026, tg)["VAN"]
check("two Elias Petterssons (VAN): the listed position picks the right one", tf["off"] < tw["off"], f"C x{tf['off']:.3f}, D x{tw['off']:.3f}")
_d = pt[(pt.position == "D") & (pt.toi_pg > 0)].iloc[0]
_fw = pt[(pt.position != "D") & (pt.toi_pg > 0)].iloc[0]
_ed, _ef = injuries._effect(_d, _d.team_cur, 10, 10), injuries._effect(_fw, _fw.team_cur, 10, 10)
def _raw(p_):  # the formula before D_OFF, for a player with 10 of his team's 10 games this season
    w_last = min(p_.gp_last / p_.games_last, 1.0) if p_.team_last == p_.team_cur else 0.0
    return p_.toi_pg / injuries.SKATER_SECONDS * (p_.f - players.REPLACEMENT[0]) * (injuries.K * w_last + 10) / (injuries.K + 10)
check("injuries: a missing defenseman's offense effect counts at 1/6 (D_OFF), a forward's in full; the defense side is unchanged",
      abs(_ed[0] - _raw(_d) * injuries.D_OFF) < 1e-12 and abs(_ef[0] - _raw(_fw)) < 1e-12 and injuries.D_OFF == 1 / 6,
      f"D {_d['name']} {_ed[0]:+.5f}, F {_fw['name']} {_ef[0]:+.5f}")
_good = pt[(pt.position != "D") & (pt.toi_pg > 900) & (pt.f > players.REPLACEMENT[0] + 0.2) & pt.team_cur.notna()]
_b = _good[_good.team_cur == _good.team_last].iloc[0]  # same team last season and this: never a trade arrival
_t = _b.team_cur
_x = _good[_good.team_cur != _t].iloc[0]  # dressed 10 games for _t this season, now on another team
_val = lambda p_, w: injuries.SCALE * p_.toi_pg / injuries.SKATER_SECONDS * (p_.f - players.REPLACEMENT[0]) * w
_ros = {_t: {_b.playerId: "Back Guy"}}
_ar = injuries.arrivals(2026, {_t: 20}, {(_t, _b.playerId): 0, (_t, _x.playerId): 10}, _ros, pt=pt).get(_t, {})
_all = injuries.arrivals(2026, {_t: 20}, {(_t, _b.playerId): 20}, _ros, pt=pt).get(_t, {})
_out = injuries.arrivals(2026, {_t: 20}, {(_t, _b.playerId): 0}, _ros, {_t: {_b.playerId}}, pt=pt).get(_t, {})
_w_x = (injuries.K * (min(_x.gp_last / _x.games_last, 1.0) if _x.team_last == _t else 0.0) + 10) / (injuries.K + 20)
check("returning players (injuries.arrivals): back after missing all 20 games = +20/35 of him, played all 20 = nothing, out tonight = "
      "nothing, no club stats = skipped; a player now on another team comes off his old team by his in_rating (+ shown as traded)",
      len(_ar.get("back", [])) == 1 and _ar["back"][0][3] == "back" and abs(_ar["back"][0][1] - _val(_b, 20 / 35)) < 1e-9
      and abs(_ar["off"] - (1 + _ar["back"][0][1]) * (1 - _ar["traded"][0][1])) < 1e-12
      and not _all.get("back") and not _out.get("back") and _t not in injuries.arrivals(2026, {_t: 20}, {}, _ros, pt=pt)
      and len(_ar.get("traded", [])) == 1 and abs(_ar["traded"][0][1] - _val(_x, _w_x)) < 1e-9,
      f"{_b['name']} ({_t}) {_ar.get('back')}, {_x['name']} traded {_ar.get('traded')}")
_nw = _good[_good.gp_cur >= injuries.TRADE_GP].iloc[0]
_tn = next(t for t in ("SEA", "BOS") if t != _nw.team_last)
_new = injuries.arrivals(2026, {_tn: 20}, {(_tn, _nw.playerId): 0}, {_tn: {_nw.playerId: "New Guy"}}, pt=pt).get(_tn, {})
_none = injuries.arrivals(2026, {_t: 20}, {(_t, _b.playerId): 0, (_t, _x.playerId): 10}, {_t: {}}, pt=pt).get(_t, {})
check("returning players: new in a trade also gets K/(K+n) (20/35 + 15/35 = all of him); no lineup (empty roster) = no back / new "
      "credit, but a traded-away player still comes off",
      len(_new.get("back", [])) == 1 and _new["back"][0][3] == "new" and abs(_new["back"][0][1] - _val(_nw, 1.0)) < 1e-9
      and not _none.get("back") and len(_none.get("traded", [])) == 1,
      f"{_nw['name']} -> {_tn} {_new.get('back')}; no lineup {_none}")
from types import SimpleNamespace
_bline = dashboard.back_in(SimpleNamespace(away="CAR", home="FLA", proj_away=3.2, proj_home=3.0, home_back=None,
                                        away_back="Mikko Rantanen (new)|0.0700|0.0040; Depth Guy (back)|0.0020|0.0000"))
check("dashboard 'Back / new' line: big arrivals listed with kind and size, tiny ones left out",
      "Rantanen" in _bline and "(new)" in _bline and "+7.0% attack" in _bline and "-0.4% defense" in _bline and "Depth Guy" not in _bline,
      _bline[:200])
import lineups
_lu = (lineups.team_slugs, lineups.projected_lineup, lineups.nhl_roster)
lineups.team_slugs = lambda day: {"EDM": "x"}
lineups.projected_lineup = lambda slug: {"dressed": [(m.norm_name("Matthew Savoie"), 93, "Matthew Savoie")]
                                         + [(f"player {i}", i, f"Player {i}") for i in range(17)], "ir": [], "gtd": [], "source": "", "updated": ""}
lineups.nhl_roster = lambda t: [(1, "Matt Savoie", 22), (2, "Player 3", 3), (3, "Zach Hyman", 18)]
_eo = lineups.outs("2026-10-15", ["EDM"])["EDM"]
lo2 = _eo["missing"]
lineups.team_slugs, lineups.projected_lineup, lineups.nhl_roster = _lu
check("DailyFaceoff nickname (Matthew = NHL Matt Savoie) is not a scratch", [n for _, n, _ in lo2] == ["Zach Hyman"], str(lo2))
check("returning-player credit only for DailyFaceoff's listed skaters (lineups.dressed): Hyman, not listed, gets none; no lineup = nobody",
      lineups.dressed(_eo) == {1: "Matt Savoie", 2: "Player 3"} and lineups.dressed(None) == {} and lineups.dressed({}) == {},
      str(lineups.dressed(_eo)))
_dfo_calls, _dfo_games = [], [{"homeTeamName": "Edmonton Oilers", "awayTeamName": "Calgary Flames", "homeTeamSlug": "edmonton-oilers",
                               "awayTeamSlug": "calgary-flames", "homeGoalieName": "Stuart Skinner", "awayGoalieName": "Dustin Wolf",
                               "homeNewsStrengthName": "Confirmed", "awayNewsStrengthName": None}]
_dfo_open = m.urllib.request.urlopen
_dfo_page = lambda g: io.BytesIO(('<script id="__NEXT_DATA__" type="application/json">'
                                  + json.dumps({"props": {"pageProps": {"data": g}}}) + "</script>").encode())
try:
    m.urllib.request.urlopen = lambda *a, **k: (_dfo_calls.append(1), _dfo_page(_dfo_games))[1]
    _dg, _ds = m.dailyfaceoff("2026-12-21"), lineups.team_slugs("2026-12-21")
    _n_one = len(_dfo_calls)
    m.urllib.request.urlopen = lambda *a, **k: (_dfo_calls.append(1), _dfo_page([]))[1]
    lineups.goalie_page("2026-12-22"), lineups.goalie_page("2026-12-22")
finally:
    m.urllib.request.urlopen = _dfo_open
    lineups._goalie_pages.clear()
check("DailyFaceoff's starting-goalies page: downloaded once a run for the goalies and the lineup pages' team slugs; an "
      "empty page isn't kept (a retry downloads it again)",
      _n_one == 1 and _dg.get(m.norm_name("Edmonton Oilers")) == ("Stuart Skinner", "Confirmed")
      and _ds == {"EDM": "edmonton-oilers", "CGY": "calgary-flames"} and len(_dfo_calls) == 3, f"{_n_one} {_dg} {_ds} {len(_dfo_calls)}")
bl = {"COL": [{"name": "A", "status": "in", "impact": 0.05}, {"name": "B", "status": "out", "impact": 0.03}]}
lc = injuries.lineup_changes(bl, {"COL": {"off": [{"name": "A", "status": ""}, {"name": "B", "status": "in"}], "def": []}}, {}, "1:00 PM")
check("lineup flag: no lineup posted is not a change, out -> in is", [c["name"] for c in lc.get("COL", [])] == ["B"])

print("odds")
_fx = lambda day: json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", f"an_v2_{day}.json"), encoding="utf-8"))
_done = odds.day_games(datetime.date(2026, 11, 9), 15, data=_fx("20261109"))
_open = odds.day_games(datetime.date(2026, 11, 10), 30, completed_only=False, data=_fx("20261110"))
_now = odds.day_games(datetime.date(2026, 11, 10), 15, completed_only=False, data=_fx("20261110"))
import books as _books
_shop = _books.day_all_books(datetime.date(2026, 11, 10), completed_only=False, data=_fx("20261110"))
_edm = next((r for r in _done if r["home"] == "EDM"), {})
check("Action Network v2 (saved real responses): finished games' consensus closes, today's opening and current lines, "
      "and every sportsbook's total parse (over / under at the same line, live and alternate lines skipped)",
      len(_done) == 3 and (_edm.get("total"), _edm.get("over"), _edm.get("under")) == (6.5, -112, -106)
      and len(_now) == len(_fx("20261110")["games"]) and len(_open) == len(_now)
      and any(r["total"] == 5.5 and r["over"] == -141 for r in _open)
      and {r["book"] for r in _shop} >= {15, 30, 68, 69, 71} and all(isinstance(r["over"], int) for r in _shop),
      f"{len(_done)} finished, {len(_now)} now, {len(_open)} open, {len(_shop)} book lines; EDM {_edm}")
rows = odds.day_games(datetime.date(2026, 10, 1), 15, data=_fx("20261001"))  # saved response
check("closing lines parse (Oct 1, saved)", len(rows) == 8, f"{len(rows)} games")
abbrs = {grade.ABBR.get(x, x) for r in rows for x in (r["home"], r["away"])}
check("sportsbook team codes match NHL codes", abbrs <= set(g.home), str(sorted(abbrs - set(g.home))))
_today = live("Action Network: today's v2 scoreboard parses (live)",
              lambda: odds.day_games(datetime.date.today(), 15, completed_only=False))
if _today is not None:
    check("Action Network: today's v2 scoreboard parses (live; a changed API fails here)",
          isinstance(_today, list) and all({"total", "over", "under"} <= set(r) for r in _today), f"{len(_today)} games today")
_mk = lambda *outs: {"markets": {"15": {"event": {"total": [dict(zip(("side", "value", "odds"), o), **x) for o, x in outs]}}}}
_n = {}
_two = odds.totals(_mk((("over", 6, -150), {}), (("under", 6, 125), {}), (("over", 6.5, -105), {}), (("under", 6.5, -115), {})))
_sus = odds.totals(_mk((("over", 7, 105), {"line_status": "suspended"}), (("under", 7, -125), {"line_status": "suspended"}),
                       (("over", 6.5, -110), _n), (("under", 6.5, -110), _n)))
_one = odds.totals(_mk((("over", 6.5, -110), {}),))
_alt = odds.totals(_mk((("over", 5.5, -180), {"is_alt_market": True}), (("under", 5.5, 150), {"is_alt_market": True}),
                       (("over", 6.5, 100), {"is_live": True}), (("under", 6.5, -120), {"is_live": True})))
check("Action Network v2 edge cases: two totals -> the one priced closest to even; suspended, live and alternate lines "
      "skipped; a lone over isn't a line; text book ids become numbers",
      _two == {15: (6.5, -105, -115)} and _sus == {15: (6.5, -110, -110)} and _one == {} and _alt == {}, f"{_two} {_sus} {_one} {_alt}")

print("source retries + alerts (fake sources, nothing real is called)")
import health
health.STATE, health.RETRY_FLAG, health.LAST_STATUS = SP + "health.json", SP + ".retry", SP + "last_run_status.json"
calls = {"n": 0}
def flaky():
    calls["n"] += 1
    if calls["n"] < 3:
        raise ConnectionError("site down")
    return {"ok": 1}
check("a failing source is retried until it works", health.attempt("Flaky", flaky, waits=[0.01] * 4) == {"ok": 1} and calls["n"] == 3)
check("a dead source gives the fallback; empty counts as a failure when required",
      health.attempt("Dead", lambda: 1 / 0, "fallback", waits=[0.01]) == "fallback"
      and health.attempt("Empty", lambda: {}, {}, must=True, waits=[]) == {})
bad = health.finish()
st = json.load(open(health.STATE))
check("failures saved across runs + retry run requested", sorted(bad) == ["Dead", "Empty"] and st["Dead"]["consecutive_failures"] == 1
      and st["Flaky"]["consecutive_failures"] == 0 and (os.path.exists(health.RETRY_FLAG) or not health.RETRY_HOURS[0] <= datetime.datetime.now(health.ET).hour < health.RETRY_HOURS[1]))
health._results.clear(); health.attempt("Dead", lambda: 1 / 0, waits=[]); health.attempt("Empty", lambda: 5, waits=[]); health.finish()
made, closed = [], []
health._gh = lambda *a: (made.append(a[a.index("--title") + 1]) if a[:2] == ("issue", "create") else closed.append(a[2]) if a[:2] == ("issue", "close") else None,
                         type("R", (), {"returncode": 0, "stdout": '[{"title": "Data source failing: Empty", "number": 7}]' if a[:2] == ("issue", "list") else ""})())[1]
health.alert()
check("alert after 2 failed runs in a row; closes when the source recovers",
      made == ["Data source failing: Dead"] and closed == ["7"])
_state, made[:] = open(health.STATE).read(), []
json.dump({"DailyFaceoff goalies": {"consecutive_failures": 5}, "DailyFaceoff lineups": {"consecutive_failures": 6}}, open(health.STATE, "w"))
health.alert()
open(health.STATE, "w").write(_state)
check("DailyFaceoff (refuses GitHub for 5-20 minutes a few times a week) alerts only after 6 failed runs in a row",
      made == ["Data source failing: DailyFaceoff lineups"], str(made))
health._results.clear()
import urllib.error
n403 = {"n": 0}
def forbidden():
    n403["n"] += 1
    raise urllib.error.HTTPError("https://example.com", 403, "Forbidden", {}, None)
check("a 403 (site refusing us) is tried once, not retried, and still counts as a failure",
      health.attempt("Blocked", forbidden, "fallback", waits=[0.01] * 4) == "fallback" and n403["n"] == 1
      and "403" in (health._results.get("Blocked") or ""), f"{n403['n']} tries")
health._results.clear()
made, closed, open_alert = [], [], []
health._gh = lambda *a: (made.append(a[a.index("--title") + 1]) if a[:2] == ("issue", "create") else closed.append(a[2]) if a[:2] == ("issue", "close") else None,
                         type("R", (), {"returncode": 0, "stdout": json.dumps(open_alert) if a[:2] == ("issue", "list") else ""})())[1]
json.dump({"at": "2026-11-03 15:58 EST", "failed": []}, open(health.LAST_STATUS, "w"))
_lf, health.last_finished = health.last_finished, lambda: json.load(open(health.LAST_STATUS))["at"]
health.stale("failure", now=datetime.datetime(2026, 11, 3, 16, 30, tzinfo=health.ET))  # 32 min since the last finished run
health.stale("failure", now=datetime.datetime(2026, 11, 3, 18, 33, tzinfo=health.ET))  # 2.6 h (Nov 3 2026 timeouts)
open_alert.append({"title": health.RUN_ALERT, "number": 9})
health.stale("cancelled", now=datetime.datetime(2026, 11, 3, 19, 0, tzinfo=health.ET))  # already open: no duplicate
health.stale("success")
check("no finished run for 2+ h opens one run alert (not after one bad run); a good run closes it",
      made == [health.RUN_ALERT] and closed == ["9"], f"{made} {closed}")
health.last_finished = _lf
json.dump({"at": "2099-01-01 00:00 EST", "failed": []}, open(health.LAST_STATUS, "w"))  # this run's own fresh copy
_main_at = health.last_finished()
check("run alert counts from the last run whose results reached main (its committed data/last_run_status.json), not this "
      "run's own fresh copy: a run whose push fails still alerts",
      bool(_main_at) and not _main_at.startswith("2099"), str(_main_at))

print("goalie + injury confirmations (offline)")
import confirm
C = confirm.combine
check("3 sources agree -> Confirmed, keeps full name + NHL id",
      C([("DailyFaceoff", "U. Luukkonen", "likely", None), ("Rotowire", "Ukko-Pekka Luukkonen", "confirmed", None),
         ("GoaliePost", "Ukko-Pekka Luukkonen", "confirmed", 8480045)])[::3] == ("Ukko-Pekka Luukkonen", 8480045)
      and C([("GoaliePost", "Igor Shesterkin", "confirmed", 1)])[1] == "Confirmed")
check("sources confirm different goalies -> Conflict, majority wins",
      C([("DailyFaceoff", "Igor Shesterkin", "confirmed"), ("Rotowire", "Jonathan Quick", "confirmed"),
         ("GoaliePost", "Igor Shesterkin", "confirmed")])[:2] == ("Igor Shesterkin", "Conflict"))
check("a confirmation beats a 'likely' for someone else; no sources -> Projected",
      C([("DailyFaceoff", "Igor Shesterkin", "likely"), ("GoaliePost", "Jonathan Quick", "confirmed")])[:2] == ("Jonathan Quick", "Confirmed")
      and C([])[:2] == (None, "Projected") and not confirm.same("Eric Comrie", "Mike Comrie"))
inj = confirm.add_rotowire_injuries([{"team": "CHI", "name": "Bowen Byram", "pos": "D", "status": "Day-To-Day", "ret": None, "note": ""}],
                                    {"CHI": [("Bowen Byram", "D", "OUT"), ("Connor Bedard", "C", "IR-NR"), ("Spencer Knight", "G", "OUT")]})
check("Rotowire injuries merged: day-to-day -> out, new IR added, goalies skipped",
      [(r["name"], r["status"]) for r in inj] == [("Bowen Byram", "Out"), ("Connor Bedard", "Out")])
gc = dashboard.goalie_compact
check("goalie badges: conflict, sources in hover, actual starter on results",
      "gb conflict" in gc("A B (Conflict)", "A B (Conflict)", "DailyFaceoff: ✓ (confirmed)")
      and "Sources: Rotowire" in gc("A B (Confirmed)", "A B (Confirmed)", "Rotowire: ✓ (confirmed)")
      and "gb chg" in gc("Igor Shesterkin (Confirmed)", "Igor Shesterkin (Confirmed)", None, "D. Garand")
      and "gb ok" in gc("Dylan Garand (Likely)", "Dylan Garand (Likely)", None, "D. Garand")
      and "gb chg" in gc("Pyotr Kochetkov (Confirmed)", "Brandon Bussi (Confirmed)", None, "B. Bussi"))  # projection used Kochetkov
_bands = {"trash": (81, 100), "bad": (61, 80), "mid": (41, 60), "good": (21, 40), "great": (1, 20)}
check("goalie grade 1-100 sits inside its tag's band (Strong 81-100 ... Trash 1-20)",
      all(_bands[dashboard.tier("gadj", v)][0] <= dashboard.goalie_grade(v) <= _bands[dashboard.tier("gadj", v)][1]
          for v in [i / 1000 for i in range(-150, 100)]) and "Strong 100" in gc("A B (Confirmed)", None, None, None, -0.2, "X"))

print("supabase run history (fake database, nothing is sent)")
import store
schema = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "supabase", "schema.sql")).read()
cols = {t: set(re.findall(r"(?:^|,)\s*([a-z_0-9]+)\s+(?:uuid|timestamptz|date|text|int|bigint|real|boolean|jsonb)\b",
                          body.replace("\n", ","), re.M))
        for t, body in re.findall(r"create table if not exists (\w+) \((.*?)\n\);", schema, re.S)}
sent = []
store.URL, store.KEY = "https://fake.supabase.co", "fake"
store._send = lambda table, rows, on_conflict=None, tries=3: sent.extend((table, store.clean(r)) for r in rows)
fut2 = "2099-01-01T23:00:00Z"
run_rows = [dict(base, start_utc=fut2, game_id=1, away="AAA", home="BBB", flag=True, bet_total=6.5, bet_over=-110, bet_under=-110,
                 best_book="X", best_total=6.5, best_over=-105, best_under=-115, open_total=6.5, open_over=-110, logged_at="11:00",
                 away_out=None, home_out=None, away_dtd=None, home_dtd=None),
            dict(base, start_utc=past, game_id=2, away="CCC", home="DDD", flag=False, bet_total=6.0, bet_over=-110, bet_under=-110)]
rid = store.record_run("2026-10-03", run_rows, sources={"dailyfaceoff": True})
store.sync_log(paper.read_log())
by = {}
for t, r in sent:
    by.setdefault(t, []).append(r)
check("run saved: 1 run, only not-started games projected", len(by.get("nhl_runs", [])) == 1 and
      [p["away"] for p in by.get("nhl_projections", [])] == ["AAA"] and by["nhl_projections"][0]["run_id"] == rid)
unknown = {f"{t}.{k}" for t, rows in by.items() for r in rows for k in r if k not in cols.get(t, set())}
check("every field sent exists in supabase/schema.sql", not unknown and len(cols) == 8, ", ".join(sorted(unknown)))
sent.clear()
store.sync_log(real)
pb = [r for t, r in sent if t == "nhl_paper_bets"]
rb = dashboard.closing_bets(real)
check("Supabase paper bets: every game ever flagged, marked in_record exactly for the dashboard's record (same calls, results, units)",
      sum(bool(r["in_record"]) for r in pb) == len(rb) and abs(sum(r["close_units"] or 0 for r in pb) - rb.units.sum()) < 1e-6
      and {r["call_close"] for r in pb if r["in_record"]} <= set(dashboard.RECORD_CALLS) and len(pb) == int(real.flag.sum()),
      f"{len(pb)} flagged, {sum(bool(r['in_record']) for r in pb)} in the record (dashboard: {len(rb)})")
by.setdefault("nhl_paper_bets", []).extend(pb)
unknown = {f"{t}.{k}" for t, rows in by.items() for r in rows for k in r if k not in cols.get(t, set())}
check("every paper-bet field sent exists in supabase/schema.sql", not unknown, ", ".join(sorted(unknown)))
check("call saved with each projection, no NaN sent", by["nhl_projections"][0]["call"] in ("SLAM", "1U", "PASS", "AVOID")
      and "NaN" not in json.dumps([r for _, r in sent]))
store._send = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("supabase down"))
check("supabase failure never stops a run", store.record_run("2026-10-03", run_rows) is None)
store.URL = ""
check("skipped when not configured", store.record_run("2026-10-03", run_rows) is None)

print("monthly check-up (sections that don't need the full model run)")
import retune
g_season = retune.season_rows(2026)
cl, _ = retune.calls_section(g_season); gl, _ = retune.goalie_section(g_season); cal, _ = retune.calibration_section(g_season)
check("monthly report sections build from the real log", any("| SLAM |" in x for x in cl) and any("actually started" in x for x in gl)
      and any("finished games" in x or "No finished" in x for x in cal))

print("projection moves")
import moves
_mv_day, _mv_path = "2000-01-01", moves.path("2000-01-01")
_row = lambda proj, pa, ph, ag, hg, a_out, a_gadj, a_inj: {"away": "PIT", "home": "COL", "proj": proj, "proj_away": pa, "proj_home": ph,
    "away_goalie_now": f"{ag} (Confirmed)", "home_goalie_now": f"{hg} (Confirmed)", "away_out": a_out, "home_out": None,
    "away_gadj": a_gadj, "home_gadj": 0.01, "away_inj": a_inj, "home_inj": 0.0, "bet_total": 6.5, "bet_over": -110}
try:
    moves.record(_mv_day, [_row(7.00, 3.00, 4.00, "A", "B", None, 0.0, 0.0)], at="1:00 PM")
    moves.record(_mv_day, [_row(7.00, 3.00, 4.00, "A", "B", None, 0.0, 0.0)], at="2:00 PM")  # nothing changed: still logged
    moves.record(_mv_day, [_row(6.90, 2.90, 4.00, "A", "B", "X Player|0.03|0.0", 0.0, -0.033)], at="3:00 PM")
    moves.record(_mv_day, [_row(7.10, 2.90, 4.20, "A", "C", "X Player (scratch)|0.03|0.0", 0.0, -0.033)], at="4:00 PM")  # tag change only
    moves.record(_mv_day, [{**_row(7.10, 2.90, 4.20, "A", "C", "X Player|0.03|0.0", 0.0, -0.033), "home_goalie_now": "C (Likely)",
                            "away_dtd": "Y Player", "home_lineup": "DailyFaceoff 5:10 PM", "bet_over": -120}], at="5:00 PM")
    h_ = moves.load(_mv_day)["PIT@COL"]
    check("moves: every run logged; changed = projection / goalie / out moved (tags / order ignored)",
          [x["at"] for x in h_] == ["1:00 PM", "2:00 PM", "3:00 PM", "4:00 PM", "5:00 PM"]
          and [moves.moved(a_, b_) for a_, b_ in zip(h_, h_[1:])] == [False, True, True, False]
          and moves.news(h_[0], h_[1], "PIT", "COL") == [])
    nw = moves.news(h_[3], h_[4], "PIT", "COL")
    check("moves: scraper news (goalie status, day-to-day, lineup, line)", nw == [
        "Y Player (PIT) day-to-day", "COL goalie C: Confirmed → Likely", "COL lineup: DailyFaceoff 5:10 PM", "Line 6.5 o-110 → 6.5 o-120"], str(nw))
    h_ = [h_[0], h_[2], h_[3]]
    ex = moves.explain(h_[1], h_[2], "PIT", "COL") + moves.explain(h_[0], h_[1], "PIT", "COL")
    check("moves: causes add up to the move; injury and goalie named", abs(sum(g for _, g in ex) - 0.10) < 0.006
          and any("X Player (PIT) out" in t for t, _ in ex), str([(t, round(g, 3)) for t, g in ex]))
finally:
    if os.path.exists(_mv_path):
        os.remove(_mv_path)

print("dashboard")
dashboard.OUT = SP + "site/index.html"
import paths; paper.LOG = paths.data("paper_trades.csv")
dashboard.build()
html = open(dashboard.OUT).read()
days = os.listdir(SP + "site/days")
visible = re.sub(r"<style>.*?</style>|<[^>]+>", " ", html, flags=re.S)
check("index + a page per logged day", len(days) == real.date.nunique(), f"{len(days)} day pages")
check("no 'nan' / 'None' shown on the page", not re.search(r"\bnan\b|\bNone\b", visible))
check("header: logo + title + last model run time", re.search("<header class=\"hero\"><h1>" + re.escape(dashboard.BRAND) + r"NHL Total Model</h1>(<div class='lastrun'>.*?</div>)?</header>", html, re.S) is not None
      and (dashboard.last_run() == "" or dashboard.last_run() in html))
# reasoning text: every logged game plus awkward future cases (no line, missing goalie/rating/scores, push, both tired)
nan = float("nan")
row0 = real[real.away_ev.notna()].iloc[0].to_dict()
edge = [{}, dict(bet_total=nan, open_total=nan, flag=False), dict(away_goalie=nan, home_goalie_now=nan, away_gadj=nan),
        dict(away_spd=nan, home_inj=nan), dict(bet_total=6.0, final_total=6.0, away_score=nan, home_score=nan),
        dict(away_b2badj=-0.02, home_b2badj=-0.02), dict(cutoff=nan), dict(away_ev=nan),
        dict(home_goalie="Ty D'<b>Amour (Confirmed)"), dict(away_elim=-0.01, home_elim=0.044),
        dict(away_elim=0.99 * 1.044 - 1, home_elim=0.99 * 1.044 - 1)]
rows = list(real.itertuples()) + [next(pd.DataFrame([{**row0, **x}]).itertuples()) for x in edge]
texts, crash = [], ""
for r in rows:
    try:
        texts.append(re.sub(r"<[^>]+>", "", dashboard.reasoning(r, dashboard._is(r.flag))))
    except Exception as ex:
        crash = f"{r.away}@{r.home}: {type(ex).__name__}: {ex}"
check("reasoning builds for every game and edge case", not crash, crash or f"{len(rows)} games")
check("reasoning never shows nan / None / raw HTML", not any(re.search(r"\bnan\b|\bNone\b|<b>Amour", t) for t in texts))
check("reasoning matches the call", all(t.split(":")[0].replace("🔨 ", "") == dashboard.call(r, dashboard._is(r.flag))
                                        for t, r in zip(texts, rows)))

print("once-a-day stats (offline: the saved MoneyPuck copy + committed files)")
m.STATS_STATUS = SP + "stats_status.json"
now = datetime.datetime.now().astimezone()
def stats_err(at, failed=()):
    json.dump({"at": at.isoformat(timespec="minutes"), "failed": list(failed)}, open(m.STATS_STATUS, "w"))
    try:
        return m.stats_ok() and None
    except Exception as e:
        return str(e)
check("daily stats: a run 5 h ago is fine; a failed run or none for 30+ h is a failure (hourly runs alert)",
      stats_err(now - datetime.timedelta(hours=5)) is None and "failed: MoneyPuck stats" in (stats_err(now, ["MoneyPuck stats"]) or "")
      and "no stats run since" in (stats_err(now - datetime.timedelta(hours=31)) or ""))
season_now = sm.season_of(datetime.date.today())
d_teams, d_goalies, d_skaters, d_meta = m.daily_results(g, season_now)
import store
check("daily results: every team, the recent goalies and the skaters who matter, in Supabase-ready JSON",
      len(d_teams) >= 32 and len(d_goalies) >= 60 and len(d_skaters) >= 300 and d_meta["season"] == season_now
      and json.dumps([store.clean(r) for r in d_teams + d_goalies + d_skaters + [d_meta]], allow_nan=False) is not None,
      f"{len(d_teams)} teams, {len(d_goalies)} goalies, {len(d_skaters)} skaters")
top = max(d_skaters, key=lambda r: -r["gf_if_out"])
check("daily results: the top skater's 'goals if out' is a 5-12% cost (McDavid test range) and goalie skills stay within +-15%",
      -0.12 <= top["gf_if_out"] <= -0.05 and all(abs(r["skill"]) <= 0.15 for r in d_goalies), f"{top['name']} {top['gf_if_out']:+.3f}")
sent.clear()
store.URL, store.KEY = "https://fake.supabase.co", "fake"  # the fake database again (earlier checks switch it off / break it)
store._send = lambda table, rows, on_conflict=None, tries=3: sent.extend((table, store.clean(r)) for r in rows)
store._go = lambda req, table, tries: None  # the replace step's DELETE: nothing is sent
store.save_daily(d_teams, d_goalies, d_skaters, d_meta)
unknown_d = {f"{t}.{k}" for t, r in sent for k in r if k not in cols.get(t, set())}
check("daily results: every field sent exists in supabase/schema.sql (all 4 nhl_daily_* tables written)",
      not unknown_d and {t for t, _ in sent} == {"nhl_daily_teams", "nhl_daily_goalies", "nhl_daily_skaters", "nhl_daily_meta"},
      ", ".join(sorted(unknown_d)))

st_path = SP + "stats_status_dash.json"
def mp_html(**kw):
    json.dump({"latest_game": "2026-11-02", "failed": [], **kw}, open(st_path, "w"))
    return dashboard.stats_status(st_path)
iso = lambda h: (datetime.datetime.now().astimezone() - datetime.timedelta(hours=h)).isoformat(timespec="minutes")
ok_html = mp_html(at=iso(1))
check("header 'MoneyPuck data': ✓ + games through when current; ⚠ + reason when the run failed or is 30+ h old",
      "runok" in ok_html and "games through Mon, Nov 2" in ok_html
      and "Not working: MoneyPuck stats" in mp_html(at=iso(1), failed=["MoneyPuck stats"])
      and "no update for 31 hours" in mp_html(at=iso(31.5)), ok_html[:80])
posted_html = mp_html(at="2026-11-04T09:16-05:00", posted="2026-11-04T07:29-05:00")
check("header 'MoneyPuck data' shows when MoneyPuck posted the data; the run's own time is 'checked'",
      "Wed, Nov 4 · 7:29 AM EST" in posted_html and "checked 9:16 AM" in posted_html, posted_html[:160])

print("morning MoneyPuck wait (simulated clock: nothing really waits)")
from zoneinfo import ZoneInfo
ET_ = ZoneInfo("America/New_York")
clock, seen = {}, []
def mp_sleep(sec):
    clock["t"] += datetime.timedelta(seconds=sec)
def mp_run(posts_at, want=datetime.date(2026, 11, 3)):
    clock["t"], seen[:] = datetime.datetime(2026, 11, 4, 8, 0, tzinfo=ET_), []
    def mp_check():
        seen.append(clock["t"].strftime("%H:%M"))
        return want if posts_at and clock["t"] >= posts_at else datetime.date(2026, 11, 2)
    return m.wait_for_moneypuck(want, datetime.datetime(2026, 11, 4, 11, 10, tzinfo=ET_), mp_check, lambda: clock["t"], mp_sleep)
got = mp_run(datetime.datetime(2026, 11, 4, 8, 25, tzinfo=ET_))
check("morning run: checks every 10 min until MoneyPuck has last night's games (posted 8:25 -> got them at 8:30)",
      got == datetime.date(2026, 11, 3) and seen == ["08:00", "08:10", "08:20", "08:30"], str(seen))
got = mp_run(None)
check("morning run: MoneyPuck never posts -> last check at 11:10, then keeps the old data (20 checks)",
      got == datetime.date(2026, 11, 2) and seen[-1] == "11:10" and len(seen) == 20, f"{len(seen)} checks, last {seen[-1]}")
got = mp_run(None, want=None)
check("morning run: no games last night -> one check, no waiting", seen == ["08:00"])
check("MoneyPuck's Last-Modified shown in Eastern time (the download's log line)",
      m.posted("Wed, 04 Nov 2026 12:29:03 GMT") == "Wed, Nov 4 7:29 AM EST" and m.posted(None) == "at an unknown time",
      m.posted("Wed, 04 Nov 2026 12:29:03 GMT"))

print("run summaries (the last step of every workflow)")
import importlib.util
notes = SP + "run_summary.txt"
os.environ["RUN_SUMMARY"] = notes
health.note("✓ one")
health.note("✗ two")
os.environ.pop("RUN_SUMMARY")
health.note("not written")
check("notes go to $RUN_SUMMARY, only when the workflow sets it; counts read '1 goalie' / '31 goalies'",
      open(notes, encoding="utf-8").read() == "✓ one\n✗ two\n" and health.plural(1, "goalie") == "1 goalie" and health.plural(31, "goalie") == "31 goalies")
_spec = importlib.util.spec_from_file_location("summary", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "scripts", "summary.py"))
summary = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(summary)
env = {"RUN_SUMMARY": notes, "JOB_STATUS": "success", "STARTED_BY": "hourly",
       "STEPS": json.dumps({"rebuild-dashboard": {"outcome": "success", "conclusion": "success"}})}
text, md = summary.summary("Model run", env)
ok = ("Job:        Model run" in text and "the keeper (hourly slot)" in text and "  ✓ one" in text and "  ✗ two" in text
      and "FINISHED, WITH PROBLEMS" in text and "- ✗ two" in md and "FINISHED, WITH PROBLEMS" in md)
check("summary: the job, what started it, every line, and the result (a ✗ line -> finished, with problems)",
      ok, "" if ok else text)  # the sample summary only when the check fails: it must never look like this run's own result
env.update(JOB_STATUS="failure", STARTED_BY="manual", GITHUB_TRIGGERING_ACTOR="Prezbo8", STEPS=json.dumps({
    "rebuild-dashboard": {"outcome": "failure", "conclusion": "failure"},
    "save-moneypuck-copy": {"outcome": "failure", "conclusion": "success"}, "settle-bets": {"outcome": "skipped", "conclusion": "skipped"}}))
text, md = summary.summary("Model run", env)
ok = "✗ FAILED" in text and "Failed step: rebuild dashboard, save moneypuck copy (ignored)" in text and "a manual run (Prezbo8)" in text
check("summary: a failed run names its failed steps (continue-on-error ones 'ignored'); a manual run says who",
      ok, "" if ok else text)

print("paper record + network calls")
cb = dashboard.closing_bets(real)
check("record tiles cover every flagged pick (SLAM + 1U + PASS + AVOID = the record)",
      {dashboard.call(r, True) for r in cb.itertuples()} <= set(dashboard.RECORD_CALLS), str(dashboard.RECORD_CALLS))
sl = cb[[dashboard.call(r, True) in ("SLAM", "1U") for r in cb.itertuples()]]
tr_ = dashboard.team_over_rows(sl) if len(sl) else None
check("Team over records: SLAM + 1U by team counts each pick for both teams (units = 2x the SLAM + 1U record)",
      tr_ is None or (tr_.n.sum() == 2 * len(sl) and abs(tr_.units.sum() - 2 * sl.units.sum()) < 1e-9),
      "" if tr_ is None else f"{tr_.n.sum()} vs {2 * len(sl)}")
fake_t = pd.DataFrame({"team": list(dashboard.TEAMS)[:32], "n": 10, "o": 5, "u": 5, "p": 0, "over": .5,
                       "units": [32 - i for i in range(32)], "vs": 0.0})
tb = dashboard.team_over_table(fake_t, "Games")
tiers = re.findall(r"<tr class='tor-row t-(\w+)'", tb)
check("Team over records: every team shown, rows shaded by fifths of the graded column (best = great, worst = trash, ties share)",
      len(tiers) == 32 and "hidden" not in tb and tiers[0] == "great" and tiers[-1] == "trash"
      and [tiers.count(t) for t in ("great", "good", "mid", "bad", "trash")] == [7, 6, 7, 6, 6]
      and dashboard.team_tiers(pd.Series([1, 1, 0])) == ["great", "great", "bad"] and "data-sort='4'" in tb, str(tiers))
t7 = dashboard.team_7_rows(pd.DataFrame({"away": ["A", "A", "B"], "home": ["B", "C", "C"], "final_total": [7, 5, 9],
                                          "close_total": [5.5, 6.5, 6.0]}))
check("Team over records: games over 6.5 = 7+ goals whatever the line (A 1-1, B 2-0, C 1-1; best % first)",
      t7.set_index("team")[["o", "u"]].to_dict("index") == {"A": {"o": 1, "u": 1}, "B": {"o": 2, "u": 0}, "C": {"o": 1, "u": 1}}
      and t7.team.iloc[0] == "B", t7.to_string())
shutil.copy(paths.data("paper_trades.csv"), SP + "real_log.csv")
paper.LOG, os.environ["RUN_SUMMARY"] = SP + "real_log.csv", SP + "report_summary.txt"
with contextlib.redirect_stdout(io.StringIO()):
    paper.report()
os.environ.pop("RUN_SUMMARY")
rep = open(SP + "report_summary.txt", encoding="utf-8").read()
want = f"{(cb.res == 'W').sum()}-{(cb.res == 'L').sum()}-{(cb.res == 'P').sum()}"
check("the daily Report's paper record is the dashboard's (closing line), not the first-logged bets",
      f"Paper record (closing line, as on the dashboard): {want} " in rep and f"{cb.units.sum():+.2f}u" in rep, rep.strip())
rl = paper.read_log()
rec_before = dashboard.closing_bets(rl)
changed = paper.recheck_closes(rl)
rec_after = dashboard.closing_bets(rl)
odd = rl[rl.final_total.notna() & rl.close_total.notna() & rl.flag & ~rl.close_total.isin([6.0, 6.5])]
rec_line = lambda b: f"{(b.res == 'W').sum()}-{(b.res == 'L').sum()}-{(b.res == 'P').sum()} {b.units.sum():+.2f}u"
check("closing lines on the real log: every settled game checked; the record is graded only at 6 / 6.5 closes",
      rl[rl.final_total.notna() & rl.close_total.notna()].close_src.notna().all() and rec_after.close_total.isin([6.0, 6.5]).all(),
      f"replaced: {changed or 'none'} | flagged games not at 6/6.5: {[f'{r.away}@{r.home} {r.date} {r.close_total:g}' for r in odd.itertuples()] or 'none'}"
      f" | record before (old closes) {rec_line(rec_before)}, after {rec_line(rec_after)}")
ds = pd.DataFrame([{**row0, "date": "2026-10-20", "proj": 5.0, "proj_now": 7.0, "bet_total": 5.5, "bet_total_now": 6.5,
                    "close_total": 6.5, "final_total": 6.0, "away_score": 3.0, "home_score": 3.0}])
ds_line = dashboard.day_summary(ds)
check("day summary: uses the last pre-game projection and the closing line (not the first-logged ones)",
      "projected 7.0" in ds_line and "0 of 1</b> went over the closing line" in ds_line, ds_line)
_tb = dashboard.tracked_bets(real)
check("tracked records: each side needs only its own closing price (a game with no under price still counts as an over pick)",
      _tb[_tb.side == "u"].close_under.notna().all() and _tb[_tb.side == "o"].close_over.notna().all(),
      f"{int((_tb.side == 'o').sum())} over rows ({int(((_tb.side == 'o') & _tb.close_under.isna()).sum())} without an under price), "
      f"{int((_tb.side == 'u').sum())} under rows")
_rec = dashboard.record(real)
_cb = dashboard.closing_bets(real)
_bt = _cb[[dashboard.call(r, True) in ("SLAM", "1U") for r in _cb.itertuples()]]
_want = f"{(_bt.res == 'W').sum()}-{(_bt.res == 'L').sum()}-{(_bt.res == 'P').sum()}"
check("record: a 'Bets · SLAM + 1U' tile with the SLAM + 1U record and units, and the flagged-picks tile counts picks closed off 6/6.5",
      "Bets · SLAM + 1U" in _rec and f">{_want}<" in _rec and f"{_bt.units.sum():+.2f}u" in _rec and "closed off 6/6.5" in _rec,
      f"bets {_want} {_bt.units.sum():+.2f}u")
calls_of = lambda d: [dashboard.call(r, True) for r in dashboard.closing_bets(d).itertuples()]
before = calls_of(paper.read_log())  # on the real log's copy
paper.fill_calls()
saved = paper.read_log()
_ev = dashboard.TIERS["ev"]
dashboard.TIERS["ev"] = (9.0, 9.0, 9.0, 9.0)  # nobody is good at 5v5 any more: recomputed calls would all change
moved = calls_of(saved)
dashboard.TIERS["ev"] = _ev
check("calls are saved: filling in old rows changes no call, every row has one, and a later tier change can't rewrite them",
      before == calls_of(saved) == moved and saved.call.notna().all() and saved.call_now.notna().all(),
      f"{before} / {moved}")
def no_timeout(path):
    """'file:line' of every urlopen( call whose arguments have no timeout= (it would wait forever on a stuck server)."""
    s_, out, i = open(path, encoding="utf-8").read(), [], 0
    while (i := s_.find("urlopen(", i)) >= 0:
        j, depth = i + len("urlopen("), 1
        while depth and j < len(s_):
            depth += {"(": 1, ")": -1}.get(s_[j], 0)
            j += 1
        if "timeout" not in s_[i:j]:
            out.append(f"{os.path.basename(path)}:{s_.count(chr(10), 0, i) + 1}")
        i = j
    return out
_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
hung = [x for f in sorted(glob.glob(_root + "/src/*.py") + glob.glob(_root + "/.github/scripts/*.py")) for x in no_timeout(f)]
check("every network call has a timeout (one without can hang a run until GitHub stops it at 45 min)", not hung, ", ".join(hung))

print("game notes (src/notes.py template)")
import notes
nf = {"game": "OTT @ BUF", "call": "PASS", "projected_total": "6.67", "line": "6.5", "chance_of_7_plus_goals": "53%",
      "over_flag_needs": "both teams 3.10+ projected goals and a line of 6 or 6.5",
      "how_calls_like_this_did_2021_26": "Flagged games like this went over only 47% of the time in 2021-26.",
      "why_this_call": "PASS: both teams project at least 3.10 goals (OTT 3.30, BUF 3.38), but neither is great at 5-on-5.",
      "teams": {"OTT": {"record": "9-6-1", "last10_record": "4-5-1", "streak": "L1", "projected_goals": "3.30", "vs_an_average_team": "+0.13",
                        "five_on_five": {"rating": "good", "projected_goals": "2.12", "attack": {"goals_a_game": "2.20", "rank": 11},
                                         "opponent_defense": {"goals_allowed_a_game": "2.15", "rank": 17}},
                        "power_play": {"rating": "great", "projected_goals": "0.67", "attack": {"goals_a_game": "0.70", "rank": 12},
                                       "opponent_penalty_kill": {"goals_allowed_a_game": "0.66", "rank": 22}},
                        "goalie_faced": "Colten Ellis (BUF's goalie): an OK goalie, grade 35, -1.0% to OTT's goals",
                        "goalie_faced_numbers": {"this_season": "6 games, 17 goals allowed on 16.4 expected: 0.6 more than expected (worse)"},
                        "pushing_up": ["5-on-5 matchup +0.09 (its attack ranks #11 of 32, BUF's defense #17)"],
                        "holding_back": ["Colten Ellis in goal -0.03 (an OK goalie, grade 35, -1.0%)"], "players_out": [],
                        "team_rankings": {"total_offense_rank": 6, "total_defense_rank": 3, "offense_stats": "Goals 3.39 (#8), xG 3.20 (#5)",
                                          "defense_allowed_stats": "Goals 2.70 (#4)"},
                        "form_by_window": {"season": {"rank": 5, "net": "+0.45", "scoring": "+0.30", "allowing": "+0.15", "finishing": "+0.10",
                                                      "goaltending": "+0.05", "games": 16},
                                           "last_30_days": "same games as the season", "last_14_days": {"rank": 15, "net": "-0.05", "games": 7},
                                           "last_7_days": {"rank": 19, "net": "-0.20", "games": 3}}},
                "BUF": {"record": "7-4-3", "last10_record": "7-2-1", "streak": "W4", "projected_goals": "3.38", "vs_an_average_team": "+0.21",
                        "five_on_five": {"rating": "bad", "projected_goals": "1.90", "attack": {"goals_a_game": "2.05", "rank": 9},
                                         "opponent_defense": {"goals_allowed_a_game": "2.01", "rank": 2}},
                        "power_play": {"rating": "good", "projected_goals": "0.61", "attack": {"goals_a_game": "0.55", "rank": 20},
                                       "opponent_penalty_kill": {"goals_allowed_a_game": "0.60", "rank": 21}},
                        "goalie_faced": "Samuel Ersson (OTT's goalie): a Trash goalie, grade 1, +6.8% to BUF's goals",
                        "goalie_faced_numbers": {"this_season": "8 games, 25 goals allowed on 21.3 expected: 3.7 more than expected (worse)",
                                                 "last_5_games": "5 games, 14 goals allowed on 11.5 expected: 2.5 more than expected (worse)",
                                                 "means": "he has been worse than expected, allowing 2.5 more goals than expected: easier for BUF to score"},
                        "pushing_up": ["Samuel Ersson in goal +0.21 (a Trash goalie, grade 1, +6.8%)"],
                        "holding_back": ["5-on-5 matchup -0.14 (its attack ranks #9 of 32, OTT's defense #2)"], "players_out": [],
                        "team_rankings": {"total_offense_rank": 10, "total_defense_rank": 14, "offense_stats": "Goals 3.25 (#10), HD 9.8 (#7)",
                                          "defense_allowed_stats": "Goals 3.05 (#18)"},
                        "form_by_window": {"season": {"rank": 13, "net": "+0.10", "games": 14}, "last_30_days": "same games as the season",
                                           "last_14_days": {"rank": 4, "net": "+0.60", "games": 7}, "last_7_days": {"rank": 2, "net": "+0.85", "games": 3}}}}}
note = notes.write(nf)
nums = lambda t: sorted(re.findall(r"(?<![\w.])[+\-−]?\d+(?:\.\d+)?(?:-\d+){0,2}%?", t))
fact_text = json.dumps(nf)
stray = [x for x in nums(note) if x not in fact_text and x not in ("5", "7", "10")]
check("game notes: the template says the call, the line, the projected total and chance of 7+, both teams' records, last 10, "
      "projected goals, 5-on-5 / power play with ranks and the goalie each shoots at, opens on the most unusual fact "
      "(BUF's W4 streak) and uses only the model's numbers",
      all(x in note for x in ("PASS", "6.5", "6.67", "53%", "9-6-1", "4-5-1", "7-4-3", "7-2-1", "3.30", "3.38", "#11 attack",
                              "BUF's #22 penalty kill", "Samuel Ersson", "Colten Ellis", "allowed 14 goals on 11.5 expected"))
      and note.startswith("Buffalo") and "4" in note.split(".")[0] and not stray and "cutoff" not in note,
      f"stray {stray}: {note}")
from collections import Counter
reasons = [notes.plain(t).split(" At 5-on-5,")[0] for t in texts if "no full reasoning" not in t and "not available" not in t]
plain_r = [notes.plain_reason(x) for x in reasons]
left = [p for p in plain_r if re.search(r"cutoff|high-scoring|\bslam\b", p)]
check("game notes: the model's reason is in plain words (no 'cutoff' / 'high-scoring'), same numbers, every logged game",
      not left and all(nums(a) == nums(b) for a, b in zip(reasons, plain_r)),
      left[0] if left else f"{len(reasons)} games: " + ", ".join(f"{c} {n}" for c, n in sorted(Counter(x.split(':')[0] for x in reasons).items())))
fx_crash, fx_n, unowned = "", 0, []
for r in dashboard.current(real).itertuples():
    try:
        fx = notes.facts(r, dashboard._is(r.flag), {})
        if fx:
            json.dumps(fx); notes.colors(fx); notes.leads(fx); notes.write(fx)
            fx_n += 1
            unowned += [f"{r.away}@{r.home}: {x['goalie_faced']}" for t, x in fx["teams"].items()  # whose goalie, for each team
                        if f"({r.home if t == r.away else r.away}'s goalie)" not in x["goalie_faced"]]
    except Exception as ex:
        fx_crash = f"{r.away}@{r.home} {r.date}: {type(ex).__name__}: {ex}"
check("game notes: the fact sheet (matchup ranks, Team rankings, Form windows, goalies named with the team they play for) "
      "and the note build for every logged game", not fx_crash and fx_n > 0 and not unowned, fx_crash or (unowned[:1] or [f"{fx_n} games"])[0])
def shown(**x):  # a real logged game, moved to another date / result in memory only
    r = next(pd.DataFrame([{**row0, **x}]).itertuples())
    return dashboard.game_notes(r, dashboard._is(r.flag))
today_s = datetime.date.today().isoformat()
note_shown = {"today": "ai-note" in shown(date=today_s, final_total=nan),
              "past day": "ai-note" in shown(date=(datetime.date.today() - datetime.timedelta(days=1)).isoformat(), final_total=nan),
              "today, final": "ai-note" in shown(date=today_s, final_total=6.0, away_score=3.0, home_score=3.0)}
check("game notes: shown for today's games until they're final (past days and finished games: the breakdown)",
      note_shown == {"today": True, "past day": False, "today, final": False}, str(note_shown))
hcols = notes.colors(nf)
chips = notes.colorize("BUF gets +0.21 from Ersson, loses -0.14, 5-on-5 at 2.12, a 53% chance, 7-2-1 <b> (6.55), "
                       "its #11 attack, the OTT #2 defense, net +0.85", hcols)
check("game notes: numbers get the dashboard's colors (breakdown tiers, matchup ranks, Form numbers, last 10 hot / cold); "
      "a rank meaning two things stays plain; text escaped, no partial matches",
      "<span class='nv t-great'>+0.21</span>" in chips and "<span class='nv t-trash'>-0.14</span>" in chips and "<span class='nv t-good'>2.12</span>" in chips
      and "<span class='nv t-good'>53%</span>" in chips and "<span class='nv hot'>7-2-1</span>" in chips and "<span class='nv t-good'>#11</span>" in chips
      and "the OTT #2 defense" in chips and "<span class='nv t-great'>+0.85</span>" in chips and "&lt;b&gt;" in chips and "(6.55)" in chips, chips)
_cities = {t: notes._name(t) for t in ("TOR", "CBJ", "DET", "VGK", "NYR", "STL", "BUF", "UTA")}
check("game notes: team names become cities (two-word nicknames like Maple Leafs too)",
      _cities == {"TOR": "Toronto", "CBJ": "Columbus", "DET": "Detroit", "VGK": "Vegas", "NYR": "New York", "STL": "St. Louis",
                  "BUF": "Buffalo", "UTA": "Utah"}, str(_cities))
_slam = {**nf, "call": "SLAM", "why_this_call": "🔨 SLAM: both teams project at least 3.10 goals (OTT 3.30, BUF 3.38) and both are good at 5-on-5."}
_sn = notes.write(_slam)
check("game notes: a SLAM note drops the '🔨 SLAM:' label from the reason (as 'PASS:' is dropped)",
      "SLAM:" not in _sn and "Both teams project at least 3.10" in _sn, _sn[:300])
check("game notes: the lead is the game's most unusual fact", "streak (W4)" in max(notes.leads(nf))[2], max(notes.leads(nf))[2])

print("early goalies, ESPN fallback, last game's lineup")
import model as _m, injuries as _inj
_yd = "2026-11-08"
_log0 = paper.LOG
paper.LOG = SP + "b2b_log.csv"
pd.DataFrame([{"date": _yd, "away": "DAL", "home": "COL", "away_goalie_actual": "J. Oettinger", "home_goalie_actual": "M. Blackwood"}]
             ).reindex(columns=paper.COLS).to_csv(paper.LOG, index=False)
_starts = pd.DataFrame({"team": ["DAL"] * 6 + ["COL"] * 2, "playerId": [1, 1, 1, 2, 2, 1, 3, 3], "started": 1,
                        "gameId": range(8), "name": ["Jake Oettinger"] * 3 + ["Casey DeSmith"] * 2 + ["Jake Oettinger", "Mackenzie Blackwood", "Mackenzie Blackwood"]})
_calls = {"DAL": ("Jake Oettinger", "Confirmed", "DailyFaceoff: ✓ (confirmed)", 1),
          "COL": ("Scott Wedgewood", "Confirmed", "", 4), "BOS": ("Jeremy Swayman", "Confirmed", "", 5)}
_out = _m.rest_b2b_starters(_calls, {"DAL", "COL", "BOS"}, _yd, _starts)
paper.LOG = _log0
check("early runs: a back-to-back team 'confirmed' with YESTERDAY's starter gets its backup (Projected); a different goalie, "
      "or a team with no game yesterday in the log, is left alone",
      _out["DAL"][:2] == ("Casey DeSmith", "Projected") and _out["DAL"][3] == 2 and "started yesterday" in _out["DAL"][2]
      and _out["COL"] == _calls["COL"] and _out["BOS"] == _calls["BOS"], str(_out))
_inj.LAST_GOOD = SP + "injuries_last.json"
_t0 = pd.Timestamp("2026-11-09 18:00", tz="UTC")
_ok = _inj.fetch_or_last(lambda: [{"team": "DAL", "name": "X", "status": "Out"}], _t0)
def _down():
    raise OSError("espn down")
_late = _inj.fetch_or_last(_down, _t0 + pd.Timedelta(hours=2))
try:
    _inj.fetch_or_last(_down, _t0 + pd.Timedelta(hours=7)); _stale = "no error"
except OSError:
    _stale = "raised"
check("ESPN injuries: a good list is saved; if ESPN fails, the last list is used for up to 6 hours (with a note), then the "
      "failure stands", _ok[1] is None and _late[0] == _ok[0] and "2.0 h ago" in (_late[1] or "") and _stale == "raised",
      f"{_late} / {_stale}")
_lu = {"DAL": {"missing": [(1, "Scratch Guy", "not in lineup"), (2, "Hurt Guy", "IR (DailyFaceoff)")], "gtd": [], "source": "Last Game"}}
_merged = _inj.merge_lineups([], _lu)
_lu["DAL"]["source"] = "Projected Lineup"
_merged2 = _inj.merge_lineups([], _lu)
check("lineups: while DailyFaceoff still shows LAST game's lineup only IR players count as out (scratches skipped)",
      [r["name"] for r in _merged] == ["Hurt Guy"] and [r["name"] for r in _merged2] == ["Scratch Guy", "Hurt Guy"],
      f"{[r['name'] for r in _merged]} / {[r['name'] for r in _merged2]}")

import books as _bk
check("Best over: only the owner's books (DraftKings, FanDuel, BetRivers, BetMGM, Caesars)",
      all(_bk.mine(b) for b in ("DK NJ", "FanDuel NJ", "BetRivers NJ", "BetMGM NJ", "Caesars NJ"))
      and not any(_bk.mine(b) for b in ("bet365 NJ", "Parx", "Bovada", "Kalshi", "Parx NJ")))
_day = real[real.date == real[real.away_ev.notna()].date.max()].copy()
_plain = dashboard.day_table(_day)
for c in ("home_elim", "home_elim_now"):
    _day.loc[_day.index[0], c] = 0.044
_late = dashboard.day_table(_day)
check("Elim column: only on days with an eliminated team (tooltip, 8 breakdown columns on desktop and phone, the +4.4% shown)",
      ">Elim<" not in _plain and "colspan='7'>Projection breakdown" in _plain and _late.count(">Elim<") >= 2
      and "colspan='8'>Projection breakdown" in _late and "+4.4%" in _late, f"{_plain.count('>Elim<')} / {_late.count('>Elim<')}")
_dsrc = open(dashboard.__file__, encoding="utf-8").read()
_dy = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows", "daily.yml"), encoding="utf-8").read()
_cp = _dy.split("- name: Commit and push results", 1)[1].split("- name:", 1)[0]
check("daily.yml: a run whose dashboard build failed pushes its results but not a fresh run status (so the run alert still "
      "counts it as failed), undone before anything is committed",
      "steps.rebuild-dashboard.outcome }}\" != \"success\"" in _cp and "git checkout HEAD -- data/last_run_status.json" in _cp
      and _cp.index("git checkout HEAD -- data/last_run_status.json") < _cp.index("git commit"), _cp[:120])
check("site: the stale-run warning uses 2.5 h in game hours and 12 h overnight; the backtest call rates say how their tier cutoffs were cut",
      "? 2.5 : 12" in _dsrc and all("cut only from the two seasons before" in dashboard.CALL_HISTORY[c] for c in dashboard.CALL_HISTORY))

print("no look-ahead (the backtest projects every game from earlier games only)")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "lib"))
import history
_g = sm.load_split()
_cut = 20240115  # mid 2023-24; anything after 2020-21 (that season's league averages warm the model up)
_full = sm.walk_split(_g, known_starters=False)
_part = sm.walk_split(_g[_g.gameDate < _cut], known_starters=False)
_a = _full[_full.gameDate < _cut].set_index("gameId")
_b = _part.set_index("gameId").reindex(_a.index)
_d = (_a[["lam_h", "lam_a"]] - _b[["lam_h", "lam_a"]]).abs().max(axis=1)
_fa = history.flagged(_full).set_index("gameId").both.reindex(_a.index).fillna(False)  # 2020-21: no flags (no season before)
_fb = history.flagged(_part).set_index("gameId").both.reindex(_a.index).fillna(False)
_first = _d[_d > 1e-9].index[:1].tolist() or _a.index[(_fa != _fb).values][:1].tolist()
check(f"no look-ahead: every game before {_cut} gets the same projection and flag with all later games removed "
      f"({len(_a)} games, 2020-21 to mid 2023-24)",
      _b.lam_h.notna().all() and _d.max() < 1e-9 and (_fa == _fb).all(),
      f"max difference {_d.max():.2e}; first game that changed: {_first} "
      + (str(_a.loc[_first[0], ['gameDate', 'home', 'away']].to_dict()) if _first else ""))

_lvl = {int(k): v for k, v in (_full.groupby("season").proj.mean() - _full.groupby("season").total.mean()).items()}
_done = {k: v for k, v in _lvl.items() if k < max(_lvl)}  # finished seasons (the current one is partial)
check("season level: every finished season's mean projected total is within 0.3 goals of its mean actual goals",
      all(abs(v) <= 0.3 for v in _done.values()), ", ".join(f"{k}-{str(k + 1)[2:]} {v:+.3f}" for k, v in _done.items()))
import judge
_same = judge.noise(_full, _full, _g, n=50)
_worse = judge.noise(_full, _full.assign(lam_h=_full.lam_h * 1.15, lam_a=_full.lam_a * 1.15), _g, n=50)
check("error bars: a model against itself differs by exactly 0 everywhere ('~'); projections 15% too high are worse "
      "beyond noise on team-goal deviance ('x')",
      all(v == (0.0, 0.0, 0.0) for v in _same.values()) and _worse["dev 21-23"][1] > 0 and _worse["dev 23-26"][1] > 0
      and "x" in judge.row("t", judge.scorecard(_full, _g), 4, ci=_worse).split()[1],
      f"{_worse['dev 21-23']} {_worse['dev 23-26']}")
_bad = [x for x in history.bad_lines() if x[0] >= 20200801 and not any(pd.isna(v) for v in x[4:])]  # 2020-21 on, real prices
_fl = history.flagged(_full)
_fl = set(zip(_fl[_fl.both].gameDate, _fl[_fl.both].away, _fl[_fl.both].home))
_graded = history.lines()
_left = [pre for pre in ("open", "close") if not history._sane(_graded, pre).all()]
check("historical lines: every open / close the backtest grades is a pre-game line (impossible prices dropped)",
      not _left and len(_bad) < 200,
      f"{len(_bad)} dropped, {sum((d, a, h) in _fl for d, a, h, *_ in _bad)} of them flagged games: "
      + "; ".join(f"{d} {a}@{h} {p} {t:g} {o:+.0f}/{u:+.0f}{' FLAGGED' if (d, a, h) in _fl else ''}"
                  for d, a, h, p, t, o, u in _bad))

_n = {"k": 0}
def _reset():
    _n["k"] += 1
    raise ConnectionResetError(104, "Connection reset by peer")
_sk = len(skipped)
_got = live("(self-test) a site that keeps resetting", _reset, tries=2, wait=0, quiet=True)
_tries = _n["k"]
skipped.pop()  # the self-test's own skip doesn't count
from urllib.error import HTTPError as _HTTPError
try:
    live("(self-test) a changed API", lambda: (_ for _ in ()).throw(_HTTPError("u", 404, "Not Found", None, None)), tries=1)
    _api = "skipped"
except _HTTPError:
    _api = "failed"
check("live-site checks: a connection reset is retried then SKIPPED (not a failure); a 404 (changed API) still fails",
      _got is None and _tries == 2 and len(skipped) == _sk and _api == "failed", f"{_got} {_tries} {_api}")

_gs, _gg, _get = goalies.STARTS, goalies.GOALIE_GAMES, goalies.get
goalies.STARTS, goalies.GOALIE_GAMES = SP + "starts.csv", SP + "goalie_games.csv"
pd.DataFrame({"season": 2026, "gameId": range(100), "team": "BOS", "playerId": 1, "name": "A", "started": 1}).to_csv(goalies.STARTS, index=False)
pd.DataFrame({"playerId": 1, "season": 2026, "gameId": range(100), "gameDate": 0, "name": "A", "xGoals": 1.0, "goals": 1}).to_csv(goalies.GOALIE_GAMES, index=False)
goalies.get = lambda url, tries=4: json.dumps({"data": []}).encode()  # the feed answers, with nothing
try:
    goalies.refresh([2026]); _kept = len(pd.read_csv(goalies.STARTS))
finally:
    goalies.STARTS, goalies.GOALIE_GAMES, goalies.get = _gs, _gg, _get
_short = health._results.pop("NHL goalie starts 2026", None)
check("goalie starts: an empty answer from the NHL feed keeps the saved season instead of wiping it, and counts as a "
      "failing source (alert; Nov 20 - Dec 16 2026 a 100-row answer only left a note and froze the starts at Nov 19)",
      _kept == 100 and "returned 0 rows" in (_short or ""), f"{_kept} rows kept; {_short}")
_urls = []
def _pages(url, tries=4):  # a fake feed with 250 goalie games, 100 a page
    _urls.append(url); first = int(re.search(r"start=(\d+)", url).group(1))
    return json.dumps({"total": 250, "data": [{"gameId": i} for i in range(first, min(first + 100, 250))]}).encode()
goalies.get = _pages
try:
    _log = goalies.season_log("20262027")
finally:
    goalies.get = _get
check("goalie starts: reads the NHL feed 100 rows a page, with the sort + factCayenneExp it requires since Dec 17 2026",
      [r["gameId"] for r in _log] == list(range(250)) and len(_urls) == 3
      and all("limit=100" in u and "sort=" in u and "factCayenneExp=" in u and "seasonId%3C=20262027" in u for u in _urls),
      f"{len(_log)} rows in {len(_urls)} pages")

# data freshness (model.stale_inputs): 4 games on 3 nights, the last night (Dec 3) may still lag
import speed as _speed
_files = goalies.STARTS, goalies.GOALIE_GAMES, players.SKATERS, _speed.SPEED
goalies.STARTS, goalies.GOALIE_GAMES, players.SKATERS, _speed.SPEED = (SP + "fr_starts.csv", SP + "fr_gg.csv", SP + "fr_sk.csv",
                                                                     SP + "fr_speed.csv")
_games = pd.DataFrame({"season": 2026, "gameId": [1, 2, 3, 4], "gameDate": [20261201, 20261201, 20261202, 20261203],
                       "home": "BOS", "away": "NYR"})
def _fresh(drop_starts=(), drop_gg=(), skater_games=4, speed_teams=("BOS", "NYR")):
    pd.DataFrame({"season": 2025, "team": list(speed_teams)}).to_csv(_speed.SPEED, index=False)
    st = pd.DataFrame([(2026, gid, t, p, "G", 1) for gid in range(1, 5) for t, p in (("BOS", 10), ("NYR", 20)) if gid not in drop_starts],
                      columns=["season", "gameId", "team", "playerId", "name", "started"])
    st.to_csv(goalies.STARTS, index=False)
    pd.DataFrame([(p, 2026, gid, 0, "G", 1.0, 1) for gid in range(1, 5) for p in (10, 20) if (p, gid) not in drop_gg],
                 columns=["playerId", "season", "gameId", "gameDate", "name", "xGoals", "goals"]).to_csv(goalies.GOALIE_GAMES, index=False)
    pd.DataFrame({"season": 2026, "games_played": [36 * skater_games]}).to_csv(players.SKATERS, index=False)  # / 36 = games
    return m.stale_inputs(_games, 2026)
try:
    _ok, _late = _fresh(), _fresh(drop_starts=[4], drop_gg=[(10, 4)], skater_games=3)
    _starts, _gg, _sk = _fresh(drop_starts=[3, 4]), _fresh(drop_gg=[(20, 2)]), _fresh(skater_games=0.5)
    _short = _fresh(skater_games=1.5)  # last night lagging AND a season of 17-skater games (2020-21: 1.44 short)
    _spd = _fresh(speed_teams=("BOS",))
finally:
    goalies.STARTS, goalies.GOALIE_GAMES, players.SKATERS, _speed.SPEED = _files
check("data freshness: all inputs cover every game -> no problem; only last night's starts / goalie stats / skater "
      "games missing -> no problem (a feed a few minutes late)", _ok == {} and _late == {}, f"{_ok} {_late}")
check("data freshness: an older game without its 2 starting goalies -> 'Goalie starts out of date' (Nov 20 - Dec 16 2026 "
      "the starts stayed at Nov 19 and every run said it worked)",
      list(_starts) == ["Goalie starts out of date"] and "1 of 3 games" in _starts["Goalie starts out of date"], str(_starts))
check("data freshness: an older goalie game without MoneyPuck stats -> 'Goalie stats out of date'; skater totals short of "
      "the games before last night -> 'Skater stats out of date'",
      list(_gg) == ["Goalie stats out of date"] and list(_sk) == ["Skater stats out of date"], f"{_gg} {_sk}")
check("data freshness: skater totals up to 2 games short of the games before last night -> no problem (teams dressing "
      "17 skaters leave whole seasons short: 2020-26 by 0.2-1.4 games); 2.5 short -> 'Skater stats out of date'",
      _short == {} and "the team file has 3 before last night" in _sk.get("Skater stats out of date", ""),
      f"{_short} {_sk}")
check("data freshness: a team of the season without last season's speed -> 'Team speed out of date'",
      _spd == {"Team speed out of date": "no 2025-26 speed for NYR"}, str(_spd))

# hourly self-check (selfcheck.run): what the runs produced, from the paper log
import selfcheck
_now = pd.Timestamp("2026-12-17 20:00", tz="UTC")
_ALL3 = "DailyFaceoff: ✓ (confirmed); Rotowire: ✓ (confirmed); GoaliePost: ✓ (confirmed)"
_NO_GP = "DailyFaceoff: ✓ (confirmed); Rotowire: Joe Other (likely)"
def _g(hours_ago, final=6.0, actual="A Goalie", src=_ALL3, lineup="Walt Ruff Dec 16 6:40 PM", date="2026-12-16"):
    # updated_at = the run that last saved the row: 15 min before puck drop (the pre-game run), Eastern like the real log
    return {"date": date, "away": "AAA", "home": "BBB", "start_utc": (_now - pd.Timedelta(hours=hours_ago)).isoformat(),
            "final_total": final, "away_goalie_actual": actual, "home_goalie_actual": actual,
            "away_goalie_src": src, "home_goalie_src": src, "away_lineup": lineup, "home_lineup": lineup,
            "updated_at": (_now - pd.Timedelta(hours=hours_ago, minutes=15)).tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M")}
_sc = lambda *games: selfcheck.run(pd.DataFrame(list(games)), _now)
_four = [_g(h) for h in (6, 8, 10, 12)]   # 4 settled games in the last day = 8 teams
check("self-check: a clean log -> no problem; a game not started yet needs no score / starters",
      _sc(*_four, _g(-3, final=None, actual=None)) == {}, str(_sc(*_four, _g(-3, final=None, actual=None))))
check("self-check: a game started 6+ h ago with no final score -> 'Results not settled' (5 h: not yet)",
      list(_sc(*_four, _g(7, final=None))) == ["Results not settled"] and _sc(*_four, _g(5, final=None)) == {})
_today = _sc(*_four, _g(7, final=None, date="2026-12-17"))
check("self-check: TODAY's game started 6+ h ago (8 AM start, 3 PM now) with no final score -> no problem: every run "
      "settles only the games from before today, so it waits for the 12:01 AM run (Dec 18-20 2026 false alarms)",
      _today == {}, str(_today))
check("self-check: a game started 4+ h ago with no actual starter -> 'Actual starters not recorded' (3 h, or older than "
      "the 7-day retry window: no)", list(_sc(*_four, _g(5, actual=None))) == ["Actual starters not recorded"]
      and _sc(*_four, _g(3, actual=None)) == {} and _sc(*_four, _g(200, actual=None)) == {})
_gp3, _gp2 = _sc(*[_g(h, src=_NO_GP) for h in (6, 8, 10)], _g(12)), _sc(*[_g(h, src=_NO_GP) for h in (6, 8)], *[_g(h) for h in (10, 12)])
check("self-check: a goalie source naming a starter for under half the teams of the last day -> '<source> goalies "
      "incomplete' (exactly half: no; under 3 games: not judged)",
      list(_gp3) == ["GoaliePost goalies incomplete"] and "2 of the 8" in _gp3["GoaliePost goalies incomplete"]
      and _gp2 == {} and _sc(*[_g(h, src=_NO_GP) for h in (6, 8)]) == {}, f"{_gp3} {_gp2}")
check("self-check: a team no source named a starter for -> 'Starting goalie unknown at puck drop'",
      list(_sc(*_four[:3], _g(12, src=None))) == ["Starting goalie unknown at puck drop"], str(_sc(*_four[:3], _g(12, src=None))))
_old = "last game's lineup (--)"
check("self-check: 3 in 4 teams of the last day on last game's lineup -> 'DailyFaceoff lineups out of date' (half: no)",
      list(_sc(*[_g(h, lineup=_old) for h in (6, 8, 10)], _g(12))) == ["DailyFaceoff lineups out of date"]
      and _sc(*[_g(h, lineup=_old) for h in (6, 8)], *[_g(h) for h in (10, 12)]) == {})
_one = (_sc(*[_g(6, src=_NO_GP)] * 3, _g(12)), _sc(*[_g(6, lineup=_old)] * 3, _g(12)))
_two = _sc(_g(6, src=_NO_GP), _g(6, src=_NO_GP), _g(7, src=_NO_GP), _g(12))
check("self-check: the same gaps all saved by ONE run (one slate's pre-game run while DailyFaceoff refused GitHub) -> no "
      "problem; saved by runs an hour apart -> failing (one bad run can't fail a check for the next 24 h)",
      _one == ({}, {}) and list(_two) == ["GoaliePost goalies incomplete"], f"{_one} {_two}")
check("self-check + dashboard extras: every check name alerts without 5-minute retries (health.NO_RETRY)",
      set(selfcheck.NAMES) | set(selfcheck.LINES) | set(health.SIDE) <= health.NO_RETRY)

# betting lines (selfcheck.lines): the consensus vs the owner's books, Action Network's DraftKings vs ESPN's
_L0, _L1 = selfcheck.LINES
def _ln(t, o=-110, u=-110): return {"total": t, "over": o, "under": u}
def _bk(t, o=-110, u=-110): return [("DK NJ", t, o, u), ("FanDuel NJ", t, o, u), ("BetMGM NJ", t, o, u)]
_g3 = [("BOS", "STL"), ("CBJ", "SEA"), ("EDM", "DAL")]
def _lc(cons, bks, es): return selfcheck.lines(dict(zip(_g3, cons)), dict(zip(_g3, bks)), dict(zip(_g3, es)))
_out2 = _lc([_ln(6.5)] * 3, [_bk(6.5), _bk(6.0), _bk(6.0)], [_ln(6.5), _ln(6.0), _ln(6.0)])
check("line check: lines that agree -> no problem; the consensus total outside all the owner's books on 2 games -> "
      "'Consensus line off your books' (1 game, or inside the books' range: no)",
      _lc([_ln(6.5)] * 3, [_bk(6.5)] * 3, [_ln(6.5)] * 3) == {}
      and _out2 == {_L0: "the consensus is off all your books on 2 games: SEA@CBJ 6.5 (your books 6-6); DAL@EDM 6.5 (your books 6-6)"}
      and _lc([_ln(6.5)] * 3, [_bk(6.5), _bk(6.5), _bk(6.0)], [_ln(6.5), _ln(6.5), _ln(6.0)]) == {}
      and _lc([_ln(6.5)] * 3, [[("DK NJ", 6.0, -110, -110), ("FanDuel NJ", 7.0, -110, -110)]] * 3, [_ln(6.0)] * 3) == {}, str(_out2))
_px = _lc([_ln(6.5, -105, -115)] * 3, [_bk(6.5, -150, 125)] * 2 + [_bk(6.5, -105, -115)], [_ln(6.5, -150, 125)] * 2 + [_ln(6.5, -105, -115)])
check("line check: same total, the consensus over price 8+ points (no-vig) off the owner's books on 2 games -> failing "
      "(3 points: no)",
      list(_px) == [_L0] and "o6.5 -105 (your books -150, -150, -150)" in _px[_L0]
      and _lc([_ln(6.5, -105, -115)] * 3, [_bk(6.5, -120, 100)] * 3, [_ln(6.5, -120, 100)] * 3) == {}, str(_px))
_es2 = _lc([_ln(6.5)] * 3, [_bk(6.5)] * 3, [_ln(6.5), _ln(6.0), _ln(6.0)])
check("line check: DraftKings' total differs between Action Network and ESPN on 2 games, or its price by 8+ points -> "
      "'Action Network and ESPN lines disagree' (1 game: no; ESPN not answered or without an under price: not judged)",
      _es2 == {_L1: "DraftKings differs on 2 games (one feed is behind): SEA@CBJ 6.5 vs ESPN 6; DAL@EDM 6.5 vs ESPN 6"}
      and list(_lc([_ln(6.5)] * 3, [_bk(6.5)] * 3, [_ln(6.5), _ln(6.5, -160, 135), _ln(6.5, -160, 135)])) == [_L1]
      and _lc([_ln(6.5)] * 3, [_bk(6.5)] * 3, [_ln(6.5), _ln(6.5), _ln(6.0)]) == {}
      and selfcheck.lines(dict(zip(_g3, [_ln(6.5)] * 3)), dict(zip(_g3, [_bk(6.5)] * 3)), {}) == {}
      and _lc([_ln(6.5)] * 3, [_bk(6.5)] * 3, [_ln(6.5), _ln(6.5, -160, None), _ln(6.5, -160, None)]) == {}, str(_es2))
_was = {k: health._results.pop(k, None) for k in selfcheck.NAMES + selfcheck.LINES + ["Self-check"]}
try:
    m.self_check(dict(zip(_g3, [_ln(6.5)] * 3)), dict(zip(_g3, [_bk(6.0)] * 3)), {})
    _got = {k: health._results.get(k) for k in selfcheck.LINES}
finally:
    for k, v in _was.items():
        health._results.pop(k, None) if v is None else health._results.__setitem__(k, v)
check("line check in a run (model.self_check): its results become failing / passing checks", _got[_L0] is not None
      and "on 3 games" in _got[_L0] and _got[_L1] is None, str(_got))

# 75-pick SLAM rule check (rule_check): every backtest season graded with cutoffs from the seasons before it only
import rule_check
_rp = pd.DataFrame([{"season": s, "home_ev": 1.6 + 0.1 * (s - 2020) + i / 200, "away_ev": 1.6 + 0.1 * (s - 2020) + i / 200,
                     "home_gadj": -0.05 + i / 1000, "away_gadj": -0.05 + i / 1000} for s in range(2020, 2026) for i in range(100)])
_fc = rule_check.fair_cutoffs(_rp, [2021, 2025])
_quint = lambda ss: [round(v, 9) for v in pd.concat([_rp[_rp.season.isin(ss)].home_ev] * 2).quantile([0.2, 0.4, 0.6, 0.8])]
_share = lambda ss, line: ((_rp[_rp.season.isin(ss)].home_ev * 2) > line).mean()
check("rule check: a season's 5v5 cutoffs come from the two seasons before it only (2021-22: 2020-21); the combined "
      "line keeps 4.20's share of 2024-26 games",
      [round(v, 9) for v in _fc[2021][0]["ev"]] == _quint([2020]) and [round(v, 9) for v in _fc[2025][0]["ev"]] == _quint([2023, 2024])
      and abs(_share([2023, 2024], _fc[2025][1]) - _share(rule_check.LIVE_SEASONS, rule_check.ALT_EV_SUM)) < 0.01,
      f"{_fc[2021]} {_fc[2025]}")
_g4 = (-0.05, -0.03, -0.01, 0.0)
_rd = pd.DataFrame([{"season": s, "away_ev": 2.0, "home_ev": 2.0, "away_gadj": 0.04, "home_gadj": 0.04} for s in (2021, 2025)])
_tiers_before = dict(dashboard.TIERS)
_rcalls = rule_check.fair_calls(_rd, {2021: ({"ev": (1.0, 1.2, 1.4, 1.6), "gadj": _g4}, 3.0),
                                      2025: ({"ev": (2.5, 2.6, 2.7, 2.8), "gadj": _g4}, 4.5)})
check("rule check: the same game is called with its own season's cutoffs (great vs trash 5v5; combined 4.0 above 3.0 vs "
      "below 4.5), and the live tiers are put back after",
      list(_rcalls["current"]) == ["SLAM", "PASS"] and list(_rcalls["combined"]) == ["SLAM", "1U"] and dashboard.TIERS == _tiers_before,
      str({k: list(v) for k, v in _rcalls.items()}))
_rcx, _data_dir = {"n": 3, "w": 2, "l": 1, "p": 0, "over": 0.667, "roi": 0.1, "units": 0.3}, paths.DATA_DIR
with open(SP + "rule_check.json", "w") as f_:
    json.dump({"date": "2027-01-05", "picks": 75, "alt_ev_sum": 4.2, "cutoffs": {"2021": {"ev": [], "gadj": [], "alt": 4.1}},
               "backtest": {"current|SLAM|close|all": _rcx}, "live": {}}, f_)
try:
    paths.DATA_DIR = SP.rstrip("/")
    _rch = dashboard.rule_check()
finally:
    paths.DATA_DIR = _data_dir
_rcl, _rcc = re.findall(r"<td class='num' data-l='([^']*)'", _rch), re.findall(r"<th>([^<]*)</th>", _rch)[1:]
check("rule check table: every value cell carries its column's name (a phone stacks the table into one card per call, "
      "each value beside its name: no sideways scrolling)",
      "class='rc-t'" in _rch and len(_rcc) == 5 and _rcl == _rcc * 5, f"{len(_rcl)} {_rcl[:6]} {_rcc}")

# the dashboard header's 'Data checks' (dashboard.data_checks): every check, from the latest once-a-day and hourly runs
_dc_paths, _et_now = (SP + "dc_stats.json", SP + "dc_run.json"), pd.Timestamp.now(tz="America/New_York")
def _dc(m_failed=(), h_failed=(), m_hours=1):
    for p_, st_ in zip(_dc_paths, ({"at": (_et_now - pd.Timedelta(hours=m_hours)).isoformat(), "failed": list(m_failed)},
                                   {"at": _et_now.strftime("%Y-%m-%d %H:%M EST"), "failed": list(h_failed)})):
        with open(p_, "w") as f_:
            json.dump(st_, f_)
    return dashboard.data_checks(*_dc_paths)
_all = _dc()
check("Data checks (header): all 18 passing -> 'All 18 passing' ✓; the tooltip lists each by what passing means",
      "All 18 passing" in _all and "runok" in _all and "✓ Past games settled" in _all and "✓ Goalie starts cover every game" in _all
      and "✓ Consensus line matches your books" in _all)
_f1, _crash, _old = _dc(m_failed=["Goalie starts out of date"]), _dc(h_failed=["Self-check"]), _dc(m_hours=31)
check("Data checks: a failing check -> 'N of 18 failing' ⚠ (✗ in the list); the self-check itself failing fails its 9; "
      "a once-a-day run 30+ h old fails its 4",
      "1 of 18 failing" in _f1 and "runbad" in _f1 and "✗ Goalie starts cover every game" in _f1
      and "9 of 18 failing" in _crash and "4 of 18 failing" in _old, f"{_f1[-60:]} | {_crash[-60:]} | {_old[-60:]}")
check("Data checks: every check name has a passing label (model.stale_inputs = selfcheck.MORNING, selfcheck, the extras)",
      set(selfcheck.MORNING) | set(selfcheck.NAMES) | set(selfcheck.LINES) | set(health.SIDE) == set(dashboard.CHECK_LABELS)
      and set(_ok) | set(_starts) | set(_gg) | set(_sk) | set(_spd) <= set(selfcheck.MORNING))
_mt = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows", "monthly.yml"), encoding="utf-8").read()
check("monthly check: uses the stats run's MoneyPuck copy (downloads only if there's none); old loader is 2020+ only",
      "os.path.exists(model.DATA) or model.refresh_data()" in _mt and "assert model.refresh_data() or" not in _mt
      and m.load_games().season.min() >= 2020, str(m.load_games().season.min()))

import retune
_tl, _ = retune.tier_section(2026)
_row = next((l for l in _tl if l.startswith("| 5v5")), "")
check("October tier report: a 'Rule (two previous seasons)' column (2024-26 = the live cutoffs) beside the drift view",
      any("Rule (two previous seasons)" in l for l in _tl) and _row.split("|")[3].strip() == " / ".join(f"{c:.2f}" for c in dashboard.TIERS["ev"]), _row)

print("backup odds (ESPN / DraftKings) and the line merge")
_espn = odds.espn_lines(_load("espn_sb_20261111.json"))
_ev = lambda state, **x: {"competitions": [{"status": {"type": {"state": state}}, "competitors": [
    {"homeAway": "home", "team": {"displayName": x.get("home", "Boston Bruins")}},
    {"homeAway": "away", "team": {"displayName": x.get("away", "Montréal Canadiens")}}],
    "odds": [{"total": {"over": {"close": {"line": f"o{x.get('t', 6.5)}", "odds": x.get("o", "-110")}},
                       "under": {"close": {"line": f"u{x.get('t', 6.5)}", "odds": x.get("u", "-110")}}}}] if x.get("odds", True) else []}]}
_warn = []
_made = odds.espn_lines({"events": [_ev("pre", o="EVEN", u="-120"), _ev("in", home="Ottawa Senators"), _ev("post", home="Florida Panthers"),
                                    _ev("pre", home="Nowhere Nobodies"), _ev("pre", home="Dallas Stars", odds=False)]}, warn=_warn.append)
check("ESPN backup: DraftKings' current total for each scheduled game, teams by full name (TB -> TBL); live / final games "
      "and games without odds skipped; 'EVEN' = +100; an unknown team name is reported",
      len(_espn) == 6 and _espn[("BUF", "TBL")] == {"total": 6.5, "over": -115, "under": -105} and _espn[("SJS", "PIT")]["over"] == -135
      and _made == {("BOS", "MTL"): {"total": 6.5, "over": 100, "under": -120}} and len(_warn) == 1 and "Nowhere" in _warn[0],
      f"{sorted(_espn)} {_made} {_warn}")
check("odds.norm_line: saved CSV floats become whole prices; an empty under is None; no over or no total = no line",
      odds.norm_line(6.5, -114.0, float("nan")) == {"total": 6.5, "over": -114, "under": None}
      and odds.norm_line(6.0, None, -110) is None and odds.norm_line(float("nan"), -110, -110) is None)
_L = lambda t, o: {"total": t, "over": o, "under": -110}
_lines = {("A", "B"): {"now": _L(6.5, -105)}, ("C", "D"): {"open": _L(6.0, -110)}}
_src = odds.fill_lines(_lines, [("A", "B"), ("C", "D"), ("E", "F"), ("G", "H"), ("I", "J")],
                       espn={("C", "D"): _L(6.5, 100)},
                       saved={("E", "F"): (_L(6.0, -120), None), ("G", "H"): (_L(6.5, -115), "DraftKings (ESPN backup) (last saved)")})
check("line merge: Action Network's line kept; a game it lacks gets DraftKings from ESPN; else its last saved line, labelled "
      "with the original source (never doubled); none -> no line; the opening line is never filled from ESPN",
      _src == {("A", "B"): "consensus", ("C", "D"): "DraftKings (ESPN backup)", ("E", "F"): "consensus (last saved)",
               ("G", "H"): "DraftKings (ESPN backup) (last saved)"}
      and _lines[("C", "D")]["open"] == _L(6.0, -110) and _lines[("C", "D")]["now"]["over"] == 100 and ("I", "J") not in _lines
      and odds.no_line(_lines, [("A", "B"), ("I", "J")]) == ["J@I"], str(_src))
class _H:  # a stand-in for the health module
    def __init__(self, r):
        self._results, self.notes = dict(r), []
    def note(self, x):
        self.notes.append(x)
_h1 = _H({"Action Network now lines": None})  # a fresh run where the backup wasn't needed
odds.line_health(_h1, [], [])
_h2 = _H({"Action Network now lines": "HTTPError 404"})
odds.line_health(_h2, [("X", "Y")], ["Y@X"])
_h3 = _H({"Action Network now lines": None})
with contextlib.redirect_stdout(io.StringIO()):
    odds.line_health(_h3, [("X", "Y")], ["Y@X"])
check("line health: when the backup wasn't needed its old failure resets; a game with no line after a source failed "
      "fails 'Betting lines' (retries, alert); every source answered and a game is off the board -> a summary line only",
      "ESPN odds (backup)" in _h1._results and _h1._results["ESPN odds (backup)"] is None
      and _h2._results.get("Betting lines", "").startswith("no line for 1 game") and "Betting lines" not in _h3._results
      and _h3.notes and "off the board" in _h3.notes[0], f"{_h1._results} {_h2._results} {_h3._results}")
_hr = dict(health._results)
health._results.clear()
health.attempt("Action Network now lines", lambda: (_ for _ in ()).throw(OSError("404")), [], must=True, waits=[])
health.attempt("ESPN odds (backup)", lambda: {"events": []}, {}, waits=[])
_failed = list(health.failed())
health._results.clear(); health._results.update(_hr)
check("Action Network failing is still recorded (alerts, retries) when the backup works", "Action Network now lines" in str(_failed)
      and "ESPN odds (backup)" not in str(_failed), str(_failed))
_cur = dashboard.current(pd.DataFrame([{**row0, "proj_now": row0["proj"], "line_src_now": odds.BACKUP, "line_src": "consensus"}]))
check("dashboard: the line source stays text and a backup line is marked 'DK backup' (a saved one 'saved')",
      _cur.line_src.iloc[0] == odds.BACKUP and "DK backup" in dashboard.line_src_tag(_cur.iloc[0])
      and "saved" in dashboard.line_src_tag(pd.Series({"line_src": "consensus (last saved)"})) and dashboard.line_src_tag(pd.Series({"line_src": "consensus"})) == "",
      str(_cur.line_src.iloc[0]))
_lg0 = paper.LOG
paper.LOG = SP + "linesrc_log.csv"
_fut = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=6)).isoformat()
_base = {"start_utc": _fut, "date": datetime.date.today().isoformat(), "away": "LSA", "home": "LSH", "proj": 6.4, "proj_away": 3.2,
         "proj_home": 3.2, "cutoff": 3.1, "p7": 0.5, "logged_at": "t", "updated_at": "t"}
paper.log_games([{**_base, "flag": False, "bet_total": 6.5, "bet_over": -110, "bet_under": -110, "line_src": "consensus",
                  "open_total": None, "open_over": None}])
paper.log_games([{**_base, "flag": True, "bet_total": 6.5, "bet_over": 105, "bet_under": -125, "line_src": odds.BACKUP,
                  "open_total": 6.0, "open_over": -115}])
_ls = paper.read_log().iloc[0]
paper.LOG = _lg0
check("paper log: a game newly flagged at a backup line records that source; an opening line missing at first is filled later",
      _ls.line_src == odds.BACKUP and _ls.line_src_now == odds.BACKUP and _ls.bet_over == 105 and _ls.open_total == 6.0
      and _ls.open_over == -115, str(_ls[["line_src", "line_src_now", "bet_over", "open_total"]].to_dict()))

print("team rankings page (Overview, Offense, Defense, Form)")
rk_html = dashboard.rankings(real)
misaligned = []
for t in re.findall(r"<table class='gt rk-t[^']*'.*?</table>", rk_html, re.S):  # sorting reads the last header row
    names = re.findall(r"<tr[^>]*>(.*?)</tr>", t.split("</thead>")[0], re.S)[-1]
    body = re.search(r"<tr class='rk-row'[^>]*>(.*?)</tr>", t, re.S)
    if body and names.count("<th") != body.group(1).count("<td"):
        misaligned.append(f"{names.count('<th')} column names vs {body.group(1).count('<td')} cells")
_tpl = re.findall(r"<template id='rkg-([A-Z]+)'>", rk_html)
check("rankings page: each team's game-by-game panel is written once (a template copied in when its row opens), not once per table",
      len(_tpl) == len(set(_tpl)) and len(_tpl) >= 30 and rk_html.count("class='rk-games'") == 2 * len(_tpl)
      and "<template id='rkg-none'>" in rk_html, f"{len(_tpl)} templates, {rk_html.count(chr(39) + 'rk-games' + chr(39))} panel slots")
_tips = re.findall(r"data-tip='([^']*)'", rk_html + dashboard.day_table(real[real.date == real.date.max()]))
check("tooltips are plain text (no HTML tags, raw or escaped)", not any("<" in t or "&lt;" in t for t in _tips),
      next((t[:120] for t in _tips if "<" in t or "&lt;" in t), ""))
check("flag rule compares at 3 decimals (what the page shows): 3.0958 vs a 3.0962 cutoff is high, 3.0954 isn't",
      bool(m.both_high(3.0958, 3.2, 3.0962)) and not bool(m.both_high(3.0954, 3.2, 3.0962)))
views = re.findall(r"data-show='(\w+)'", rk_html)
check("rankings page: Overview first, then Offense / Defense / Form; each table's column names line up with its rows (sorting); "
      "Form has group labels, the 'Right now' box and one-line schedule cells (no Chg columns)",
      views[:3] == ["overview", "offense", "defense"] and not misaligned and "class='rk-g'" in rk_html and "fm-now" in rk_html
      and "fm-dc" not in rk_html and "fm-stack" not in rk_html, f"{views} {misaligned[:2]}")

print(f"\n{sum(results)}/{len(results)} checks passed" + (f" ({len(skipped)} skipped: site unreachable)" if skipped else ""))
sys.exit(0 if all(results) else 1)
