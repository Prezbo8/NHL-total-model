"""NHL over/under 6 goals model.

Rates each team's offense (goals created) and defense (goals allowed) from
MoneyPuck game data, blending real goals with expected goals (xG), then
projects a game total and the chance it goes OVER 6 (7+ goals; 6 = push).
Each team's starting goalie (DailyFaceoff) adjusts the goals they'll allow,
based on goals saved above expected (MoneyPuck).

  python3 src/model.py backtest        # test on past seasons
  python3 src/model.py today [DATE]    # 5v5/PP split model projections + OVER flags (default today)
"""
import json
import os
import re
import sys
import urllib.request
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

import goalies
import players
import paths

DATA = paths.data("moneypuck_games.csv")
DATA_URL = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"
STATS_STATUS = paths.data("stats_status.json")  # outcome of the once-a-day stats run (daily_stats)
STATS_MAX_AGE = 30 * 3600  # hourly runs alert when the stats run hasn't worked for this long

K = 15          # games of "last season" weight before this season's games take over
K_PP = 25       # same for the power-play / penalty-kill ratings: small samples, so last season counts longer (research/studies/pp_shrink.py)
DEF_EXP = 1.3   # the opposing 5v5 defense's distance from this season's average defense counts 1.3x (research/studies/defense_rating.py)
MINUTES = 1.0   # a matchup's power-play minutes beyond the average matchup come out of its 5v5 minutes (minutes_add_up.py)
W_GOALS = 0.5   # offense/defense metric = W_GOALS*goals + (1-W_GOALS)*xG
REGRESS = 0.33  # pull last season's rating this far back to league average
G_SHRINK = 200  # xG faced before a goalie's own record counts as much as "average goalie" (calibrated: ratings match actual play)
G_DECAY = 0.7   # how much of a goalie's past seasons carries into the next one
# back-to-backs (team played yesterday), measured on 2022-24 seasons vs projections
B2B_TIRED = 0.92     # tired team scores ~8% fewer goals than projected
B2B_VS_TIRED = 1.065  # its opponent scores ~6.5% more
# team skating speed (previous season's 20+ mph bursts per game, z-score), fitted on 2022-26 (5,248 games)
SPEED_OWN = 0.020    # +2.0% own scoring per SD of own speed (±0.6%)
SPEED_OPP = -0.017   # -1.7% to the opponent's scoring per SD (±0.6%); net about +0.3% per SD (research/studies/speed_fit.py)


def load_goalies():
    """(starter per (gameId, team), goalie game rows by gameId, goalie rows before 2021)"""
    st = pd.read_csv(goalies.STARTS)
    st = st[st.started == 1]
    starter = {(g, t): p for g, t, p in zip(st.gameId, st.team, st.playerId)}
    gg = pd.read_csv(goalies.GOALIE_GAMES).drop_duplicates(["playerId", "gameId"])
    gg = gg[gg.gameId.astype(str).str[4:6] == "02"]
    by_game = {g: list(zip(d.playerId, d.xGoals, d.goals)) for g, d in gg.groupby("gameId")}
    return starter, by_game, gg


class GoalieSkill:
    """Goals saved above expected per xG faced, shrunk toward 0 (average)."""
    def __init__(self, history, shrink=G_SHRINK, decay=G_DECAY):
        self.shrink, self.decay, self.c = shrink, decay, {}
        for season, d in history.sort_values("season").groupby("season"):
            self.new_season()
            for p, xg, g in zip(d.playerId, d.xGoals, d.goals):
                self.add(p, xg, g)

    def new_season(self):
        self.c = {p: (xg * self.decay, gsax * self.decay) for p, (xg, gsax) in self.c.items()}

    def add(self, p, xg, g):
        xg0, s0 = self.c.get(p, (0.0, 0.0))
        self.c[p] = (xg0 + xg, s0 + xg - g)

    def skill(self, p):
        xg, gsax = self.c.get(p, (0.0, 0.0))
        return gsax / (xg + self.shrink)


MP_ABBR = {"L.A": "LAK", "N.J": "NJD", "S.J": "SJS", "T.B": "TBL"}


def fetch(url):
    return urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})


def refresh_data(tries=3, budget=3 * 60):
    """Download MoneyPuck's game file to a temp file and swap it in only if it looks complete,
    so a dropped connection can never wipe the existing data. MoneyPuck updates it once a day: when the
    copy we have (kept between runs by the workflow's cache) is still current, nothing is downloaded.
    budget: wall-clock seconds for all tries together. Model runs keep the default (3 min, plenty at MoneyPuck's
    normal speed); .github/workflows/moneypuck.yml gives it hours (Nov 3 2026: ~30 KB/s = a 70-min download)."""
    import os
    import time
    import urllib.error
    tmp, stamp = DATA + ".part", DATA + ".modified"  # stamp: MoneyPuck's Last-Modified for the copy we have
    deadline = time.time() + budget
    for i in range(tries):
        if time.time() >= deadline:
            break
        try:
            req = fetch(DATA_URL)
            if os.path.exists(DATA) and os.path.exists(stamp):
                req.add_header("If-Modified-Since", open(stamp).read().strip())
            try:
                f = urllib.request.urlopen(req, timeout=min(300, max(5, deadline - time.time())))
            except urllib.error.HTTPError as e:
                if e.code == 304:
                    print("(MoneyPuck data unchanged since the last download)")
                    return True
                raise
            with f, open(tmp, "wb") as out:
                modified = f.headers.get("Last-Modified")
                while chunk := f.read1(1 << 20):   # read1: returns what has arrived, so the deadline is checked often
                    out.write(chunk)
                    if time.time() > deadline:
                        raise TimeoutError(f"still downloading after {budget // 60} min (MoneyPuck is slow)")
            with open(tmp) as f:
                ok = f.readline().startswith("team,season") and os.path.getsize(tmp) > 50_000_000
            if ok:
                os.replace(tmp, DATA)
                if modified:
                    open(stamp, "w").write(modified)
                print(f"(downloaded new MoneyPuck data: {os.path.getsize(DATA) / 1e6:.0f} MB, MoneyPuck posted it {posted(modified)})")
                return True
            print(f"(MoneyPuck download looked incomplete, attempt {i + 1}/{tries})")
        except Exception as e:
            print(f"(MoneyPuck download failed, attempt {i + 1}/{tries}: {e})")
        time.sleep(max(0, min(30 * (i + 1), deadline - time.time())))
    if os.path.exists(tmp):
        os.remove(tmp)
    print("(using the previously downloaded MoneyPuck data)" if os.path.exists(DATA) else
          "(no saved MoneyPuck data yet: .github/workflows/moneypuck.yml downloads it in the background)")
    return False


def posted_at(modified):
    """MoneyPuck's Last-Modified header ("Wed, 04 Nov 2026 12:29:03 GMT") as an Eastern-time datetime (None if missing)."""
    from email.utils import parsedate_to_datetime
    from zoneinfo import ZoneInfo
    try:
        return parsedate_to_datetime(modified).astimezone(ZoneInfo("America/New_York"))
    except (TypeError, ValueError):
        return None


def posted(modified):
    """The same, for log lines: "Wed, Nov 4 7:29 AM EST"."""
    t = posted_at(modified)
    return f"{t:%a, %b %-d %-I:%M %p %Z}" if t else "at an unknown time"


def moneypuck_newer():
    """True when MoneyPuck has posted a newer game file than the saved copy, or there's no copy. One request,
    nothing downloaded: the once-a-day stats run (daily_stats) does the downloading."""
    import urllib.error
    stamp = DATA + ".modified"
    if not (os.path.exists(DATA) and os.path.exists(stamp)):
        return True
    req = fetch(DATA_URL)
    req.add_header("If-Modified-Since", open(stamp).read().strip())
    try:
        urllib.request.urlopen(req, timeout=20).close()  # 200 = a newer file (left unread)
        return True
    except urllib.error.HTTPError as e:
        if e.code == 304:
            return False
        raise


def load_games(refresh=False, xg="xGoals", first_season=2020):
    """One row per regular-season game from the MoneyPuck team file, 2020-21 on (the data rule; the live model and the
    backtest use split_model.load_split, which reads this)."""
    if refresh:
        refresh_data()
    d = pd.read_csv(DATA, usecols=["season", "gameId", "playerTeam", "opposingTeam", "home_or_away",
                                   "gameDate", "situation", "goalsFor", "goalsAgainst",
                                   f"{xg}For", f"{xg}Against", "playoffGame"])
    d = d[(d.situation == "all") & (d.playoffGame == 0) & (d.home_or_away == "HOME") & (d.season >= first_season)]
    # older MoneyPuck seasons use "L.A" etc.; match the NHL API's abbreviations
    d = d.replace({"playerTeam": MP_ABBR, "opposingTeam": MP_ABBR})
    g = d.rename(columns={"playerTeam": "home", "opposingTeam": "away", "goalsFor": "hg",
                          "goalsAgainst": "ag", f"{xg}For": "hxg", f"{xg}Against": "axg"})
    g = g.drop_duplicates("gameId").sort_values(["gameDate", "gameId"]).reset_index(drop=True)
    # MoneyPuck excludes shootouts; a tie after OT means the shootout winner got +1 on the scoreboard
    g["total"] = g.hg + g.ag + (g.hg == g.ag).astype(int)
    # back-to-back: team also played the day before
    d = pd.to_datetime(g.gameDate.astype(str))
    last = {}
    g["h_b2b"], g["a_b2b"] = False, False
    for i, day, h, a in zip(g.index, d, g.home, g.away):
        g.at[i, "h_b2b"] = (day - last.get(h, day)).days == 1
        g.at[i, "a_b2b"] = (day - last.get(a, day)).days == 1
        last[h] = last[a] = day
    return g[["season", "gameId", "gameDate", "home", "away", "hg", "ag", "hxg", "axg", "total", "h_b2b", "a_b2b"]]


def b2b_factors(h_b2b, a_b2b):
    """Multipliers for (home goals, away goals)."""
    fh = (B2B_TIRED if h_b2b else 1) * (B2B_VS_TIRED if a_b2b else 1)
    fa = (B2B_TIRED if a_b2b else 1) * (B2B_VS_TIRED if h_b2b else 1)
    return fh, fa


def walk(games, k=K, w=W_GOALS, regress=REGRESS, use_goalies=True, shrink=G_SHRINK, decay=G_DECAY, use_b2b=True,
         recency=1.0, roster_w=0.0, known_starters=True):
    """Go through games in date order; for each one, record the projection made
    using ONLY games played before it. Returns (per-game projections, final ratings, goalie skills).

    With goalies on, a team's defense rating is built from xG against only (shot
    quality allowed by the skaters) and the opposing starter's skill scales it."""
    rows, prior, ratings = [], {}, {}
    wd = 0.0 if use_goalies else w  # defense blend weight on real goals
    starter, by_game, gg = load_goalies()
    gs = GoalieSkill(gg[gg.season < games.season.min()], shrink, decay)
    recent = {}  # team -> its last 10 starters, for when the real starter isn't known yet

    def pick(gid, team):
        if known_starters:
            return starter.get((gid, team))
        r = recent.get(team)
        return max(set(r), key=r.count) if r else None
    for season, sg in games.groupby("season", sort=True):
        gs.new_season()
        tot = {}  # team -> [gf, ga, n]
        league_n, league_g = 0, 0.0
        L = np.mean([v for p in prior.values() for v in p]) if prior else 3.05
        if roster_w and season >= 2022:
            # blend last season's team rating with this season's roster (player-based)
            for t, (f, a) in players.roster_ratings(season).items():
                po, pd_ = prior.get(t, (L, L))
                prior[t] = ((1 - roster_w) * po + roster_w * L * f, (1 - roster_w) * pd_ + roster_w * L * a)
        for r in sg.itertuples():
            def rating(t):
                po, pd_ = prior.get(t, (L, L))
                gf, ga, n, _ = tot.get(t, (0.0, 0.0, 0, 0))
                return (k * po + gf) / (k + n), (k * pd_ + ga) / (k + n)
            Lnow = (k * 10 * L + league_g) / (k * 10 + league_n)  # league goals per team-game
            ho, hd = rating(r.home)
            ao, ad = rating(r.away)
            lam_h = ho * ad / Lnow
            lam_a = ao * hd / Lnow
            if use_goalies:
                lam_h *= 1 - gs.skill(pick(r.gameId, r.away))
                lam_a *= 1 - gs.skill(pick(r.gameId, r.home))
            if use_b2b:
                fh, fa = b2b_factors(r.h_b2b, r.a_b2b)
                lam_h *= fh; lam_a *= fa
            rows.append((r.gameId, season, r.gameDate, r.home, r.away, lam_h + lam_a, r.total, lam_h, lam_a))
            # update with this game's result: offense = blend of real goals and xG,
            # defense = same blend, or xG only when goalies are modeled separately
            hf, af = w * r.hg + (1 - w) * r.hxg, w * r.ag + (1 - w) * r.axg
            hd_, ad_ = wd * r.ag + (1 - wd) * r.axg, wd * r.hg + (1 - wd) * r.hxg
            for t, f, a in ((r.home, hf, hd_), (r.away, af, ad_)):
                x = tot.setdefault(t, [0.0, 0.0, 0, 0])
                x[3] += 1  # games played (unweighted)
                # recency < 1 fades older games (1.0 = every game counts the same)
                x[0] = x[0] * recency + f; x[1] = x[1] * recency + a; x[2] = x[2] * recency + 1
            league_n += 2; league_g += hf + af
            for p, xg, g in by_game.get(r.gameId, ()):
                gs.add(p, xg, g)
            for t in (r.home, r.away):
                if (r.gameId, t) in starter:
                    recent[t] = (recent.get(t, []) + [starter[(r.gameId, t)]])[-10:]
        Lend = league_g / league_n
        ratings = {t: ((k * prior.get(t, (L, L))[0] + v[0]) / (k + v[2]),
                       (k * prior.get(t, (L, L))[1] + v[1]) / (k + v[2])) for t, v in tot.items()}
        for t in set(prior) - set(ratings):
            ratings[t] = prior[t]
        # next season's prior: this season's full-season rate, pulled toward league average
        prior = {t: (Lend + (1 - regress) * (v[0] / v[2] - Lend), Lend + (1 - regress) * (v[1] / v[2] - Lend))
                 for t, v in tot.items() if v[3] >= 20} or prior
        ratings["_L"] = (Lend, Lend)
    proj = pd.DataFrame(rows, columns=["gameId", "season", "gameDate", "home", "away", "proj", "total", "lam_h", "lam_a"])
    return proj, ratings, gs


def logit_fit(X, y):
    """Logistic regression by Newton's method. X: (n, k) without intercept."""
    X = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(X.shape[1])
    with np.errstate(all="ignore"):  # numpy 2.x on Apple Silicon raises false matmul warnings
        for _ in range(50):
            p = 1 / (1 + np.exp(-X @ beta))
            H = X.T @ (X * (p * (1 - p))[:, None])
            beta += np.linalg.solve(H, X.T @ (y - p))
    return beta


def fit_calibration(proj):
    """Logistic fit: P(total >= k) as a function of projected total and closeness, for each k.
    Real NHL totals bunch together more than a Poisson curve assumes, so we fit
    the probabilities directly from history instead. Closeness = |home - away projection|: evenly matched
    games go 7+ a bit more often at the same total (overtime, shootout goal, late empty-netters;
    research/studies/close_p7_seasons.py)."""
    X = np.column_stack([proj.proj.values, (proj.lam_h - proj.lam_a).abs().values])
    out = {k: tuple(logit_fit(X, (proj.total >= k).values.astype(float))) for k in range(4, 10)}
    out["over"], out["under"] = out[7], tuple(-v for v in out[6])  # over 6 = 7+, under 6 = 5 or less
    return out


def goalie_id(starts, name, team):
    """Id for a goalie known only by name (goalie starts file): exact name, else same last name + first initial;
    among several (two different goalies are named Matt Murray), the one who last played for this team, else the latest
    (an initial-only match with several candidates and none on this team returns None)."""
    import confirm
    last_seen = starts.sort_values("gameId").drop_duplicates(["playerId", "team"], keep="last")
    c = last_seen[last_seen.name.str.lower() == name.lower()]
    fuzzy = c.empty
    if fuzzy:
        c = last_seen[[confirm.same(n, name) for n in last_seen.name]]
    if c.empty:
        return None
    own = c[c.team == team]
    if fuzzy and not len(own) and c.playerId.nunique() > 1:
        return None  # initial-only match to several goalies, none on this team: rate as average, not a guess
    return (own if len(own) else c.sort_values("gameId")).playerId.iloc[-1]


def p_from(cal, name, x, gap):
    """P(total >= name) for projected total x and closeness gap = |home - away projection|."""
    a, b, c = cal[name]
    return 1 / (1 + np.exp(-(a + b * x + c * gap)))


def backtest():
    games = load_games()
    proj, _, _ = walk(games)
    proj = proj[proj.season >= 2022]  # 2021 only serves as the starting prior
    train, test = proj[proj.season <= 2023], proj[proj.season.isin([2024, 2025])]
    cal = fit_calibration(train)

    y = (test.total >= 7).astype(float).values
    gap = (test.lam_h - test.lam_a).abs().values
    p = p_from(cal, "over", test.proj.values, gap)
    base = (train.total >= 7).mean()
    brier, brier0 = np.mean((p - y) ** 2), np.mean((base - y) ** 2)
    print(f"Fit on 2022-23 + 2023-24, tested on 2024-25 + 2025-26 ({len(test)} games)")
    print(f"  over 6 happened in {y.mean():.1%} of test games, push (exactly 6) {(test.total == 6).mean():.1%}")
    print(f"  Brier score  model {brier:.4f}  vs  always-guess-base-rate {brier0:.4f}  "
          f"({(brier0 - brier) / brier0:+.1%} skill)")
    print(f"  correlation of projected total with actual total: {np.corrcoef(test.proj, test.total)[0, 1]:.3f}")

    print("\n  Calibration (does a 55% call actually hit ~55%?):")
    test = test.assign(p=p, over=y, under=(test.total <= 5).astype(float))
    test["bucket"] = pd.cut(test.p, [0, .38, .42, .46, .50, .54, .58, 1])
    t = test.groupby("bucket", observed=True).agg(games=("p", "size"), model_p=("p", "mean"),
                                                 actual_over=("over", "mean"), actual_under=("under", "mean"))
    print(t.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n  If you only bet games where the model is confident (decisions exclude pushes):")
    pu = p_from(cal, "under", test.proj.values, gap)
    for edge in (0.05, 0.08, 0.10):
        over = test[test.p - pu >= edge]
        under = test[pu - test.p >= edge]
        for lbl, s, win in (("OVER ", over, over.total >= 7), ("UNDER", under, under.total <= 5)):
            dec = (s.total != 6).sum()
            if dec:
                print(f"    {lbl} edge>={edge:.2f}: {len(s):4d} games, won {win.sum() / dec:.1%} of decided")
    print("    (at -110 odds you need 52.4% to break even)")

    print("\n  6.5 line (no pushes: 6 goals = UNDER wins):")
    o = test.total >= 7
    r = pd.Series(test.p.values).rank().values
    auc = (r[o.values].sum() - o.sum() * (o.sum() + 1) / 2) / (o.sum() * (~o).sum())
    print(f"    AUC {auc:.3f}  (0.500 = coin flip; how well it ranks over games above under games)")
    q = pd.qcut(test.p, 5, labels=["lowest 20%", "2nd", "3rd", "4th", "highest 20%"])
    t = test.assign(over65=o, q=q).groupby("q", observed=True).agg(
        games=("p", "size"), model_p=("p", "mean"), actual_over65=("over65", "mean"), avg_total=("total", "mean"))
    print(t.to_string(float_format=lambda v: f"{v:.3f}"))
    for lbl, s in (("OVER  (p>=0.50)", test[test.p >= 0.50]), ("UNDER (p<=0.40)", test[test.p <= 0.40])):
        win = (s.total >= 7) if lbl.startswith("OVER") else (s.total <= 6)
        print(f"    {lbl}: {len(s):4d} games, won {win.mean():.1%}")
    print("    break-even: +120 needs 45.5%, -110 needs 52.4%, -140 needs 58.3%")


def norm_name(s):
    """Compare team names safely: 'Montréal' == 'Montreal', 'St. Louis' == 'St Louis'."""
    import unicodedata
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return " ".join(s.replace(".", "").lower().split())


def squash_name(s):
    """MoneyPuck drops accented letters ('Tim Stützle' -> 'Tim Sttzle'): the same key for both spellings."""
    s = str(s).encode("ascii", "ignore").decode()
    return " ".join(s.replace(".", "").lower().split())


_dfo_pages = {}  # day -> DailyFaceoff's starting-goalies games: one download a run for the goalies and lineups.team_slugs


def dfo_goalie_page(day):
    """The games on DailyFaceoff's starting-goalies page for `day`. Kept once read, so the run's second user
    (lineups.team_slugs) doesn't ask DailyFaceoff again; an empty or failed read isn't kept, so a retry downloads again."""
    if not _dfo_pages.get(day):
        html = urllib.request.urlopen(fetch(f"https://www.dailyfaceoff.com/starting-goalies/{day}"), timeout=30).read().decode()
        _dfo_pages[day] = json.loads(re.search(r'__NEXT_DATA__" type="application/json">(.*?)</script>', html).group(1))[
            "props"]["pageProps"]["data"]
    return _dfo_pages[day]


def dailyfaceoff(day):
    """Projected/confirmed starters: {normalized team name: (goalie name, status)}"""
    out = {}
    for g in dfo_goalie_page(day):
        for side in ("home", "away"):
            out[norm_name(g[f"{side}TeamName"])] = (g[f"{side}GoalieName"], g[f"{side}NewsStrengthName"] or "Unconfirmed")
    return out


def lineup_label(info):
    """'Last game (Oct 1)' or 'Walt Ruff, 6:40 PM' - where the projected lineup came from and when."""
    if not info:
        return None
    src = info["source"]
    if src.lower().startswith("last game"):
        return src.replace("Last Game", "last game's lineup")
    try:
        t = pd.Timestamp(info["updated"]).tz_convert("America/New_York").strftime("%b %-d %-I:%M %p")
    except Exception:
        t = ""
    return f"{src} {t}".strip()


def save_preview(day, rows):
    """data/preview.json: the next day's projections for the dashboard's Tomorrow preview (never logged)."""
    with open(paths.data("preview.json"), "w") as f:
        json.dump({"date": day, "made": pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d %H:%M %Z"),
                   "rows": rows}, f, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    print(f"(preview for {day}: {len(rows)} games, in data/preview.json)")


HIGH_Q = 0.60  # "high-scoring" = team's projected goals in the top 40% of last season's team projections
FLAG_LINES = (6.0, 6.5)  # overs only at these lines (never 5.5)


# THE over-flag rule, used by the live run, the backtest (research/lib/history.py) and retroactive days (backfill.py):
# both teams' projected goals at or above last season's HIGH_Q quantile of team projections, and a 6 or 6.5 line.
def flag_cutoff(prev):
    """Last season's cutoff from its projections (columns lam_h, lam_a)."""
    return float(np.quantile(np.r_[prev.lam_h, prev.lam_a], HIGH_Q))


def both_high(lam_h, lam_a, cutoff):
    """Both teams projected high-scoring (numbers or pandas columns), compared at 3 decimals: the precision the paper
    log stores and the dashboard shows, so a team shown at the cutoff is always counted as high (Nov 7 2026 NYR@SEA:
    SEA 3.0955 vs 3.0962 showed both HIGH but wasn't flagged)."""
    return (np.round(lam_h, 3) >= np.round(cutoff, 3)) & (np.round(lam_a, 3) >= np.round(cutoff, 3))


def check_daily_stats(health):
    """Hourly runs: peek whether MoneyPuck has newer data than the saved copy (daily.yml then starts the stats run),
    and report "Daily stats" to health: alerts (GitHub issue) when the stats run hasn't worked for 30 hours."""
    try:
        if moneypuck_newer():
            open(paths.data(".moneypuck_behind"), "w").close()  # daily.yml starts moneypuck.yml
            print("(MoneyPuck has newer data than the saved copy: starting the once-a-day stats run; this run uses the saved copy)")
    except Exception as e:  # MoneyPuck slow / down: the hourly run doesn't need it
        print(f"(couldn't check MoneyPuck for newer data: {type(e).__name__}: {e})")
    if health.attempt("Daily stats", stats_ok, waits=[]):  # a failure shows in the "Data sources" summary line
        s = json.load(open(STATS_STATUS))
        thru = f"{date.fromisoformat(s['latest_game']):%a, %b %-d}" if s.get("latest_game") else "unknown"
        health.note(f"✓ MoneyPuck stats: games through {thru} (last checked {datetime.fromisoformat(s['at']):%a %-I:%M %p})")


def stats_ok():
    """Raise unless the once-a-day stats run worked within STATS_MAX_AGE (its outcome: data/stats_status.json)."""
    s = json.load(open(STATS_STATUS))
    if s.get("failed"):
        raise RuntimeError(f"stats run at {s['at']} failed: {', '.join(s['failed'])}")
    if (datetime.now().astimezone() - datetime.fromisoformat(s["at"])).total_seconds() > STATS_MAX_AGE:
        raise RuntimeError(f"no stats run since {s['at']}")
    return True


def daily_results(games, season):
    """The once-a-day results as readable tables (Supabase nhl_daily_*): every team vs a league-average opponent (the
    dashboard's rankings), every recent goalie's skill, every skater's effect when he's out (exactly what an hourly
    run applies), and the season settings. Returns (teams, goalies, skaters, meta) as lists of dicts."""
    import injuries
    import split_model as sm
    plain = lambda v: None if v is None or (not isinstance(v, str) and pd.isna(v)) else v.item() if hasattr(v, "item") else v
    proj, project = sm.walk_split(games, known_starters=False, with_projector=True, live_season=season)
    prev = proj[proj.season == season - 1]
    cutoff = flag_cutoff(prev)
    rk = sm.team_rankings(project, set(games[games.season >= season - 1].home), season, games)
    main = ["gf", "gf_ev", "gf_pp", "ga", "ga_ev", "ga_pp", "games"]
    teams = [{"team": r["team"], "season": season, **{c: plain(r[c]) for c in main},
              "details": {c: plain(v) for c, v in r.items() if c not in main + ["team"]}} for r in rk.to_dict("records")]
    st = pd.read_csv(goalies.STARTS)
    st = st[st.season >= season - 1].sort_values("gameId")
    starts = st[(st.season == season) & (st.started == 1)].groupby("playerId").size()
    gl = [{"player_id": int(p), "name": r["name"], "team": r["team"], "starts_this_season": int(starts.get(p, 0)),
           "skill": round(float(project.goalie_skill(p)), 4)} for p, r in st.groupby("playerId").tail(1).set_index("playerId").iterrows()]
    n = injuries.team_games_this_season(games, season)
    sk = []
    for _, p in players.player_table(season).iterrows():
        team = p.team_cur if p.gp_cur > 0 else p.team_last
        if not isinstance(team, str):
            continue
        off, dfn = injuries._effect(p, team, n.get(team, 0))
        if abs(off) + abs(dfn) < 0.002:  # depth player / long gone: the hourly run skips him too
            continue
        sk.append({"player_id": int(p.playerId), "name": p["name"], "team": team, "position": p.position,
                   "gf_if_out": round(-injuries.SCALE * off, 4), "ga_if_out": round(injuries.SCALE * dfn, 4)})
    stamp = DATA + ".modified"
    meta = {"id": 1, "season": season, "high_scoring_cutoff": round(cutoff, 4),
            "latest_game": pd.to_datetime(str(int(games.gameDate.max()))).date().isoformat(),
            "moneypuck_updated": open(stamp).read().strip() if os.path.exists(stamp) else None}
    return teams, gl, sk, meta


MP_MORNING = ((8, 0), (11, 10))  # morning stats run: keep checking for MoneyPuck's update from 8:00 until 11:10 AM ET


def nhl_games_on(day):
    """Regular-season / playoff games actually played on `day` (NHL API schedule; postponed ones left out)."""
    with urllib.request.urlopen(fetch(f"https://api-web.nhle.com/v1/schedule/{day}"), timeout=30) as f:
        return [g for wk in json.load(f)["gameWeek"] if wk["date"] == day for g in wk["games"]
                if g["gameType"] in (2, 3) and g.get("gameScheduleState", "OK") == "OK"]


def newest_game():
    """Newest game date in the saved MoneyPuck file (None without one)."""
    if not os.path.exists(DATA):
        return None
    return pd.to_datetime(str(int(pd.read_csv(DATA, usecols=["gameDate"]).gameDate.max()))).date()


def wait_for_moneypuck(want, until, check, now, sleep, every=600):
    """Morning stats run: check() (= download MoneyPuck's file if it's newer, return the newest game date in the data)
    until the data includes `want` (last night's games), every `every` seconds, up to `until` (11:10 AM ET).
    want None = nothing to wait for (no games last night). Returns the newest game date in the data."""
    while True:
        latest = check()
        if want is None or (latest is not None and latest >= want) or now() >= until:
            return latest
        print(f"(MoneyPuck hasn't posted {want:%b %-d} games yet: data through {latest}; checking again in "
              f"{every // 60} min, until {until:%-I:%M %p})", flush=True)
        sleep(max(0, min(every, (until - now()).total_seconds())))


def stale_inputs(games, season):
    """{check: problem} for every once-a-day file that is behind MoneyPuck's team game file (`games`, the model's list
    of played games, already checked to include last night's). Nov 20 - Dec 16 2026 every stats run 'worked' while the
    goalie files stayed at Nov 19, so this checks the data itself: each game needs both starting goalies, every goalie
    appearance its MoneyPuck stats, and the skater totals every game (18 skaters a side: games played / 36 = games;
    exact on Dec 17). The newest night may lag (MoneyPuck posts some goalie files minutes after the team file; a slow
    NHL feed shouldn't cry wolf), so a stuck file fails the run once a second night of games is missing (replayed on
    the real frozen files: quiet Nov 20 - 21, fails the morning of Nov 22 with 12 games missing; 0 problems on Dec 17).
    Also: every team of the season has last season's speed. The names are selfcheck.MORNING (the dashboard lists them)."""
    g = games[games.season == season]
    if g.empty:
        return {}
    date_of = dict(zip(g.gameId.astype("int64"), g.gameDate.astype("int64")))
    newest = max(date_of.values())
    before = {gid for gid, d in date_of.items() if d < newest}  # games that can't be late any more
    day = lambda gid: f"{pd.Timestamp(str(date_of[gid])):%b %-d}"
    out = {}
    st = pd.read_csv(goalies.STARTS)
    st = st[st.season == season]
    st = st[st.gameId.astype("int64").isin(set(date_of))]
    two = st[st.started == 1].gameId.astype("int64").value_counts()
    miss = sorted(gid for gid in before if two.get(gid, 0) != 2)
    if miss:
        out["Goalie starts out of date"] = (f"{len(miss)} of {len(before)} games before last night lack their 2 starting "
                                            f"goalies (first: {day(miss[0])})")
    gg = pd.read_csv(goalies.GOALIE_GAMES)
    known = set(zip(gg.playerId.astype("int64"), gg.gameId.astype("int64")))
    lag = sorted({gid for p, gid in zip(st.playerId.astype("int64"), st.gameId.astype("int64")) if gid in before and (p, gid) not in known})
    if lag:
        out["Goalie stats out of date"] = (f"{len(lag)} games before last night are missing a goalie's MoneyPuck stats "
                                           f"(first: {day(lag[0])})")
    sk = pd.read_csv(players.SKATERS)
    played = sk[sk.season == season].games_played.sum() / 36
    if played < len(before) - 0.5:
        out["Skater stats out of date"] = (f"skater totals cover {played:.0f} games, the team file has {len(before)} "
                                           "before last night")
    import speed  # last season's team speed (NHL EDGE, fetched once a season): a team without it gets no speed effect
    sp = pd.read_csv(speed.SPEED)
    have = set(sp[sp.season == season - 1].team)
    have |= {new for old, new in speed.CARRY.items() if old in have}  # a relocated franchise (Arizona -> Utah)
    miss = sorted((set(g.home) | set(g.away)) - have)
    if miss:
        out["Team speed out of date"] = f"no {season - 1}-{season % 100:02d} speed for {', '.join(miss)}"
    return out


def self_check(consensus=None, books=None, espn=None):
    """The hourly self-check (src/selfcheck.py) on the paper log, at the end of a live run, plus the line checks on
    tonight's games not started (consensus lines, the owner's books, ESPN's DraftKings: selfcheck.lines): each check
    becomes a passing or failing health result. If the check itself crashes, 'Self-check' fails and the others keep
    their state."""
    import health
    import paper
    import selfcheck
    got = health.attempt("Self-check", lambda: {**selfcheck.run(paper.read_log()),
                                                **selfcheck.lines(consensus or {}, books or {}, espn or {})}, waits=[])
    if got is None:
        return
    for name in selfcheck.NAMES + selfcheck.LINES:
        health._results[name] = got.get(name)
    if not got:
        health.note("✓ Self-check: past games settled, actual starters recorded, every goalie source and the lineups "
                    "covered the teams that played" + (f"; tonight's lines match your books{' and ESPN' if espn else ''}"
                                                       if consensus else ""))


def daily_stats(day=None):
    """Once a day (python src/model.py stats = .github/workflows/moneypuck.yml; the keeper starts it at 8:00 AM Eastern
    and it checks every 10 min until MoneyPuck's data includes last night's games, until 11:10 AM, so the 11:17 AM run
    has it; an hourly run also starts it when MoneyPuck has newer data): everything that only changes after games.
    MoneyPuck's team game file (up to 5 h: Nov 3 2026 it served ~30 KB/s), goalie history (NHL starts + MoneyPuck
    goalie files), skater stats and team speed; then the day's results to Supabase (nhl_daily_* tables, replaced
    every run) and the outcome to data/stats_status.json. Returns what failed ([] = everything worked)."""
    import time
    from zoneinfo import ZoneInfo
    import health
    import speed
    import split_model as sm
    import store
    et = ZoneInfo("America/New_York")
    job_end = time.time() + 5.25 * 3600  # moneypuck.yml stops the job at 5.5 h: leave time for the steps after this one
    day = day or date.today().isoformat()
    season = sm.season_of(date.fromisoformat(day))
    yday = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
    played = health.attempt("NHL schedule (yesterday)", lambda: nhl_games_on(yday))
    want = date.fromisoformat(yday) if played is None or played else None  # schedule unavailable: assume there were games
    start = datetime.now(et)
    (h0, m0), (h1, m1) = MP_MORNING
    end = start.replace(hour=h1, minute=m1, second=0, microsecond=0)
    until = end if start.replace(hour=h0, minute=m0, second=0, microsecond=0) <= start < end else start  # outside: one check
    stamp = DATA + ".modified"  # MoneyPuck's Last-Modified for the saved copy: changes when a new file is downloaded
    mark = lambda: open(stamp).read().strip() if os.path.exists(stamp) else None
    before = mark()

    def check():  # refresh_data retries on its own, within the job's time
        health.attempt("MoneyPuck stats", lambda: refresh_data(tries=10, budget=max(600, job_end - time.time()))
                       or (_ for _ in ()).throw(RuntimeError("download failed")), False, waits=[])
        return newest_game()
    newest = wait_for_moneypuck(want, until, check, lambda: datetime.now(et), time.sleep)
    if not health._results.get("MoneyPuck stats"):  # (every failure is listed at the end)
        health.note("✓ MoneyPuck team file: " + (f"downloaded new data (MoneyPuck posted it {posted(mark())})" if mark() != before
                    else f"no newer data at MoneyPuck (the saved copy was posted {posted(mark())})"))
    if want and (newest is None or newest < want):
        health._results[f"MoneyPuck hasn't posted {want:%b %-d} games yet"] = f"data through {newest}"
    elif newest:
        health.note(f"✓ Games through {newest:%a, %b %-d}" + (" (last night's games are in)" if want else " (no games last night)"))
    got = health.attempt("Goalie data", lambda: goalies.refresh([season]))
    if got:
        health.note("✓ Goalie history: " + (f"{health.plural(got[0], 'goalie')} updated" if got[0] else "up to date")
                    + (f" ({got[1]} still missing a recent game)" if got[1] else ""))
    latest = None  # newest game in MoneyPuck's data (the dashboard shows "games through ...")
    if os.path.exists(DATA):
        games = sm.load_split()
        latest = pd.to_datetime(str(int(games.gameDate.max()))).date().isoformat()
        if (games.season == season).any():  # skater totals this season (injury adjustment + key players); none before opening night
            health.attempt("MoneyPuck skaters", lambda: players.refresh_skaters([season]) or True)
        health.attempt("NHL EDGE speed", lambda: speed.refresh(season - 1) or True)  # last season's speed: fetched once per season
        worked = lambda name: name in health._results and not health._results[name]
        if worked("MoneyPuck skaters"):
            health.note("✓ Skater stats refreshed (MoneyPuck)")
        if worked("NHL EDGE speed"):
            health.note("✓ Team speed up to date (NHL EDGE, last season's)")
        stale = health.attempt("Data freshness check", lambda: stale_inputs(games, season), waits=[])
        for name, problem in (stale or {}).items():  # each one fails the run: dashboard ⚠ + source alert
            health._results[name] = problem
        if stale == {}:
            health.note(f"✓ Data check: goalie starts, goalie stats, skater stats and team speed keep up with the team game file "
                        f"({int((games.season == season).sum())} games this season)")
        try:
            rows = daily_results(games, season)
        except Exception as e:
            print(f"::warning::daily results not computed: {type(e).__name__}: {e}")
            health._results["Daily results"] = f"{type(e).__name__}: {str(e)[:150]}"
        else:
            store.save_daily(*rows)
            print(f"(daily results: {len(rows[0])} teams, {len(rows[1])} goalies, {len(rows[2])} skaters)")
            if store.enabled() and not health._results.get("Supabase"):
                health.note(f"✓ Supabase daily tables replaced: {len(rows[0])} teams, {len(rows[1])} goalies, {len(rows[2])} skaters")
    failed = health.failed()
    for name in failed:
        health.note(f"✗ {name}: {health._results[name]}")
    with open(STATS_STATUS, "w") as f:
        mp = posted_at(mark())  # when MoneyPuck posted the file the model uses (the dashboard shows it, not just the check time)
        json.dump({"at": datetime.now().astimezone().isoformat(timespec="minutes"), "latest_game": latest,
                   "posted": mp.isoformat(timespec="minutes") if mp else None, "failed": failed}, f)
    print("(daily stats: all OK)" if not failed else f"(daily stats failed: {', '.join(failed)})")
    return failed


TRUST_CONFIRMED_HOUR = 10  # before 10 AM ET a back-to-back team's "confirmed" goalie is usually last night's starter


def rest_b2b_starters(calls, tired, yday, starts):
    """Early runs only: for a team on a back-to-back whose sources name the goalie who started for it YESTERDAY, assume
    the backup instead (Projected). Just after midnight every source still lists last night's confirmed starter:
    Oct-Nov 2026, 41 of 49 back-to-back teams logged 'Confirmed' at 12:0x AM started someone else.
    calls: {team: (goalie, label, summary, nhl_id)} (confirm.combine); yesterday's starters from the paper log
    (*_goalie_actual, NHL box scores); the backup = the team's most frequent other starter in its last 20 starts."""
    import confirm
    import paper
    d = paper.read_log()
    last = {}
    for r in d[d.date == yday].itertuples():
        for side, t in (("away", r.away), ("home", r.home)):
            g = getattr(r, f"{side}_goalie_actual")
            if isinstance(g, str) and g.strip():
                last[t] = g
    out = dict(calls)
    for t in tired:
        name, _, summary, _ = calls.get(t, (None, None, "", None))
        if not name or t not in last or not confirm.same(name, last[t]):
            continue
        r = starts[(starts.team == t) & (starts.started == 1)].sort_values("gameId").tail(20)
        r = r[[not confirm.same(n, last[t]) for n in r.name]]
        why = f"back-to-back: {last[t]} started yesterday, so before {TRUST_CONFIRMED_HOUR} AM the backup is assumed ({summary})"
        if len(r):
            pid = r.playerId.mode()[0]
            out[t] = (r[r.playerId == pid].name.iloc[0], "Projected", why, int(pid))
        else:
            out[t] = (name, "Projected", why, calls[t][3])
    return out


def today(day=None, preview=False):
    """Daily projections from the 5v5 / power-play split model (2020-21 onward data only), with the
    overs flag: OVER only, line 6 or 6.5, both teams high-scoring.
    preview=True: an early look at another day (the dashboard's Tomorrow preview), saved to data/preview.json only:
    no data refresh, no retries, no same-day goalie sources (Rotowire / GoaliePost), never logged, never sets .retry."""
    import grade
    import odds
    import split_model as sm
    import trends
    from types import SimpleNamespace
    import dashboard
    import health  # every source is retried until it works (health.attempt); failures re-run the job
    day = day or date.today().isoformat()
    if preview:  # runs right after today's run: its data is fresh, and an early look shouldn't wait on retries
        health.WAITS = []
    else:  # MoneyPuck, goalie history, skater stats, team speed: the once-a-day stats run (daily_stats) refreshes them
        check_daily_stats(health)
    load_games()
    games = sm.load_split()
    season = sm.season_of(date.fromisoformat(day))  # from the date, not the data (opening day has no games yet)
    proj, project = sm.walk_split(games, known_starters=False, with_projector=True, live_season=season)
    cal = fit_calibration(proj[proj.season.between(2022, season - 1)])
    prev = proj[proj.season == season - 1]
    cutoff = flag_cutoff(prev)

    def schedule(d):
        with urllib.request.urlopen(fetch(f"https://api-web.nhle.com/v1/schedule/{d}"), timeout=30) as f:
            return [g for wk in json.load(f)["gameWeek"] if wk["date"] == d for g in wk["games"]]
    sched = health.attempt("NHL schedule", lambda: schedule(day))
    if sched is None:
        if not preview:
            health.finish()
        raise RuntimeError("NHL schedule unavailable after retries")
    import paper
    todays = [g for g in sched if g["gameType"] == 2 and g.get("gameScheduleState", "OK") not in paper.POSTPONED]
    postponed = {(g["awayTeam"]["abbrev"], g["homeTeam"]["abbrev"]) for g in sched  # not played tonight: off the slate
                 if g["gameType"] == 2 and g.get("gameScheduleState") in paper.POSTPONED}  # (and out of the log, below)
    yday = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
    # back-to-back = played a real game yesterday (the effect was measured on regular-season games;
    # preseason and postponed games don't count)
    tired = {g[s]["abbrev"] for g in (health.attempt("NHL schedule (yesterday)", lambda: schedule(yday)) or [])
             if g["gameType"] in (2, 3) and g.get("gameScheduleState", "OK") == "OK"
             for s in ("homeTeam", "awayTeam")}
    import elimination  # teams already out of the playoffs allow more goals (March-April; none out = no change)
    standings = health.attempt("NHL standings", elimination.standings, [])  # also the game notes' records and streaks
    try:
        out_now = elimination.out_teams(standings, season) if standings else set()
    except Exception as e:
        print(f"(elimination check skipped: {type(e).__name__}: {e})")
        out_now = set()
    if not todays:
        print(f"No regular-season games on {day}.")
        if preview:
            save_preview(day, [])
            return
        if postponed and day == date.today().isoformat():  # tonight's only games were postponed
            paper.remove_games(day, postponed)
        if day == date.today().isoformat():  # no games tonight: past games still have to be settled
            self_check()
        health.finish()
        return
    dfo = health.attempt("DailyFaceoff goalies", lambda: dailyfaceoff(day), {}, must=True)
    an = {}  # Action Network's scoreboard: one download for the opening line, the current line and every book's line

    def an_rows(parse):
        """parse(this run's scoreboard). An empty or failed one isn't kept, so a retry downloads it again (as before)."""
        data = an.pop("data", None) or odds.scoreboard(date.fromisoformat(day))
        rows = parse(data)
        if rows:
            an["data"] = data
        return rows
    lines = {}
    for book, label in ((30, "open"), (15, "now")):
        rows = health.attempt(f"Action Network {label} lines", lambda b=book: an_rows(
            lambda data: odds.day_games(date.fromisoformat(day), b, completed_only=False, data=data)), [], must=True)
        for r in rows:
            key = (grade.ABBR.get(r["home"], r["home"]), grade.ABBR.get(r["away"], r["away"]))
            lines.setdefault(key, {})[label] = r
    shop = {}  # (home, away) -> [(book name, total, over, under)] for real sportsbooks
    import books

    def all_books():
        names = books.book_names()
        return [(r, names) for r in an_rows(lambda data: books.day_all_books(date.fromisoformat(day), completed_only=False, data=data))]
    for r, names in health.attempt("Sportsbook lines", all_books, [], must=True):
        if r["book"] in books.NOT_BOOKS:
            continue
        key = (grade.ABBR.get(r["home"], r["home"]), grade.ABBR.get(r["away"], r["away"]))
        name = names.get(r["book"], str(r["book"]))
        if books.mine(name):  # only the books the owner bets
            shop.setdefault(key, []).append((name, r["total"], int(r["over"]), int(r["under"])))
    # games not started that Action Network has no current line for: DraftKings from ESPN, else the last saved line
    # (odds.fill_lines; the opening line never comes from ESPN). Action Network's own failure still counts (alerts, retries).
    now_utc0 = pd.Timestamp.now(tz="UTC")
    upcoming = [(g["homeTeam"]["abbrev"], g["awayTeam"]["abbrev"]) for g in todays if pd.Timestamp(g["startTimeUTC"]) > now_utc0]
    missing = [k for k in upcoming if not (lines.get(k) or {}).get("now")]
    espn = {}
    if missing:
        espn = odds.espn_lines(health.attempt("ESPN odds (backup)", lambda: odds.espn_scoreboard(date.fromisoformat(day)), {}, waits=[]))
    elif upcoming and not preview:  # also the line check's second feed (self_check): not needed as a backup, so a
        try:                        # failure only skips that check
            espn = odds.espn_lines(odds.espn_scoreboard(date.fromisoformat(day)))
        except Exception as e:
            print(f"(ESPN odds for the line check failed: {type(e).__name__}: {e}; check skipped)")
    espn_odds = espn  # for the line check at the end of the run (the name espn is reused below for ESPN injuries)
    saved = {}
    if missing and not preview:
        today_log = paper.read_log()
        for r in today_log[today_log.date == day].itertuples():
            ln_ = odds.norm_line(r.bet_total_now, r.bet_over_now, r.bet_under_now)
            if ln_:
                saved[(r.home, r.away)] = (ln_, r.line_src_now if isinstance(r.line_src_now, str) else None)
    line_src = odds.fill_lines(lines, upcoming, espn, saved)
    for k, src_name in line_src.items():
        if src_name == odds.BACKUP and not shop.get(k):  # Best over during an outage: DraftKings (one of the owner's books)
            n_ = lines[k]["now"]
            shop[k] = [("DraftKings", n_["total"], n_["over"], n_["under"])]
    if not preview:
        odds.line_health(health, missing, odds.no_line(lines, upcoming))
    import confirm  # second and third sources for starting goalies (+ Rotowire injuries)
    if preview:  # both only list today's games: their starters would be wrong for another day
        (rw_goalies, rw_injuries), gp_goalies = ({}, {}), {}
    else:
        rw_goalies, rw_injuries = health.attempt("Rotowire", confirm.rotowire, ({}, {}), must=True)
        gp_goalies = health.attempt("GoaliePost", confirm.goaliepost, {}, must=True)
    # starting goalies: DailyFaceoff + Rotowire + GoaliePost combined (confirm.combine)
    dfo_by_team = {t["abbrev"]: dfo.get(norm_name(f'{t["placeName"]["default"]} {t["commonName"]["default"]}'), (None, None))
                   for g in todays for t in (g["homeTeam"], g["awayTeam"])}
    goalie_calls = {t: confirm.combine(r) for t, r in confirm.gather(dfo_by_team, rw_goalies, gp_goalies).items()}
    if not preview and day == date.today().isoformat() and pd.Timestamp.now(tz="America/New_York").hour < TRUST_CONFIRMED_HOUR:
        goalie_calls = rest_b2b_starters(goalie_calls, tired, yday, pd.read_csv(goalies.STARTS))
    import injuries
    espn_note = []

    def espn():
        rows, note = injuries.fetch_or_last(injuries.fetch)
        if note:
            espn_note.append(note)
        return rows
    injured = health.attempt("ESPN injuries", espn, [], must=True)
    have_injuries = bool(injured)  # without the injury list, an injured player would look like one coming back
    if espn_note:  # the run uses the saved list (under 6 h old), but ESPN is down: a failing source (retries + alert)
        print(f"({espn_note[-1]})")
        health._results["ESPN injuries"] = espn_note[-1]
    injured = confirm.add_rotowire_injuries(injured, rw_injuries)
    import lineups  # projected lineups (DailyFaceoff) vs official NHL rosters: healthy scratches, late changes
    playing = [t["abbrev"] for g in todays for t in (g["homeTeam"], g["awayTeam"])]
    # lineups, rosters and club stats only for games not started: a started game's log row, run history, projection
    # moves, key players and notes are frozen at puck drop, so nothing reads them (no request = none refused)
    to_play = [t for k in upcoming for t in k]
    lineup_info = health.attempt("DailyFaceoff lineups", lambda: lineups.outs(day, to_play), {}, must=True) if to_play else {}
    injured = injuries.merge_lineups(injured, lineup_info)
    team_gp = health.attempt("NHL team skater games", lambda: injuries.team_gp(to_play, season), {}, must=True) if to_play else {}
    tg = injuries.team_games_this_season(games, season)
    try:  # remove missing regulars, replace with replacement-level players
        inj = injuries.adjustments(injured, season, tg, team_gp)
    except Exception as e:
        print(f"(couldn't compute injury adjustments: {e}; projecting without them)")
        inj, have_injuries = {}, False
    # the other half: players back from missing games or new in a trade, players traded away (injuries.arrivals).
    # Credit only for skaters in DailyFaceoff's lineup (lineups.dressed): tonight's, or last game's until tonight's is posted.
    # No usable lineup = an empty roster: no back / new credit for that team, traded-away players still come off.
    back = {}
    if have_injuries:
        rosters = {t: lineups.dressed(lineup_info.get(t)) for t in to_play}
        if [t for t in to_play if not rosters[t]]:
            print(f"(no DailyFaceoff lineup for {', '.join(t for t in to_play if not rosters[t])}: no returning-player credit)")
        try:
            back = injuries.arrivals(season, tg, team_gp, rosters, {t: v.get("ids", set()) for t, v in inj.items()})
        except Exception as e:
            print(f"(couldn't compute returning players: {e}; projecting without them)")
    for t, b in back.items():
        ij = inj.setdefault(t, {"off": 1.0, "def": 1.0, "out": [], "dtd": []})
        ij["off"], ij["def"] = ij["off"] * b["off"], ij["def"] * b["def"]
        ij["out"] = ij["out"] + [(f"{nm} (traded)", d_off, d_def) for nm, d_off, d_def in b["traded"]]
        ij["back"] = b["back"]
    no_inj = {"off": 1.0, "def": 1.0, "out": [], "dtd": []}
    st = pd.read_csv(goalies.STARTS)
    recent = st[(st.started == 1) & (st.season >= st.season.max() - 1)].sort_values("gameId")

    def starter(team_abbrev, team_name):
        name, status, _, pid = goalie_calls.get(team_abbrev, (None, None, "", None))
        if name:
            pid = pid or goalie_id(st, name, team_abbrev)
            return name, pid, status  # no id = no history in the goalie file: rated as an average goalie
        # fallback: whoever started most of the team's last 10 games
        r = recent[recent.team == team_abbrev].tail(10)
        if not len(r):
            return "unknown", None, "-"
        p = r.playerId.mode()[0]
        return r[r.playerId == p].name.iloc[0], p, "guess: usual starter"

    def over_ev(total, over, x, gap):
        """Model expected profit per 1 unit on the OVER (a 6 can push; a 6.5 can't)."""
        p_win = p_from(cal, int(np.floor(total)) + 1, x, gap)
        p_push = p_from(cal, 6, x, gap) - p_from(cal, 7, x, gap) if total == 6 else 0.0
        return p_win * float(grade.payout(over)) - (1 - p_win - p_push)

    def best_over(key, x, gap):
        """Best OVER at 6 or 6.5 across sportsbooks, by model expected value."""
        opts = [(over_ev(t, o, x, gap), b, t, o, u) for b, t, o, u in shop.get(key, []) if t in (6.0, 6.5)]
        return max(opts) if opts else None

    def fmt(ln):
        if not ln:
            return "-"
        u = ln.get("under")
        return f"{ln['total']:g} o{ln['over']:+d}/u{'?' if u is None else f'{u:+d}'}"

    flagged, log_rows, starters = [], [], {}  # starters: {team: (goalie name, NHL id)} for the game notes' goalie form
    print(f"{day}  (high-scoring = projected {cutoff:.2f}+ goals for that team)\n")
    for g in todays:
        h, a = g["homeTeam"]["abbrev"], g["awayTeam"]["abbrev"]
        hname = f'{g["homeTeam"]["placeName"]["default"]} {g["homeTeam"]["commonName"]["default"]}'
        aname = f'{g["awayTeam"]["placeName"]["default"]} {g["awayTeam"]["commonName"]["default"]}'
        hg, hp, hs = starter(h, hname)
        ag, ap, as_ = starter(a, aname)
        starters[h], starters[a] = (hg, hp), (ag, ap)
        lh, la, det = project(h, a, hp, ap, h in tired, a in tired, detail=True, season=season)
        ih, ia = inj.get(h, no_inj), inj.get(a, no_inj)
        fh_inj, fa_inj = ih["off"] * ia["def"], ia["off"] * ih["def"]  # own injuries + opponent's injured defenders
        lh, la = lh * fh_inj, la * fa_inj
        det["home"]["inj"], det["away"]["inj"] = fh_inj - 1, fa_inj - 1
        fh_el, fa_el = elimination.factors(h in out_now, a in out_now)
        lh, la = lh * fh_el, la * fa_el
        det["home"]["elim"], det["away"]["elim"] = fh_el - 1, fa_el - 1
        x, gap = lh + la, abs(lh - la)
        p7 = p_from(cal, 7, x, gap)
        ln = lines.get((h, a), {})
        cur = ln.get("now") or ln.get("open")
        high_h, high_a = bool(both_high(lh, lh, cutoff)), bool(both_high(la, la, cutoff))  # same 3-decimal test as the flag
        flag = bool(both_high(lh, la, cutoff)) and cur is not None and cur["total"] in FLAG_LINES
        star = "  *** OVER FLAG ***" if flag else ""
        print(f"{a:>3} @ {h:<3}  proj {x:4.2f} ({a} {la:.2f}{'+' if high_a else ''}, {h} {lh:.2f}{'+' if high_h else ''})"
              f"   P(7+) {p7:5.1%}{star}")
        line_txt = f"open {fmt(ln.get('open'))}   now {fmt(ln.get('now'))}"
        if cur:
            k = int(np.floor(cur["total"])) + 1  # smallest total that wins the over
            if k in cal:  # calibration covers totals 4-9; an odd line (9.5, 2.5) just skips this
                line_txt += f"   model P(over {cur['total']:g}) {p_from(cal, k, x, gap):.1%}"
        print(f"     {line_txt}")
        best = best_over((h, a), x, gap)
        if best:
            ev, bk, bt, bo, bu = best
            others = ", ".join(f"{b} {t:g} {o:+d}" for b, t, o, u in sorted(shop[(h, a)]) if b != bk)
            print(f"     best over 6/6.5: {bk} o{bt:g} {bo:+d}   others: {others}")
        print(f"     G: {ag} ({as_}, {project.goalie_skill(ap):+.1%}) vs {hg} ({hs}, {project.goalie_skill(hp):+.1%})"
              + (f"   back-to-back: {', '.join(sorted(tired & {h, a}))}" if tired & {h, a} else "")
              + (f"   eliminated: {', '.join(sorted(out_now & {h, a}))}" if out_now & {h, a} else ""))
        for t, ii in ((a, ia), (h, ih)):
            if ii["out"] or ii["dtd"]:
                print(f"     injuries {t}: " + ", ".join(
                    f"{n} out ({-o * 100:+.1f}% GF)" if abs(o) >= abs(d) else f"{n} out ({d * 100:+.1f}% GA)" for n, o, d in ii["out"])
                      + (" | day-to-day: " + ", ".join(ii["dtd"]) if ii["dtd"] else ""))
            if ii.get("back"):
                print(f"     back / new {t}: " + ", ".join(
                    f"{n} ({k}, {o * 100:+.1f}% GF)" if o >= d else f"{n} ({k}, {-d * 100:+.1f}% GA)" for n, o, d, k in ii["back"]))
        if flag:
            flagged.append(f"{a} @ {h} OVER {cur['total']:g} ({cur['over']:+d})"
                           + (f" -> best: {best[1]} o{best[2]:g} {best[3]:+d}" if best else ""))
        op = ln.get("open")
        tr = trends.compute(games, day, h, a)  # recent form + head-to-head (context only, not in the projection)
        log_rows.append({"start_utc": g["startTimeUTC"], "game_id": g.get("id"), "date": day, "away": a, "home": h, "proj": round(x, 3), "proj_away": round(la, 3),
                         "proj_home": round(lh, 3), "cutoff": round(cutoff, 3), "flag": bool(flag), "p7": round(p7, 4),
                         "away_goalie": f"{ag} ({as_})", "home_goalie": f"{hg} ({hs})",
                         "open_total": op["total"] if op else None, "open_over": op["over"] if op else None,
                         "bet_total": cur["total"] if cur else None, "bet_over": cur["over"] if cur else None,
                         "bet_under": cur["under"] if cur else None,
                         "line_src": (line_src.get((h, a), odds.CONSENSUS) if ln.get("now") else odds.CONSENSUS) if cur else None,
                         "best_book": best[1] if best else None, "best_total": best[2] if best else None,
                         "best_over": best[3] if best else None, "best_under": best[4] if best else None,
                         "logged_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                         "away_b2b": a in tired, "home_b2b": h in tired,
                         "away_goalie_now": f"{ag} ({as_})", "home_goalie_now": f"{hg} ({hs})",
                         "away_goalie_src": goalie_calls.get(a, (None, None, None))[2] or None,
                         "home_goalie_src": goalie_calls.get(h, (None, None, None))[2] or None,
                         "updated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                         "away_out": "; ".join(f"{n}|{o:.4f}|{d:.4f}" for n, o, d in ia["out"]) or None,
                         "home_out": "; ".join(f"{n}|{o:.4f}|{d:.4f}" for n, o, d in ih["out"]) or None,
                         "away_back": "; ".join(f"{n} ({k})|{o:.4f}|{d:.4f}" for n, o, d, k in ia.get("back", [])) or None,
                         "home_back": "; ".join(f"{n} ({k})|{o:.4f}|{d:.4f}" for n, o, d, k in ih.get("back", [])) or None,
                         "away_dtd": ", ".join(ia["dtd"]) or None, "home_dtd": ", ".join(ih["dtd"]) or None,
                         "away_lineup": lineup_label(lineup_info.get(a)), "home_lineup": lineup_label(lineup_info.get(h)),
                         **tr,
                         **{f"{s}_{c}": round(v, 4) for s in ("away", "home") for c, v in det[s].items()}})
        log_rows[-1]["call"] = dashboard.call(SimpleNamespace(**log_rows[-1]), bool(flag))  # saved: later tier changes never rewrite it
    print("\n(goalie % = share of expected goals stopped beyond average; higher = better)")
    print("OVER FLAG = both teams high-scoring (marked +) and the line is 6 or 6.5. Overs only, never 5.5.")
    print("Always bet the 'best over' book: line shopping added ~+2 pts ROI in the backtest.")
    print("Model uses 2020-21 onward only. Tested 2021-26: +2.8% ROI at open, +3.0% at close, 54-55% wins"
          " (+2 pts more with line shopping). Small, unproven edge: judge it on live paper trading.")
    print("\nTODAY'S FLAGS: " + ("; ".join(flagged) if flagged else "none"))
    what = f"{health.plural(len(log_rows), 'game')} for {date.fromisoformat(day):%a, %b %-d}" if log_rows else f"no NHL games on {date.fromisoformat(day):%a, %b %-d}"
    what += ("; flags: " + "; ".join(flagged)) if flagged else "; no flags" if log_rows else ""
    if preview:
        save_preview(day, log_rows)
        late = [k for k, v in health._results.items() if v]  # tomorrow's lines often aren't posted yet overnight
        health.note(f"✓ Tomorrow preview: {what}" + (f" (no data yet from {', '.join(late)})" if late else ""))
        return
    logged = ""
    if day == date.today().isoformat():  # never log past dates: that would be hindsight
        with open(paths.data("last_run.txt"), "w") as f:  # shown on the dashboard
            f.write(pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d %H:%M %Z") + "\n")
        added, upgraded = paper.log_games(log_rows)
        paper.fill_calls()  # rows logged before calls were saved: once
        if postponed:  # postponed / cancelled after an earlier run logged it
            paper.remove_games(day, postponed)
        import store  # run history in Supabase (skipped when not configured; never stops the run)
        store.record_run(day, log_rows, sources={"dailyfaceoff": bool(dfo), "lines": bool(lines), "sportsbooks": bool(shop),
                                                 "lineups": bool(lineup_info), "injuries": bool(inj)})
        health._results.update(dict.fromkeys(health.SIDE))  # each saved fine unless warn() says otherwise

        def warn(name, msg):  # a side feature failed: the dashboard keeps its last one, so it's a failing check
            print(f"({msg})")  # (Not working line + alert after 2 runs; never a retry: health.NO_RETRY)
            health.note(f"⚠ {msg}")
            health._results[name] = msg
        rk = None
        try:  # team rankings for the dashboard (each team vs a league-average opponent)
            rk = sm.team_rankings(project, set(games[games.season >= season - 1].home), season, games)
            rk.to_csv(paths.data("team_rankings.csv"), index=False)
            sm.save_rankings_day(rk, day)
        except Exception as e:
            warn("Team rankings", f"Team rankings not saved ({type(e).__name__}: {e}): the dashboard keeps the last ones")
        try:  # over / under performance vs the model and vs xG + schedule faced, season + last 30/14/7 days (dashboard 'Form', context only)
            trends.team_form(proj, games, day, season, rk).to_csv(paths.data("team_form.csv"), index=False)
        except Exception as e:
            warn("Team form", f"Team form not saved ({type(e).__name__}: {e}): the Form view keeps the last one")
        try:  # records, last 10, streaks, starters' season / last-5 numbers for the game notes (src/notes.py), frozen at puck drop
            import notes
            now_utc = pd.Timestamp.now(tz="UTC")
            notes.form_snapshot(day, standings, starters, {t["abbrev"] for g in todays if pd.Timestamp(g["startTimeUTC"]) <= now_utc
                                                           for t in (g["homeTeam"], g["awayTeam"])}, season)
        except Exception as e:
            warn("Game notes form", f"Form for the game notes not saved ({type(e).__name__}: {e})")
        try:  # each team's top 5 attackers / defenders and whether they play (dashboard 'Key players')
            path = paths.data(f"key_players/{day}.json")  # one file per day, kept for the results pages
            old = json.load(open(path)) if os.path.exists(path) else {}
            now_utc = pd.Timestamp.now(tz="UTC")
            started = {t["abbrev"] for g in todays if pd.Timestamp(g["startTimeUTC"]) <= now_utc for t in (g["homeTeam"], g["awayTeam"])}
            frozen = {t: old["teams"][t] for t in playing if t in started and t in old.get("teams", {})}  # as at puck drop
            rost = {t: (lineup_info.get(t) or {}).get("names") or {p: n for p, n, _ in lineups.nhl_roster(t)}
                    for t in playing if t not in frozen}  # a frozen team's roster isn't asked for
            kp = injuries.key_players({t: list(v) for t, v in rost.items()}, injured, lineup_info, season,
                                      injuries.team_games_this_season(games, season), team_gp=team_gp,
                                      names={p: n for v in rost.values() for p, n in v.items()})
            kp = {t: frozen[t] if t in frozen else kp[t] for t in playing if t in frozen or t in kp}
            at = pd.Timestamp.now(tz="America/New_York").strftime("%-I:%M %p")
            base = old.get("baseline") or {"at": at, "teams": {}}  # the day's first run: top-3 attackers and their status
            for t, v in kp.items():
                base["teams"].setdefault(t, [{k: p_[k] for k in ("name", "status", "impact")} for p_ in v["off"][:3]])
            changes = injuries.lineup_changes(base["teams"], kp, old.get("changes", {}), at, frozen=started)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump({"date": day, "teams": kp, "baseline": base, "changes": changes}, f, separators=(",", ":"))
        except Exception as e:
            warn("Key players", f"Key players not saved ({type(e).__name__}: {e}): the dashboard keeps the last ones")
        try:  # how each game's projection moved today (dashboard 'How the projection moved'), frozen at puck drop
            import moves
            now_utc = pd.Timestamp.now(tz="UTC")
            moves.record(day, log_rows, {f"{g['awayTeam']['abbrev']}@{g['homeTeam']['abbrev']}" for g in todays
                                         if pd.Timestamp(g["startTimeUTC"]) <= now_utc})
        except Exception as e:
            warn("Projection moves", f"Projection moves not saved ({type(e).__name__}: {e})")
        try:  # games already under way: record who actually started (NHL box score)
            paper.update_actual_starters()
        except Exception as e:
            print(f"(couldn't record actual starters: {e})")
        store.sync_log(paper.read_log())
        print(f"(paper log: {added} new games, {upgraded} newly flagged, in {paper.LOG})")
        logged = (f"; logged {health.plural(added, 'new game')}" if added else "") + (f"; {upgraded} newly flagged" if upgraded else "")
        self_check({k: lines[k]["now"] for k in upcoming if line_src.get(k) == odds.CONSENSUS}, shop, espn_odds)
    health.note(f"✓ Projected {what}{logged}")
    bad = health.finish()
    print("(all data sources OK)" if not bad else f"(still failing after retries: {', '.join(bad)})")
    health.note("✓ Data sources: all OK" if not bad else
                "✗ Data sources still failing after retries: " + "; ".join(f"{b} ({health._results[b]})" for b in bad))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "today"
    if cmd == "preview":  # tomorrow (Eastern), for the dashboard's Tomorrow preview tab
        today((date.today() + timedelta(days=1)).isoformat(), preview=True)
    elif cmd == "stats":  # once a day: MoneyPuck + goalie history + skater stats + team speed (moneypuck.yml)
        sys.exit(1 if daily_stats() else 0)
    else:
        backtest() if cmd == "backtest" else today(sys.argv[2] if len(sys.argv) > 2 else None)
