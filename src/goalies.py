"""Goalie data: who started each game (NHL stats API) and each goalie's
game-by-game goals vs expected goals faced (MoneyPuck)."""
import io
import json
import os
import time
import urllib.error
import urllib.request

import pandas as pd
import paths

STARTS = paths.data("goalie_starts.csv")
GOALIE_GAMES = paths.data("goalie_games.csv")
MP_GOALIE = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/regular/goalies/{}.csv"
# one page of a season's goalie games, sorted so the pages don't overlap: {0} = first row, {1} = season id (20262027).
# Since Dec 17 2026 the feed answers HTTP 400 to limit=-1 (all rows) and to requests without the sort and
# factCayenneExp that NHL.com sends; from Nov 20 limit=-1 had answered only 100 rows. 100 a page works.
NHL_LOG = ("https://api.nhle.com/stats/rest/en/goalie/summary?isAggregate=false&isGame=true"
           "&sort=%5B%7B%22property%22:%22gameId%22,%22direction%22:%22ASC%22%7D,"
           "%7B%22property%22:%22playerId%22,%22direction%22:%22ASC%22%7D%5D"
           "&start={0}&limit=100&factCayenneExp=gamesPlayed%3E%3D1"
           "&cayenneExp=gameTypeId=2%20and%20seasonId%3C={1}%20and%20seasonId%3E={1}")


def get(url, tries=4):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as f:
                return f.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1:
                raise
            time.sleep(30 * (i + 1))  # rate limited: back off


def season_log(season_id):
    """Every goalie game of one season from the NHL stats feed, a page (NHL_LOG) at a time."""
    data = []
    while True:
        page = json.loads(get(NHL_LOG.format(len(data), season_id)))
        data += page["data"]
        if not page["data"] or len(data) >= page["total"]:
            return data


def refresh(seasons):
    """Re-download starts for `seasons`, then MoneyPuck files only for goalies
    who have played a game we don't have yet. Returns (goalies re-downloaded, goalies still missing a game:
    MoneyPuck posts some goalie files minutes after its team file, Nov 4 2026)."""
    old = pd.read_csv(STARTS) if os.path.exists(STARTS) else pd.DataFrame()
    rows = []
    for s in seasons:
        data = season_log(f"{s}{s + 1}")
        rows += [{"season": s, "gameId": d["gameId"], "team": d["teamAbbrev"], "playerId": d["playerId"],
                  "name": d["goalieFullName"], "started": d["gamesStarted"]} for d in data]
    new = pd.DataFrame(rows, columns=["season", "gameId", "team", "playerId", "name", "started"])
    if len(old):
        for s in seasons:  # an empty / much shorter answer is an outage, not the season: keep the saved starts
            had, got = int((old.season == s).sum()), int((new.season == s).sum())
            if had and got < 0.8 * had:
                import health
                # a failure (source alert), not just a summary note: Nov 20 - Dec 16 2026 the feed answered 100 rows
                # every morning and the saved copy quietly stayed at Nov 19 (goalie ratings frozen, no alert)
                health._results[f"NHL goalie starts {s}"] = f"the feed returned {got} rows (saved copy has {had}); kept the saved copy"
                new = pd.concat([new[new.season != s], old[old.season == s]])
        new = pd.concat([old[~old.season.isin(seasons)], new])
    new.to_csv(STARTS, index=False)

    have = pd.read_csv(GOALIE_GAMES) if os.path.exists(GOALIE_GAMES) else pd.DataFrame(columns=["playerId"])
    known = set(zip(have.playerId, have.gameId)) if len(have) else set()
    cur = new[new.season.isin(seasons)]  # only chase games from the seasons being refreshed
    need = {p for p, g in zip(cur.playerId, cur.gameId) if (p, g) not in known}
    parts = [have[~have.playerId.isin(need)]]
    for i, pid in enumerate(sorted(need)):
        time.sleep(1.5)  # be polite to MoneyPuck
        print(f"  goalie {i + 1}/{len(need)}", end="\r")
        try:
            d = pd.read_csv(io.BytesIO(get(MP_GOALIE.format(pid))))
            d = d[d.situation == "all"]
            parts.append(d[["playerId", "season", "gameId", "gameDate", "name", "xGoals", "goals"]])
        except Exception as e:
            print(f"  skip goalie {pid}: {e} (keeping their saved history)")
            parts.append(have[have.playerId == pid])  # a failed download must never erase what we had
    if need:
        print()
    out = pd.concat(parts)
    out.to_csv(GOALIE_GAMES, index=False)
    now_have = set(zip(out.playerId, out.gameId)) if "gameId" in out else set()  # no file yet + every download failed
    return len(need), len({p for p, g in zip(cur.playerId, cur.gameId) if (p, g) not in now_have})
