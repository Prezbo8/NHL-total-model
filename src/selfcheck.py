"""Hourly self-check, at the end of every model run: checks what the runs PRODUCED (the paper log), not whether each
fetch 'worked'. Nov 20 - Dec 16 2026 every run worked while the goalie files stayed at Nov 19, so this asks the data:
are past games settled, are actual starters recorded, did each goalie source and DailyFaceoff's lineups really cover
the teams that played. Each problem is a failing check (model.today -> health): the dashboard's 'Not working' line and
an alert after 2 runs in a row (no 5-minute retries: health.NO_RETRY). The morning data check is model.stale_inputs."""
import pandas as pd

SETTLE_HOURS = 6       # a game is final ~3 h after puck drop and every run settles: 6 h without a score = stuck
STARTERS_HOURS = 4     # box score starters exist from puck drop and every run records them
STARTERS_DAYS = 7      # paper.record_actual_starters' own retry window
LOOKBACK_HOURS = 24    # source coverage: the games that started in the last day, as their sources stood at puck drop
MIN_TEAMS = 6          # ... judged only with at least 3 games
GOALIE_SOURCES = ("DailyFaceoff", "Rotowire", "GoaliePost")
GOALIE_MIN = 0.5       # a source naming a starter for under half the teams is broken (Nov 1 - Dec 16 2026: 98%+ each)
LINEUP_MAX_OLD = 0.75  # 3 in 4 teams on last game's lineup = DailyFaceoff isn't posting (worst night then: 50%)

NAMES = (["Results not settled", "Actual starters not recorded"] + [f"{s} goalies incomplete" for s in GOALIE_SOURCES]
         + ["Starting goalie unknown at puck drop", "DailyFaceoff lineups out of date"])
# the once-a-day run's data check (model.stale_inputs), listed with these on the dashboard's 'Data checks'
MORNING = ["Goalie starts out of date", "Goalie stats out of date", "Skater stats out of date", "Team speed out of date"]


def run(d, now=None):
    """{check name: problem} for the paper log `d` (paper.read_log()) at `now` (UTC); {} = all good."""
    now = now or pd.Timestamp.now(tz="UTC")
    hours = (now - pd.to_datetime(d.start_utc, utc=True, errors="coerce")).dt.total_seconds() / 3600
    first = lambda x: f"{x.date.iloc[0]} {x.away.iloc[0]}@{x.home.iloc[0]}"
    out = {}
    x = d[(hours > SETTLE_HOURS) & d.final_total.isna()].sort_values("date")
    if len(x):
        out["Results not settled"] = f"{len(x)} games started {SETTLE_HOURS}+ hours ago have no final score (first: {first(x)})"
    x = d[(hours > STARTERS_HOURS) & (hours < STARTERS_DAYS * 24)
          & (d.away_goalie_actual.isna() | d.home_goalie_actual.isna())].sort_values("date")
    if len(x):
        out["Actual starters not recorded"] = (f"{len(x)} games started {STARTERS_HOURS}+ hours ago have no starter from the "
                                               f"NHL box score (first: {first(x)})")
    x = d[(hours >= 0) & (hours < LOOKBACK_HOURS)]
    n = 2 * len(x)
    if n < MIN_TEAMS:
        return out
    src = pd.concat([x.away_goalie_src, x.home_goalie_src]).fillna("").astype(str)
    for s in GOALIE_SOURCES:
        k = int(src.str.contains(f"{s}:", regex=False).sum())
        if k < GOALIE_MIN * n:
            out[f"{s} goalies incomplete"] = f"named a starting goalie for {k} of the {n} teams that played in the last {LOOKBACK_HOURS} h"
    k = int((src == "").sum())
    if k:
        out["Starting goalie unknown at puck drop"] = f"no source named a starter for {k} of the {n} teams that played in the last {LOOKBACK_HOURS} h"
    lu = pd.concat([x.away_lineup, x.home_lineup])
    k = int((lu.isna() | lu.astype(str).str.lower().str.startswith("last game")).sum())
    if k >= LINEUP_MAX_OLD * n:
        out["DailyFaceoff lineups out of date"] = f"{k} of the {n} teams that played in the last {LOOKBACK_HOURS} h used last game's lineup"
    return out
