"""Hourly self-check, at the end of every model run: checks what the runs PRODUCED (the paper log), not whether each
fetch 'worked'. Nov 20 - Dec 16 2026 every run worked while the goalie files stayed at Nov 19, so this asks the data:
are past games settled, are actual starters recorded, did each goalie source and DailyFaceoff's lineups really cover
the teams that played; and do tonight's betting lines agree with the owner's books and a second feed (lines()).
Each problem is a failing check (model.today -> health): the dashboard's 'Not working' line and
an alert after 2 runs in a row (no 5-minute retries: health.NO_RETRY). The morning data check is model.stale_inputs."""
import pandas as pd

SETTLE_HOURS = 6       # a game is final ~3 h after puck drop; every run first settles the games from BEFORE today
                       # (paper.settle), so a game counts once its day is over and it started 6+ h ago (Dec 18-20 2026: each
                       # afternoon game alarmed from 6 h after puck drop until the 12:01 AM run settled it)
STARTERS_HOURS = 4     # box score starters exist from puck drop and every run records them
STARTERS_DAYS = 7      # paper.record_actual_starters' own retry window
LOOKBACK_HOURS = 24    # source coverage: the games that started in the last day, as their sources stood at puck drop
MIN_TEAMS = 6          # ... judged only with at least 3 games
GOALIE_SOURCES = ("DailyFaceoff", "Rotowire", "GoaliePost")
GOALIE_MIN = 0.5       # a source naming a starter for under half the teams is broken (Nov 1 - Dec 16 2026: 98%+ each)
LINEUP_MAX_OLD = 0.75  # 3 in 4 teams on last game's lineup = DailyFaceoff isn't posting (worst night then: 50%)
RUNS_APART = 60        # a goalie-source or lineup check fails only when the teams it misses were saved by runs this many
                       # minutes apart (updated_at): one bad run (DailyFaceoff refuses GitHub for 5-20 min a few times a week)
                       # can't fail a check for the 24 h its games stay in the lookback; a broken source misses run after run

NAMES = (["Results not settled", "Actual starters not recorded"] + [f"{s} goalies incomplete" for s in GOALIE_SOURCES]
         + ["Starting goalie unknown at puck drop", "DailyFaceoff lineups out of date"])
# the once-a-day run's data check (model.stale_inputs), listed with these on the dashboard's 'Data checks'
MORNING = ["Goalie starts out of date", "Goalie stats out of date", "Skater stats out of date", "Team speed out of date"]

# betting lines (lines(), tonight's games not started): a line that still arrives but is wrong or stuck
LINE_GAMES = 2   # games off before a check fails. Closing lines 2023-26 (500 nights): the consensus total outside all
                 # the owner's books on 2+ games of a night 0 times; Dec 17-18 2026 live: 16 of 16 games identical
LINE_GAP = 0.08  # a price is off past 8 points of no-vig over chance (closing lines: 2+ such games on 1 night in 500)
LINES = ["Consensus line off your books", "Action Network and ESPN lines disagree"]


def run(d, now=None):
    """{check name: problem} for the paper log `d` (paper.read_log()) at `now` (UTC); {} = all good."""
    now = now or pd.Timestamp.now(tz="UTC")
    hours = (now - pd.to_datetime(d.start_utc, utc=True, errors="coerce")).dt.total_seconds() / 3600
    first = lambda x: f"{x.date.iloc[0]} {x.away.iloc[0]}@{x.home.iloc[0]}"
    out = {}
    today = now.tz_convert("America/New_York").strftime("%Y-%m-%d")  # the log's dates are Eastern
    x = d[(hours > SETTLE_HOURS) & d.final_total.isna() & (d.date.astype(str) < today)].sort_values("date")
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
    src = pd.concat([x.away_goalie_src, x.home_goalie_src], ignore_index=True).fillna("").astype(str)
    saved = pd.to_datetime(pd.concat([x.updated_at, x.updated_at], ignore_index=True), errors="coerce")  # each team's last run

    def runs_apart(miss):
        """The missed teams were saved by runs RUNS_APART+ minutes apart: more than one bad run."""
        t = saved[miss].dropna()
        return len(t) > 0 and t.max() - t.min() >= pd.Timedelta(minutes=RUNS_APART)
    for s in GOALIE_SOURCES:
        named = src.str.contains(f"{s}:", regex=False)
        k = int(named.sum())
        if k < GOALIE_MIN * n and runs_apart(~named):
            out[f"{s} goalies incomplete"] = f"named a starting goalie for {k} of the {n} teams that played in the last {LOOKBACK_HOURS} h"
    k = int((src == "").sum())
    if k:
        out["Starting goalie unknown at puck drop"] = f"no source named a starter for {k} of the {n} teams that played in the last {LOOKBACK_HOURS} h"
    lu = pd.concat([x.away_lineup, x.home_lineup], ignore_index=True)
    old = lu.isna() | lu.astype(str).str.lower().str.startswith("last game")
    k = int(old.sum())
    if k >= LINEUP_MAX_OLD * n and runs_apart(old):
        out["DailyFaceoff lineups out of date"] = f"{k} of the {n} teams that played in the last {LOOKBACK_HOURS} h used last game's lineup"
    return out


def _fair(over, under):
    """The over's no-vig win chance from American prices (-110/-110 -> 0.5)."""
    p = lambda x: 100 / (x + 100) if x > 0 else -x / (-x + 100)
    return p(over) / (p(over) + p(under))


def lines(consensus, books, espn):
    """{check name: problem} for tonight's games not started. The consensus line is checked against the owner's own
    books (both arrive in one Action Network answer, so a broken consensus shows), and Action Network's DraftKings
    against ESPN's DraftKings (a second feed: if all of Action Network froze, its books would still agree with its
    consensus). consensus: {(home, away): line}; books: {(home, away): [(book, total, over, under)]} (model's 'shop');
    espn: {(home, away): line}, {} when ESPN didn't answer (that check is skipped). Warnings only: the run keeps using
    the consensus line."""
    off, apart = [], []
    for (h, a), c in sorted(consensus.items()):
        mine = books.get((h, a)) or []
        tot = [t for _, t, _, _ in mine]
        same = [(o, u) for _, t, o, u in mine if t == c["total"]]
        if tot and not min(tot) <= c["total"] <= max(tot):
            off.append(f"{a}@{h} {c['total']:g} (your books {min(tot):g}-{max(tot):g})")
        elif same and abs(_fair(c["over"], c["under"]) - pd.Series([_fair(o, u) for o, u in same]).median()) > LINE_GAP:
            off.append(f"{a}@{h} o{c['total']:g} {c['over']:+d} (your books {', '.join(f'{o:+d}' for o, _ in same)})")
        dk, e = next((x for x in mine if x[0].split(" ")[0] in ("DK", "DraftKings")), None), espn.get((h, a))
        if dk and e:
            if dk[1] != e["total"]:
                apart.append(f"{a}@{h} {dk[1]:g} vs ESPN {e['total']:g}")
            elif e.get("under") is not None and abs(_fair(dk[2], dk[3]) - _fair(e["over"], e["under"])) > LINE_GAP:
                apart.append(f"{a}@{h} o{dk[1]:g} {dk[2]:+d} vs ESPN {e['over']:+d}")
    out = {}
    if len(off) >= LINE_GAMES:
        out[LINES[0]] = f"the consensus is off all your books on {len(off)} games: " + "; ".join(off)
    if len(apart) >= LINE_GAMES:
        out[LINES[1]] = f"DraftKings differs on {len(apart)} games (one feed is behind): " + "; ".join(apart)
    return out
