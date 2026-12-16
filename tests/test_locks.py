"""Position locks: a locked player is forced to his position, nobody else takes it, bad input is reported and ignored."""
import datetime as dt
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config as C
import data_pull as DP
import fielding as FLD
import lineup as L
import mlbapi as API
import synthetic

tables, truth = synthetic.make(n_days=100, n_bat=100, n_pit=50, pa_per_day=400, seed=3)
day = dt.date(2025, 4, 1) + dt.timedelta(days=100)
POS = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "OF", "SS", "C"]
hitters = [dict(id=1000 + i, name=f"Hitter {i}", pos=POS[i], bats=str(truth["bats"][i])) for i in range(12)]
locks, notes = L.parse_locks("Hitter 10:3B, hitter 4:ss, Nobody:SS, Hitter 2:XX, Hitter 5:3B", hitters)
assert locks == {10: "3B", 4: "SS"}, locks
assert len(notes) == 3, notes

API.find_team = lambda q: [dict(id=1, name="Chicago Cubs", abbr="CHC")]
API.find_player = lambda q, season, pitchers_only=False: [dict(id=5004, name="Test Pitcher", throws="R", team_id=2)]
API.risp_stats = lambda ids, season: {}
API.roster_hitters = lambda tid, d: hitters
DP.load_tables = lambda through=None, since=None: tables
FLD.field_runs = lambda d, verbose=True: {}
C.OUTDIR = tempfile.mkdtemp()
from model import MatchupModel
model = MatchupModel(tables)


class A:
    exclude = None
    no_positions = False
    play = "Hitter 10:3B, Hitter 4:SS"


r = L.run_matchup(dict(id=1, name="Chicago Cubs"), dict(id=5004, name="Test Pitcher", throws="R"), day, model, A, {})
slots = {x["h"]["name"]: x["slot"] for x in r["lineup"]}
assert slots.get("Hitter 10") == "3B" and slots.get("Hitter 4") == "SS", slots
assert sorted(slots.values()) == sorted(C.SLOTS), slots              # still one player at every position
assert r["locks"] and "Position locks applied" in L.report_text(r, False)
print("LOCKS OK", slots)
