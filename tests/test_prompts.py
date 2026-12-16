"""Runs lineup.py's question-and-answer loop with scripted answers and a stubbed API.   python3 tests/test_prompts.py"""
import builtins
import datetime as dt
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import data_pull as DP
import fielding as FLD
import lineup as L
import mlbapi as API
import synthetic

tables, truth = synthetic.make(n_days=100, n_bat=100, n_pit=50, pa_per_day=400, seed=3)
day = dt.date(2025, 4, 1) + dt.timedelta(days=100)
POS = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "OF", "SS", "C"]
API.find_team = lambda q: [dict(id=1, name="Chicago Cubs", abbr="CHC")] if "cub" in q.lower() else []
API.find_player = lambda q, season, pitchers_only=False: ([dict(id=5004, name="Test Pitcher", throws="R", team_id=2)] if "pitch" in q.lower() else [])
API.risp_stats = lambda ids, season: {i: {"ab": 100 + i % 50, "h": 20 + i % 17, "avg": (20 + i % 17) / (100 + i % 50)} for i in ids if i % 5}
API.roster_hitters = lambda tid, d: [dict(id=1000 + i, name=f"Hitter {i}", pos=POS[i], bats=str(truth["bats"][i])) for i in range(12)]
DP.ensure_fresh = lambda *a, **k: None
DP.load_tables = lambda through=None, since=None: tables
FLD.field_runs = lambda d, verbose=True: {}
C.OUTDIR = tempfile.mkdtemp()
answers = iter(["xyz nonsense", "cubs", "test pitcher", "Hitter 3", "", "chicago cubs", "", "", "", ""])
builtins.input = lambda prompt="": (print(prompt + "<-- scripted"), next(answers))[1]
sys.argv = ["lineup.py", "--date", day.isoformat(), "--no-pdf"]
L.main()
files = sorted(os.listdir(C.OUTDIR))
print("saved:", files)
assert files and all(f.endswith(".txt") for f in files)          # --no-pdf: a text copy is saved so the report is not lost
txt = open(os.path.join(C.OUTDIR, [f for f in files if f.endswith(".txt")][0])).read()
assert "Hitter 3" not in txt.split("OPTIMAL LINEUP")[1].split("Simulated")[0]       # excluded player is not in the lineup
print("PROMPT FLOW OK")
