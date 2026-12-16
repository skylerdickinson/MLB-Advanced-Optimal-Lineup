"""Runs optimal_run_all.py end to end with scripted answers and a stubbed API: one combined PDF.   python3 tests/test_run_all_prompts.py"""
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
import hit_hr_model as HH
import mlbapi as API
import optimal_run_all as RUN
import synthetic

tables, truth = synthetic.make(n_days=110, n_bat=100, n_pit=50, pa_per_day=400, seed=8)
day = dt.date(2025, 4, 1) + dt.timedelta(days=110)
POS = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "OF", "SS", "C"]
API.find_team = lambda q: [dict(id=1, name="Chicago Cubs", abbr="CHC")] if "cub" in q.lower() else []
API.find_player = lambda q, season, pitchers_only=False: ([dict(id=5004, name="Test Pitcher", throws="R", team_id=2)] if "pitch" in q.lower() else [])
API.risp_stats = lambda ids, season: {i: {"ab": 100 + i % 50, "h": 20 + i % 17, "avg": (20 + i % 17) / (100 + i % 50)} for i in ids if i % 5}
API.roster_hitters = lambda tid, d: [dict(id=1000 + i, name=f"Hitter {i}", pos=POS[i], bats=str(truth["bats"][i])) for i in range(12)]
DP.ensure_fresh = lambda *a, **k: None
DP.load_tables = lambda through=None, since=None: tables
FLD.field_runs = lambda d, verbose=True: {}
C.OUTDIR = tempfile.mkdtemp()
C.CACHE = tempfile.mkdtemp()
HH.MODEL_PATH = os.path.join(C.CACHE, "m.pkl")
answers = iter(["cubs", "test pitcher", "Hitter 3", "", ""])
builtins.input = lambda prompt="": (print(prompt + "<-- scripted"), next(answers))[1]
sys.argv = ["optimal_run_all.py", "--date", day.isoformat(), "--txt"]
RUN.main()
files = sorted(os.listdir(C.OUTDIR))
print("saved:", files)
assert sum(f.endswith(".pdf") for f in files) == 1 and not any(f.endswith(".csv") for f in files)    # PDF always, txt because --txt, no csv
txt = open(os.path.join(C.OUTDIR, [f for f in files if f.endswith(".txt")][0])).read()
assert "OPTIMAL LINEUP" in txt and "ARSENAL vs EACH HITTER" in txt and "WHOLE ROSTER: STRIKEOUT" in txt
pos = [txt.index(s) for s in ("PART 1 - AGAINST", "ARSENAL vs EACH HITTER", "OPTIMAL LINEUP vs", "WHOLE ROSTER", "PITCH PATH vs BAT PATH", "PART 2 - VERSUS GENERAL PITCHERS",
                              "BEST LINEUP vs ANY RIGHT-HANDER", "EVERY HITTER: projected wOBA vs ANY")]
assert pos == sorted(pos), pos          # arsenal, optimal lineup, whole roster, bat angle, pitch path, then the general part
print("RUN-ALL PROMPT FLOW OK")
