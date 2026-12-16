"""End-to-end test of the lineup report with a stubbed MLB API (no internet).   python3 tests/test_lineup_flow.py"""
import argparse
import datetime as dt
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import lineup as L
import mlbapi as API
import synthetic
from model import MatchupModel

tables, truth = synthetic.make(n_days=120, n_bat=120, n_pit=60, pa_per_day=450, seed=12)
today = dt.date(2025, 4, 1) + dt.timedelta(days=120)
POSS = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "C", "SS", "OF", "1B"]
roster = [dict(id=1000 + i, name=f"Hitter {i}", pos=POSS[i], bats=str(truth["bats"][i])) for i in range(13)]
API.risp_stats = lambda ids, season: {i: {"ab": 100 + i % 50, "h": 20 + i % 17, "avg": (20 + i % 17) / (100 + i % 50)} for i in ids if i % 5}
API.roster_hitters = lambda team_id, date: list(roster)
team = dict(id=1, name="Test Team", abbr="TST")
pitcher = dict(id=5003, name="Test Pitcher", throws=str(truth["throws"][3]))
args = argparse.Namespace(exclude=None, no_positions=False)
model = MatchupModel(tables)
r = L.run_matchup(team, pitcher, today, model, args, {1004: 4.0})
text = L.report_text(r, True)
print(text)
assert len(r["lineup"]) == 9 and {x["slot"] for x in r["lineup"]} == set(C.SLOTS)
C.OUTDIR = tempfile.mkdtemp()
tag = L.save_outputs(r, text, True)                                  # default: the PDF only
assert os.listdir(C.OUTDIR) == [tag + ".pdf"], os.listdir(C.OUTDIR)
tag = L.save_outputs(r, text, True, txt=True, csv_file=True)         # extras only when asked for
assert {tag + ".pdf", tag + ".txt", tag + ".csv"} == set(os.listdir(C.OUTDIR))
args.no_positions = True
r2 = L.run_matchup(team, None, today, model, args, {})
print(L.report_text(r2, False)[:600])
# interactive prompts
answers = iter(["", ])
print("\nALL FLOW TESTS PASSED")
