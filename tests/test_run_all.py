"""End-to-end test of optimal_run_all (training, lineup, probability table, one PDF) with a stubbed MLB API.   python3 tests/test_run_all.py"""
import argparse
import datetime as dt
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import hit_hr_model as HH
import lineup as L
import mlbapi as API
import optimal_run_all as RUN
import synthetic
from model import MatchupModel

C.CACHE = tempfile.mkdtemp()
HH.MODEL_PATH = os.path.join(C.CACHE, "m.pkl")
C.OUTDIR = tempfile.mkdtemp()
tables, truth = synthetic.make(n_days=130, n_bat=120, n_pit=60, pa_per_day=400, seed=33)
today = dt.date(2025, 4, 1) + dt.timedelta(days=130)
blob, note = RUN.prepare_models(tables, today, replay=False)
assert blob is not None and "gradient-boosted" in note, note
blob2, _ = RUN.prepare_models(tables, today, replay=False)           # second call: models are fresh, no retraining
assert blob2["through"] == blob["through"]
old, _ = RUN.prepare_models(tables, today - dt.timedelta(days=60), replay=True)   # replay of an older day trains as of that day, in memory
assert old is not None and old["through"] < blob["through"]
assert HH.load_models(today)["through"] == blob["through"]          # ...and leaves the saved current models alone

POSS = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "C", "SS", "OF", "1B"]
roster = [dict(id=1000 + i, name=f"Hitter {i}", pos=POSS[i], bats=str(truth["bats"][i])) for i in range(13)]
API.risp_stats = lambda ids, season: {i: {"ab": 100 + i % 50, "h": 20 + i % 17, "avg": (20 + i % 17) / (100 + i % 50)} for i in ids if i % 5}
API.roster_hitters = lambda team_id, date: list(roster)
team = dict(id=1, name="Test Team", abbr="TST")
pitcher = dict(id=5003, name="Test Pitcher", throws=str(truth["throws"][3]))
args = argparse.Namespace(exclude=None, no_positions=False)
blob = RUN.HH.load_models(today)
r = L.run_matchup(team, pitcher, today, MatchupModel(tables), args, {}, blob)
text = L.report_text(r, False, RUN.probability_table(r, note, tables["pa"]))
print(text[-3200:])
import re
assert "RISP" in text and "ESTIMATED RUNS PER GAME" in text
assert re.search(r"\d+-\d+ \.\d{3} \d+K", text), "past stat missing"
assert "PITCH PATH vs BAT PATH" in text
assert "ARSENAL" in text and "FIELD OUT" in text and "FOut%" in text
for x in r["lineup"]:
    p = x["p"]
    assert all(0 < p[k] < 1 for k in ("p_hit", "p_hr", "p_k", "p_out")) and p["hh_src"] == "gradient boosting"
    assert abs(p["p_k"] + p["probs"][1] + 0.010 + p["p_hit"] + p["p_out"] - 1.0) < 1e-6, "outcome percentages must add to 100%"
    assert p["p_hr"] < p["p_hit"]
tag = L.save_outputs(r, text, True)
assert os.path.getsize(os.path.join(C.OUTDIR, tag + ".pdf")) > 2000
assert len([f for f in os.listdir(C.OUTDIR) if f.endswith(".pdf")]) == 1      # one combined PDF
print("\nRUN-ALL TEST PASSED")
