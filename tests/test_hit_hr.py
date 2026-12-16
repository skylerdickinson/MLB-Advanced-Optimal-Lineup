"""Offline test of the hit / home-run model on synthetic data.   python3 tests/test_hit_hr.py"""
import datetime as dt
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import hit_hr_model as HH
import synthetic
from model import MatchupModel

START = dt.date(2025, 4, 1)
tables, truth = synthetic.make(n_days=130, n_bat=140, n_pit=80, pa_per_day=500, seed=21)
days = [START + dt.timedelta(days=k) for k in range(130)]
feat = HH.build_features(tables, days[40:], snap_step=3, verbose=False)
print(f"  feature rows: {len(feat)}, hit rate {feat['y_hit'].mean():.3f}, HR rate {feat['y_hr'].mean():.3f}, K rate {feat['y_k'].mean():.3f}, field-out rate {feat['y_out'].mean():.3f}")
assert not feat[HH.FEATURES].isna().any().any()
assert abs(feat["y_hit"].mean() - 0.22) < 0.05

# no leakage: features of a row must not change if everything from its own day onward is deleted from the tables
day = days[100]
sub = {k: (v[v["date"] < pd.Timestamp(day)] if len(v) else v) for k, v in tables.items()}
a = HH.build_features(tables, [day], snap_step=3, max_pa_per_day=60, seed=1, verbose=False)
b = HH.build_features(sub | {"pa": pd.concat([sub["pa"], tables["pa"][tables["pa"]["date"] == pd.Timestamp(day)]])}, [day], snap_step=3,
                      max_pa_per_day=60, seed=1, verbose=False)
assert np.allclose(a[HH.FEATURES].to_numpy(float), b[HH.FEATURES].to_numpy(float)), "features depend on same-day or future data"

test_days = days[100:]
preds, last = HH.walk_forward(feat, test_days, retrain_every=7, train_days=60, min_train=3000, verbose=False)
for t in HH.TARGETS:
    d = preds[t]
    s = HH.score_table(d)
    print(f"  {t}:\n" + s.round(4).to_string(index=False))
    sc = dict(zip(s["model"], s["brier"]))
    assert ((d[HH.MODEL_ORDER] > 0) & (d[HH.MODEL_ORDER] < 1)).all().all()
    # outcomes are very noisy and the planted effects small: every model must be no worse than the league average beyond noise,
    # and the strikeout model (the strongest planted signal) must be clearly better
    for name in ("matchup model", "logistic", "gradient boosting"):
        g = s.set_index("model").loc[name]
        assert g["brier_gain_pct"] > -3 * g["gain_se_pct"], (t, name, g)
    if t == "k":
        assert sc["matchup model"] < sc["league"] and sc["logistic"] < sc["league"] and sc["gradient boosting"] < sc["league"]
cal = HH.calibration(preds["hit"]["gradient boosting"], preds["hit"]["y"])
assert abs(cal["error"]).max() < 0.04, cal
imp = HH.importance(last[0]["hit"]["gradient boosting"], last[1], "hit", repeats=2)
print("  top features:", list(imp.index[:4]))

# save / load / score
C.CACHE = tempfile.mkdtemp()
HH.MODEL_PATH = os.path.join(C.CACHE, "m.pkl")
models = HH.fit_models(feat)
HH.save_models(models, days[-1])
assert HH.load_models(days[-1]) is not None
assert HH.load_models(days[10]) is None               # a replay of an earlier day must not use a model trained later
blob = HH.load_models()
snap = MatchupModel(tables).snapshot(days[-1] + dt.timedelta(days=1))
hitters = [dict(id=1000 + i, bats=str(truth["bats"][i])) for i in range(9)]
sc, src = HH.score_many(blob, snap, hitters, 5003, str(truth["throws"][3]))
sc0, src0 = HH.score_many(None, snap, hitters, 5003, str(truth["throws"][3]))
assert src == "gradient boosting" and src0 == "matchup model" and len(sc) == 9
assert all(all(0 < d[k] < 1 for k in HH.TARGETS) and d['hr'] < d['hit'] for d in sc + sc0)
print("  ALL HIT/HR TESTS PASSED")
