"""Offline tests on synthetic data with a known truth.   python3 tests/test_pipeline.py"""
import datetime as dt
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import data_pull as DP
import positions as POS
import simulate as SIM
import synthetic
import backtest as BT
from model import MatchupModel, tilt_to_woba


def test_angle_math():
    df = pd.DataFrame({"vx0": [-5.0], "vy0": [-135.0], "vz0": [-5.0], "ax": [-8.0], "ay": [28.0], "az": [-14.0]})
    v, h = DP.approach_angles(df)
    assert -9 < float(v.iloc[0]) < -2, v          # a normal fastball falls at roughly -4 to -7 degrees
    print("  approach angle sample:", round(float(v.iloc[0]), 2), round(float(h.iloc[0]), 2))


def test_tilt():
    p = np.array([0.22, 0.08, 0.01, 0.15, 0.05, 0.005, 0.03, 0.455])
    w = synthetic.WTS
    q = tilt_to_woba(p, w, float(p @ w) + 0.02)
    assert abs(float(q @ w) - float(p @ w) - 0.02) < 1e-4 and abs(q.sum() - 1) < 1e-9


def test_simulator():
    P = np.tile(synthetic.BASE, (9, 1))
    r = SIM.simulate(P, SIM.make_draws(8000, 3))
    assert 3.6 < r.mean() < 5.3, r.mean()          # league-average lineup: about 4.3-4.6 runs a game
    great = P.copy()
    great[:, 6] += 0.04
    great[:, 7] -= 0.04
    assert SIM.simulate(great, SIM.make_draws(8000, 3)).mean() > r.mean() + 0.5
    # order matters in the right direction: best bats at the top should beat best bats at the bottom
    P2 = np.tile(synthetic.BASE, (9, 1))
    P2[:3, 6] += 0.03
    P2[:3, 7] -= 0.03
    top, bot = P2, P2[::-1].copy()
    d = SIM.make_draws(20000, 4)
    assert SIM.simulate(top, d).mean() > SIM.simulate(bot, d).mean()
    print("  league-average lineup runs/game:", round(float(r.mean()), 2))


def test_positions():
    players = [dict(id=i, pos=p) for i, p in enumerate(["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "SS", "OF", "C"])]
    woba = np.array([0.30, 0.34, 0.31, 0.32, 0.30, 0.33, 0.31, 0.35, 0.36, 0.29, 0.32, 0.27])
    V = POS.slot_values(players, woba, 0.315, {4: 5.0, 9: -3.0})
    pairs, tot = POS.assign(V)
    slots = {C.SLOTS[s] for _, s in pairs}
    assert len(pairs) == 9 and slots == set(C.SLOTS)
    ids = {i for i, _ in pairs}
    assert 4 in ids                                  # plus-glove shortstop starts
    print("  assignment:", [(players[i]["pos"], C.SLOTS[s]) for i, s in pairs])


def test_model_end_to_end():
    t0 = time.time()
    tables, truth = synthetic.make(n_days=150, n_bat=160, n_pit=90, pa_per_day=500, seed=9)
    print(f"  synthetic data: {len(tables['pa'])} PA in {time.time() - t0:.0f}s")
    model = MatchupModel(tables)
    end = dt.date(2025, 4, 1) + dt.timedelta(days=149)
    snap = model.snapshot(end)
    # the planted angle interaction should be recovered (positive and near the planted values)
    got = [None if b is None else float(b[DP.IDX_AV]) for b in snap.beta]
    print("  learned angle interaction by family (planted 0.05/0.03/0.02/0.04/0.02):", [None if g is None else round(g, 3) for g in got])
    assert got[0] is not None and 0.03 < got[0] < 0.07
    # backtest ablation: each ingredient must help
    days = [end - dt.timedelta(days=k) for k in (30, 27, 24, 21, 18, 15, 12, 9, 6, 3)]
    res, pred, act = BT.evaluate(tables, [d for d in days], verbose=False, max_pa_per_day=400)
    print(res.round(4).to_string(index=False))
    ll = dict(zip(res["model"], res["logloss"]))
    assert ll["batter only"] < ll["league"]
    tol = 2.5e-3                                       # platoon effects are small per PA: require "no worse than noise", not a strict win
    assert ll["batter + platoon"] < ll["batter only"] + tol
    assert ll["log5 (batter+pitcher)"] < ll["batter only"]
    assert ll["log5 + platoon"] < ll["log5 (batter+pitcher)"] + tol and ll["log5 + platoon"] < ll["batter + platoon"]
    # the pitch-mix and angle effects are small per plate appearance, so check them directly against the planted truth
    rng = np.random.default_rng(1)
    d_mix_true, d_mix_hat, d_ang_true, d_ang_hat = [], [], [], []
    for _ in range(400):
        b, p = int(rng.integers(0, 160)), int(rng.integers(0, 90))
        pr = snap.project(b + 1000, truth["bats"][b], p + 5000, truth["throws"][p])
        d_mix_hat.append(pr["d_mix"] / C.ALPHA_MIX)
        d_ang_hat.append(pr["d_angle"] / C.ALPHA_ANGLE)
        d_mix_true.append(float(((truth["mix_p"][p] - synthetic.LEAGUE_MIX) * truth["m_fam"][b]).sum()) * C.PITCHES_PER_PA * C.WOBA_SCALE)
        da = 0.0
        for f in range(C.NF):
            da += truth["mix_p"][p, f] * synthetic.BETA_AV_TRUE[f] * ((truth["A_b"][b] - 10) / 10.0) * ((truth["V_pf"][p, f] - synthetic.V_MEAN[f]) / 2.0)
        d_ang_true.append(da * C.PITCHES_PER_PA * C.SWING_RATE * C.WOBA_SCALE)
    cm = float(np.corrcoef(d_mix_true, d_mix_hat)[0, 1])
    ca = float(np.corrcoef(d_ang_true, d_ang_hat)[0, 1])
    slope_a = float(np.polyfit(d_ang_true, d_ang_hat, 1)[0])
    print(f"  pitch-mix effect vs planted truth: correlation {cm:.2f};  angle effect: correlation {ca:.2f}, slope {slope_a:.2f}")
    assert cm > 0.3 and ca > 0.5 and 0.2 < slope_a < 1.5   # slope < 1 is expected: both angle averages are regressed toward the league
    assert ll["+ pitch mix"] <= ll["log5 + platoon"] + 3e-4 and ll["+ pitch/bat angles (full)"] <= ll["+ pitch mix"] + 3e-4
    cal = BT.calibration(pred, act)
    assert abs(cal["error"]).max() < 0.06, cal
    print("  calibration max |error|:", round(float(abs(cal['error']).max()), 3))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("ALL TESTS PASSED")
