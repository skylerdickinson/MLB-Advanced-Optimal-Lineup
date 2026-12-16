"""Synthetic Statcast-style summary tables with a KNOWN data-generating process, used to test the pipeline offline.
Because the truth is known (platoon, pitch mix and angle effects are planted), a correct model must beat the simpler ones
and recover the planted angle interaction."""
import datetime as dt
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
import data_pull as DP

BASE = np.array([0.225, 0.085, 0.011, 0.140, 0.043, 0.004, 0.030, 0.462])
WTS = np.array([0.0, 0.69, 0.72, 0.88, 1.25, 1.58, 2.03, 0.0])
NF = C.NF
BETA_AV_TRUE = {0: 0.05, 1: 0.03, 2: 0.02, 3: 0.04, 4: 0.02}   # planted run value per unit of scaled (attack angle x approach angle)
BETA_DH_TRUE = {f: 0.0 for f in range(NF)}
LEAGUE_MIX = np.array([0.36, 0.17, 0.17, 0.10, 0.20])           # four-seam, sinker/cutter, slider/sweeper, curveball, changeup/split
V_MEAN = np.array([-5.0, -5.6, -7.5, -9.0, -6.0])               # typical vertical approach angle of each pitch group
OFFS = np.array([0.0, -0.001, -0.002, 0.001, 0.002])            # league run value per pitch by group
assert len(LEAGUE_MIX) == NF == len(V_MEAN) == len(BETA_AV_TRUE)


def tilt(p, target):
    c = WTS - p @ WTS
    lo, hi = -20.0, 20.0
    for _ in range(50):
        mid = (lo + hi) / 2
        q = p * np.exp(mid * c)
        q /= q.sum()
        if q @ WTS < target:
            lo = mid
        else:
            hi = mid
    q = p * np.exp((lo + hi) / 2 * c)
    return q / q.sum()


def make(n_days=170, n_bat=220, n_pit=110, pa_per_day=900, seed=5, start=dt.date(2025, 4, 1), skip_angles=False):
    rng = np.random.default_rng(seed)
    bats = rng.choice(["L", "R", "S"], n_bat, p=[0.30, 0.55, 0.15])
    throws = rng.choice(["L", "R"], n_pit, p=[0.28, 0.72])
    sd = np.array([0.22, 0.22, 0.15, 0.10, 0.20, 0.30, 0.30, 0.03])
    b_eff = rng.normal(0, 1, (n_bat, 8)) * sd
    p_eff = rng.normal(0, 1, (n_pit, 8)) * sd * 0.8
    b_plat = rng.normal(1.0, 0.4, n_bat)                          # each batter's own platoon strength
    plat_shift = np.array([0.18, -0.03, 0, -0.04, -0.03, -0.1, -0.25, 0.0])   # same-hand matchup: more K, fewer HR
    m_fam = rng.normal(0, 0.012, (n_bat, NF))                      # batter's run value (per pitch) vs each family
    A_b = rng.normal(10, 3.0, n_bat)
    D_b = rng.normal(0, 3.0, n_bat)
    mix_p = rng.dirichlet(LEAGUE_MIX * 14, n_pit)
    V_pf = np.column_stack([rng.normal(V_MEAN[f], 0.95, n_pit) for f in range(NF)])
    H_pf = rng.normal(0, 1.0, (n_pit, NF))

    pa_rows, pf_rows, ba_rows, pa2_rows, rd_rows = [], [], [], [], []
    for d in range(n_days):
        day = start + dt.timedelta(days=d)
        iso = day.isoformat()
        b = rng.integers(0, n_bat, pa_per_day)
        p = rng.integers(0, n_pit, pa_per_day)
        stand = np.array([(("L" if throws[pp] == "R" else "R") if bats[bb] == "S" else bats[bb]) for bb, pp in zip(b, p)])
        thr = throws[p]
        same = stand == thr
        probs = np.empty((pa_per_day, 8))
        for k in range(pa_per_day):
            logit = np.log(BASE) + b_eff[b[k]] + p_eff[p[k]] + (plat_shift * b_plat[b[k]] if same[k] else -plat_shift * 0.3)
            q = np.exp(logit)
            q /= q.sum()
            dw = 0.0
            dr = float(((mix_p[p[k]] - LEAGUE_MIX) * m_fam[b[k]]).sum()) * C.PITCHES_PER_PA * C.WOBA_SCALE
            da = 0.0
            for f in range(NF):
                dA = (A_b[b[k]] - 10) / 10.0
                dV = (V_pf[p[k], f] - V_MEAN[f]) / 2.0
                da += mix_p[p[k], f] * BETA_AV_TRUE[f] * dA * dV
            da *= C.PITCHES_PER_PA * C.SWING_RATE * C.WOBA_SCALE
            q = tilt(q, float(q @ WTS) + dr + da)
            probs[k] = q
        cum = probs.cumsum(1)
        cls = (rng.random(pa_per_day)[:, None] > cum).sum(1).clip(0, 7)
        pa_rows.append(pd.DataFrame({"game_pk": rng.integers(1, 5000, pa_per_day), "batter": b + 1000, "pitcher": p + 5000, "stand": stand,
                                     "p_throws": thr, "cls": cls, "woba": WTS[cls], "date": iso}))
        # pitch family run values (aggregate per batter/pitcher/family for the day)
        npit = rng.poisson(C.PITCHES_PER_PA, pa_per_day)
        fam_counts = np.array([rng.multinomial(n, mix_p[pp]) for n, pp in zip(npit, p)])
        for f in range(NF):
            n_f = fam_counts[:, f]
            mu = m_fam[b, f] + OFFS[f]
            rv = n_f * mu + rng.normal(0, 0.12, pa_per_day) * np.sqrt(np.maximum(n_f, 0))
            df_ = pd.DataFrame({"batter": b + 1000, "pitcher": p + 5000, "stand": stand, "p_throws": thr, "fam": f, "n": n_f, "rv": rv})
            df_ = df_[df_["n"] > 0].groupby(["batter", "pitcher", "stand", "p_throws", "fam"], as_index=False).agg(n=("n", "sum"), rv=("rv", "sum"))
            pf_rows.append(df_.assign(date=iso))
        if skip_angles:
            continue
        # angle tables
        nsw = rng.poisson(C.PITCHES_PER_PA * C.SWING_RATE, pa_per_day)
        A = A_b[b] + rng.normal(0, 5, pa_per_day)
        sgn = np.where(stand == "R", 1.0, -1.0)
        D = D_b[b] + rng.normal(0, 8, pa_per_day)
        g = pd.DataFrame({"batter": b + 1000, "stand": stand, "p_throws": thr, "n": nsw, "sA": nsw * A, "sA2": nsw * A * A, "sD": nsw * D,
                          "sD2": nsw * D * D, "sT": nsw * 30.0, "sB": nsw * 72.0})
        ba_rows.append(g.groupby(["batter", "stand", "p_throws"], as_index=False).sum().assign(date=iso))
        for f in range(NF):
            n_f = fam_counts[:, f]
            V = V_pf[p, f] + rng.normal(0, 1.1, pa_per_day)
            H = H_pf[p, f] + rng.normal(0, 1.5, pa_per_day)
            g = pd.DataFrame({"pitcher": p + 5000, "stand": stand, "p_throws": thr, "fam": f, "n": n_f, "sV": n_f * V, "sV2": n_f * V * V,
                              "sH": n_f * H, "sH2": n_f * H * H})
            pa2_rows.append(g[g["n"] > 0].groupby(["pitcher", "stand", "p_throws", "fam"], as_index=False).sum().assign(date=iso))
            # swing-level regression sums
            m = 400
            bi, pi_ = rng.integers(0, n_bat, m), rng.integers(0, n_pit, m)
            A_s = A_b[bi] + rng.normal(0, 5, m)
            V_s = V_pf[pi_, f] + rng.normal(0, 1.1, m)
            D_s = D_b[bi] + rng.normal(0, 8, m)
            H_s = H_pf[pi_, f] + rng.normal(0, 1.5, m)
            Z_s = rng.normal(2.6, 0.7, m)
            X = DP.design(A_s, V_s, D_s, H_s, Z_s)
            a, v, dd, hh, zz = DP.scale_angles(A_s, V_s, D_s, H_s, Z_s)
            v = v - (V_MEAN[f] + 5.0) / 2.0          # centre on this group's typical approach angle
            y = -0.05 + 0.01 * a - 0.02 * v + BETA_AV_TRUE[f] * a * v + BETA_DH_TRUE[f] * dd * hh - 0.03 * zz * zz + rng.normal(0, 0.25, m)
            xtx = X.T @ X
            row = {"date": iso, "fam": f, "n": m}
            for k, nm in enumerate(DP.FEATURES):
                row["xty_" + nm] = float(X[:, k] @ y)
            for (i, j) in DP.TRIU:
                row[f"xtx_{i}_{j}"] = float(xtx[i, j])
            rd_rows.append(pd.DataFrame([row]))
    t = {"pa": pd.concat(pa_rows, ignore_index=True), "pf": pd.concat(pf_rows, ignore_index=True)}
    t["bat_ang"] = pd.concat(ba_rows, ignore_index=True) if ba_rows else pd.DataFrame()
    t["pit_ang"] = pd.concat(pa2_rows, ignore_index=True) if pa2_rows else pd.DataFrame()
    t["ridge"] = pd.concat(rd_rows, ignore_index=True) if rd_rows else pd.DataFrame()
    for k in t:
        if len(t[k]):
            t[k]["date"] = pd.to_datetime(t[k]["date"])
    truth = dict(bats=bats, throws=throws, b_eff=b_eff, A_b=A_b, V_pf=V_pf, mix_p=mix_p, m_fam=m_fam)
    return t, truth
