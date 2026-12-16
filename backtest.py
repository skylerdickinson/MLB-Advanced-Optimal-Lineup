#!/usr/bin/env python3
"""Walk-forward backtest of the matchup model.

For every test day the model is rebuilt from ONLY the data before that day, then asked to predict every plate appearance that
day. Seven versions are compared, each adding one ingredient, so you can see what every piece is worth:

    league          league average for that batter-hand / pitcher-hand pairing
    batter only     the batter's own rates (recency + regression to the mean), no platoon, no pitcher
    + platoon       batter's rates against this pitcher's hand
    log5            batter AND pitcher, no platoon
    + platoon       batter AND pitcher, with platoon splits
    + pitch mix     adds the pitch-family matchup
    + angles        adds pitch angle vs bat angle (the full model)

Scores (lower is better): log loss of the actual outcome class, and mean squared error of expected wOBA vs the wOBA value
of what happened. A calibration table by predicted-wOBA decile is printed for the full model.

    python3 backtest.py                       # last 45 days of the cache, every 3rd day
    python3 backtest.py --days 90 --step 2
    python3 backtest.py --end 2026-09-30
"""
import argparse
import datetime as dt

import numpy as np
import pandas as pd

import config as C
import data_pull as DP
from model import MatchupModel

VARIANTS = [
    ("league", None),
    ("batter only", dict(platoon=False, use_pitcher=False, mix=False, angle=False)),
    ("batter + platoon", dict(platoon=True, use_pitcher=False, mix=False, angle=False)),
    ("log5 (batter+pitcher)", dict(platoon=False, use_pitcher=True, mix=False, angle=False)),
    ("log5 + platoon", dict(platoon=True, use_pitcher=True, mix=False, angle=False)),
    ("  + pitch mix", dict(platoon=True, use_pitcher=True, mix=True, angle=False)),
    ("  + pitch/bat angles (full)", dict(platoon=True, use_pitcher=True, mix=True, angle=True)),
]


def evaluate(tables, test_days, verbose=True, max_pa_per_day=None, seed=0):
    model = MatchupModel(tables)
    pa = tables["pa"]
    rng = np.random.default_rng(seed)
    ll = {n: [] for n, _ in VARIANTS}
    se = {n: [] for n, _ in VARIANTS}
    pred_full, act_full = [], []
    for k, day in enumerate(test_days):
        today = pa[pa["date"] == pd.Timestamp(day)]
        if max_pa_per_day and len(today) > max_pa_per_day:
            today = today.iloc[rng.choice(len(today), max_pa_per_day, replace=False)]
        if not len(today):
            continue
        snap = model.snapshot(day)
        bats = {}
        for r in today.itertuples():
            # we only know the stand used in the PA; treat a batter as a switch hitter if he has appeared on both sides
            bats.setdefault(r.batter, set()).add(r.stand)
        for r in today.itertuples():
            b_hand = "S" if len(bats[r.batter]) > 1 else r.stand
            for name, kw in VARIANTS:
                if kw is None:
                    lg = snap.lg_sh.get((0 if r.stand == "L" else 1, 0 if r.p_throws == "L" else 1), snap.lg_all)
                    probs = lg / lg.sum()
                    woba = float(probs @ snap.wts)
                else:
                    pr = snap.project(r.batter, b_hand, r.pitcher, r.p_throws, **kw)
                    probs, woba = pr["probs"], pr["woba"]
                ll[name].append(-np.log(max(probs[r.cls], 1e-9)))
                se[name].append((woba - r.woba) ** 2)
                if name.endswith("(full)"):
                    pred_full.append(woba)
                    act_full.append(r.woba)
        if verbose:
            print(f"  tested {day} ({len(today)} PA)")
    res = []
    base = np.array(ll["league"])
    for name, _ in VARIANTS:
        a = np.array(ll[name])
        d = base - a
        res.append(dict(model=name.strip(), logloss=a.mean(), gain=d.mean(), gain_se=d.std() / np.sqrt(len(d)) if len(d) else np.nan,
                        wOBA_mse=np.mean(se[name]), n=len(a)))
    return pd.DataFrame(res), np.array(pred_full), np.array(act_full)


def calibration(pred, act, bins=10):
    d = pd.DataFrame({"pred": pred, "act": act})
    d["bin"] = pd.qcut(d["pred"], bins, labels=False, duplicates="drop")
    g = d.groupby("bin").agg(predicted=("pred", "mean"), actual=("act", "mean"), n=("pred", "size"))
    g["error"] = g["actual"] - g["predicted"]
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=45, help="how many days back from the end of the cache to test")
    ap.add_argument("--step", type=int, default=3, help="test every Nth day")
    ap.add_argument("--end", help="last day to test (default: last cached day)")
    ap.add_argument("--sample", type=int, default=0, help="max plate appearances to score per day (0 = all)")
    a = ap.parse_args()
    last = DP.last_cached_day()
    if last is None:
        raise SystemExit("No cached data. Run:  python3 data_pull.py --seasons 2")
    end = dt.date.fromisoformat(a.end) if a.end else last
    tables = DP.load_tables(through=end + dt.timedelta(days=1))
    days = sorted({d.date() for d in tables["pa"]["date"] if d.date() > end - dt.timedelta(days=a.days)})
    days = days[::a.step]
    print(f"Backtesting {len(days)} days ending {end} ...")
    res, pred, act = evaluate(tables, days, max_pa_per_day=a.sample or None)
    pd.set_option("display.width", 140)
    print("\nlower log loss / MSE is better; 'gain' = improvement over league average per plate appearance (+/- standard error)")
    out = res.copy()
    out["logloss"] = out["logloss"].map("{:.4f}".format)
    out["gain"] = [f"{g:+.4f} +/- {s:.4f}" for g, s in zip(res["gain"], res["gain_se"])]
    out["wOBA_mse"] = out["wOBA_mse"].map("{:.4f}".format)
    print(out[["model", "logloss", "gain", "wOBA_mse", "n"]].to_string(index=False))
    print("\nCalibration of the full model (predicted wOBA decile vs what happened):")
    print(calibration(pred, act).round(3).to_string())


if __name__ == "__main__":
    main()
