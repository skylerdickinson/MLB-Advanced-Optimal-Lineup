#!/usr/bin/env python3
"""Hit, home-run, strikeout and field-out probability model (per plate appearance), trained and validated walk-forward.

The matchup model in model.py is an analytic, hand-built projection. This module treats the same question as a supervised
learning problem so the two can be compared on equal terms:

    targets     did this plate appearance end in a hit? / a home run? / a strikeout? / a field out?   (one row per plate appearance;
                a field out = a ball in play that is caught or thrown out, strikeouts excluded)
    features    everything the matchup model knows BEFORE the day of the plate appearance: league platoon rate, the batter's
                own rate, the pitcher's own rate, the matchup model's full projection, the pitch-mix and pitch/bat-angle
                adjustments, sample sizes, handedness, bat attack angle, pitcher approach angle
    models      league average                      (no information)
                matchup model                       (the analytic projection, used as is)
                logistic regression                 (linear baseline on the same features)
                gradient-boosted trees              (scikit-learn HistGradientBoostingClassifier)
    validation  walk-forward: models are refit every few days on a trailing window and scored only on days AFTER the window;
                features for every row come from a snapshot built from data before that row's day, so nothing leaks.
    scores      Brier score (main), log loss, ROC AUC, calibration by predicted-probability decile, and permutation importance.

    python3 hit_hr_model.py --backtest                 # walk-forward evaluation on the cached data
    python3 hit_hr_model.py --backtest --days 90 --step 3
    python3 hit_hr_model.py --train                    # fit the final models; lineup.py then shows their hit / HR odds

Requires scikit-learn (pip install scikit-learn). Without it, lineup.py falls back to the matchup model's probabilities.
"""
import argparse
import datetime as dt
import os
import pickle

import numpy as np
import pandas as pd

import config as C
import data_pull as DP
from model import MatchupModel

TARGET_CLASSES = {"hit": [3, 4, 5, 6],     # 1B, 2B, 3B, HR
                  "hr": [6],
                  "k": [0],                # strikeout
                  "out": [7]}              # ball in play that ends in an out (field out), strikeouts excluded
TARGETS = tuple(TARGET_CLASSES)
TARGET_LABEL = {"hit": "HIT", "hr": "HOME RUN", "k": "STRIKEOUT", "out": "FIELD OUT"}
MODEL_PATH = os.path.join(C.CACHE, "hit_hr_models.pkl")
MIN_HISTORY_PA = 3000      # a snapshot built from fewer earlier plate appearances than this is not used to make training rows

PITCH = [n.replace("/", "_").replace("-", "_") for n in C.FAMILY_NAMES]       # four_seam, sinker_cutter, slider_sweeper, curveball, changeup_split
FEATURES = (
    [f"{p}_{t}" for t in TARGETS for p in ("lg", "b", "p", "f")]     # per outcome (logit): league platoon rate, batter only, pitcher only, full matchup
    + ["f_bb", "base_woba", "d_mix", "d_angle",                      # walk rate and the matchup model's pieces
       "same_hand", "switch", "throws_r",                            # handedness
       "n_all", "n_hand", "n_pit"]                                   # log(1 + sample sizes behind the rates)
    + [f"use_{n}" for n in PITCH]                                    # arsenal: how often this pitcher throws each pitch type to this hitter's side
    + [f"edge_{n}" for n in PITCH]                                   # history: hitter's run value per 100 pitches vs each type, relative to league
    + [f"vaa_{n}" for n in PITCH]                                    # pitch path: pitcher's vertical approach angle on each type, relative to league
    + ["bat_attack", "bat_dir"]                                      # bat path: attack angle and attack direction, relative to league
)


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def _rate(pr, t):
    return float(np.asarray(pr)[TARGET_CLASSES[t]].sum())


def feature_vector(snap, batter, bats, pitcher, throws):
    """Feature dict for one plate appearance, using only what `snap` (a model snapshot) knows."""
    full = snap.project(batter, bats, pitcher, throws, detail=True)
    bo = snap.project(batter, bats, None, throws, mix=False, angle=False)
    stand = full["stand"]
    s_i, t_i = (0 if stand == "L" else 1), (0 if throws == "L" else 1)
    lg = snap.lg_sh.get((s_i, t_i))
    lg = snap.lg_rate if lg is None or lg.sum() < 50 else lg / lg.sum()
    po, _, _, _ = snap._rates(None, pitcher, stand, throws, True, True)
    pr = full["probs"]
    info, ars = full["angle_info"], full["arsenal"]
    f = {}
    for t in TARGETS:
        f[f"lg_{t}"], f[f"b_{t}"] = _logit(_rate(lg, t)), _logit(_rate(bo["probs"], t))
        f[f"p_{t}"], f[f"f_{t}"] = _logit(_rate(po, t)), _logit(_rate(pr, t))
    f.update({
        "f_bb": _logit(pr[1]),
        "base_woba": full["base"], "d_mix": full["d_mix"], "d_angle": full["d_angle"],
        "same_hand": float(stand == throws), "switch": float(bats == "S"), "throws_r": float(throws == "R"),
        "n_all": np.log1p(full["n_all"]), "n_hand": np.log1p(full["n_hand"]), "n_pit": np.log1p(full["n_pit"]),
        "bat_attack": 0.0 if info["A"] is None else float(info["A"] - snap.lg_A),
        "bat_dir": 0.0 if info["D"] is None else float(info["D"] - snap.lg_D),
    })
    for k, n in enumerate(PITCH):
        f[f"use_{n}"] = 0.0 if ars is None else float(ars["use"][k])
        f[f"edge_{n}"] = 0.0 if ars is None else float(100 * ars["edge"][k])
        f[f"vaa_{n}"] = 0.0 if info["dV"][k] is None else float(info["dV"][k])
    return f


# ------------------------------------------------------------------ building the training / test table
def build_features(tables, days, snap_step=3, max_pa_per_day=None, seed=0, verbose=True):
    """One row per plate appearance on `days`. Features come from a snapshot built from data strictly BEFORE the first day of the
    block the row belongs to (blocks of `snap_step` days), so a row never sees its own day or anything after it."""
    pa = tables["pa"]
    model = MatchupModel(tables)
    rng = np.random.default_rng(seed)
    rows = []
    block_start, snap = None, None
    for day in sorted(days):
        today = pa[pa["date"] == pd.Timestamp(day)]
        if max_pa_per_day and len(today) > max_pa_per_day:
            today = today.iloc[rng.choice(len(today), max_pa_per_day, replace=False)]
        if not len(today):
            continue
        if block_start is None or (day - block_start).days >= snap_step:
            block_start = day
            snap = model.snapshot(block_start)
        if snap.n_pa < MIN_HISTORY_PA:            # not enough earlier data for the features to mean anything (opening days of a cache)
            continue
        sides = today.groupby("batter")["stand"].nunique()
        for r in today.itertuples():
            bats = "S" if sides[r.batter] > 1 else r.stand
            f = feature_vector(snap, r.batter, bats, r.pitcher, r.p_throws)
            f.update(date=pd.Timestamp(day), batter=r.batter, pitcher=r.pitcher, **{f"y_{t}": int(r.cls in TARGET_CLASSES[t]) for t in TARGETS})
            rows.append(f)
        if verbose:
            print(f"  features {day} ({len(today)} PA)")
    df = pd.DataFrame(rows)
    if len(df):
        df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


# ------------------------------------------------------------------ models
def _require_sklearn():
    try:
        import sklearn  # noqa: F401
    except ImportError:
        raise SystemExit("scikit-learn is required for the hit/HR model:  pip install scikit-learn")


def make_models(seed=0):
    _require_sklearn()
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
        "gradient boosting": HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.03, max_iter=400, l2_regularization=5.0, min_samples_leaf=500, max_features=0.5,
            early_stopping=True, validation_fraction=0.2, n_iter_no_change=20, random_state=seed),
    }


def fit_models(train):
    """Fit logistic + gradient boosting for both targets on a feature table. Returns {target: {name: fitted model}}."""
    out = {}
    for t in TARGETS:
        ms = make_models()
        for m in ms.values():
            m.fit(train[FEATURES].to_numpy(float), train["y_" + t].to_numpy(int))
        out[t] = ms
    return out


def _proba(m, X):
    return m.predict_proba(X)[:, 1]


# ------------------------------------------------------------------ scoring
def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(p, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if 0 < np.sum(y) < len(y) else float("nan")


def calibration(p, y, bins=10):
    d = pd.DataFrame({"pred": p, "act": y})
    d["bin"] = pd.qcut(d["pred"], bins, labels=False, duplicates="drop")
    g = d.groupby("bin").agg(predicted=("pred", "mean"), actual=("act", "mean"), n=("pred", "size"))
    g["error"] = g["actual"] - g["predicted"]
    return g


def walk_forward(feat, test_days, retrain_every=7, train_days=120, min_train=3000, verbose=True):
    """Refit on the trailing `train_days` before each block of `retrain_every` test days; predict only that block.
    Returns {target: DataFrame of predictions per plate appearance} and the last fitted models with their last test block."""
    _require_sklearn()
    preds = {t: [] for t in TARGETS}
    last = None
    days = sorted(test_days)
    for i in range(0, len(days), retrain_every):
        block = days[i:i + retrain_every]
        start = pd.Timestamp(block[0])
        tr = feat[(feat["date"] < start) & (feat["date"] >= start - pd.Timedelta(days=train_days))]
        te = feat[feat["date"].isin([pd.Timestamp(d) for d in block])]
        if len(tr) < min_train or not len(te):
            continue
        fitted = fit_models(tr)
        X = te[FEATURES].to_numpy(float)
        for t in TARGETS:
            d = pd.DataFrame({"date": te["date"].to_numpy(), "y": te["y_" + t].to_numpy(), "league": 1 / (1 + np.exp(-te["lg_" + t].to_numpy())),
                              "matchup model": 1 / (1 + np.exp(-te["f_" + t].to_numpy()))})
            for name, m in fitted[t].items():
                d[name] = _proba(m, X)
            preds[t].append(d)
        last = (fitted, te)
        if verbose:
            print(f"  fit on {len(tr)} PA, scored {len(te)} PA ({block[0]} .. {block[-1]})")
    return {t: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for t, v in preds.items()}, last


MODEL_ORDER = ["league", "matchup model", "logistic", "gradient boosting"]


def score_table(d):
    """Brier / log loss / AUC per model, with the Brier improvement over the league average and its standard error."""
    y = d["y"].to_numpy()
    base_se = (d["league"].to_numpy() - y) ** 2
    rows = []
    for m in MODEL_ORDER:
        p = d[m].to_numpy()
        diff = base_se - (p - y) ** 2
        n = len(diff)
        rows.append(dict(model=m, brier=brier(p, y), logloss=logloss(p, y), auc=auc(p, y) if m != "league" else 0.5,
                         brier_gain_pct=100 * diff.mean() / base_se.mean(), gain_se_pct=100 * diff.std() / np.sqrt(n) / base_se.mean(), n=n))
    return pd.DataFrame(rows)


def importance(fitted_gb, te, target, repeats=3, seed=0):
    from sklearn.inspection import permutation_importance
    X, y = te[FEATURES].to_numpy(float), te["y_" + target].to_numpy(int)
    r = permutation_importance(fitted_gb, X, y, scoring="neg_brier_score", n_repeats=repeats, random_state=seed)
    return pd.Series(r.importances_mean, index=FEATURES).sort_values(ascending=False)


# ------------------------------------------------------------------ using the trained models
def save_models(models, through):
    os.makedirs(C.CACHE, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"models": models, "through": through, "features": FEATURES, "schema": C.SCHEMA}, f)


def load_models(as_of=None):
    """Trained models, or None if there are none, they don't match the feature list, or they were trained on data from after `as_of`
    (replaying a past day with a model that has seen the future would be cheating)."""
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        with open(MODEL_PATH, "rb") as f:
            blob = pickle.load(f)
    except Exception:
        return None
    if blob.get("features") != FEATURES or blob.get("schema") != C.SCHEMA:      # trained on an older feature layout / cache layout
        return None
    if as_of is not None and blob["through"] > as_of:
        return None
    return blob


def score_many(blob, snap, hitters, pitcher_id, throws):
    """For each hitter, a dict {hit, hr, k, out} of per-plate-appearance probabilities against this pitcher. Uses the trained
    gradient-boosted models when `blob` is given, otherwise the matchup model's own probabilities."""
    rows = [feature_vector(snap, h["id"], h["bats"], pitcher_id, throws) for h in hitters]
    if not rows:
        return [], "matchup model"
    if blob is None:
        return [_coherent({t: float(1 / (1 + np.exp(-r[f"f_{t}"]))) for t in TARGETS}, r) for r in rows], "matchup model"
    X = np.nan_to_num(pd.DataFrame(rows)[FEATURES].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    cols = {t: _proba(blob["models"][t]["gradient boosting"], X) for t in TARGETS}
    return [_coherent({t: float(cols[t][i]) for t in TARGETS}, rows[i]) for i in range(len(rows))], "gradient boosting"


def _coherent(p, row):
    """The four classifiers are fit separately, so their outputs need not add up. Walk and hit-by-pitch stay with the matchup model;
    strikeout, hit and field out are rescaled so that K + BB + HBP + hit + field out = 100%, and home runs can never exceed hits."""
    bb = 1 / (1 + np.exp(-row["f_bb"]))
    hbp = 0.010
    room = max(1.0 - bb - hbp, 0.05)
    s = p["k"] + p["hit"] + p["out"]
    f = room / s if s > 0 else 1.0
    q = {"k": p["k"] * f, "hit": p["hit"] * f, "out": p["out"] * f}
    q["hr"] = min(p["hr"] * f, 0.95 * q["hit"])
    return q


# ------------------------------------------------------------------ training and backtest drivers
def train_and_save(tables, end, train_days=C.HH_TRAIN_DAYS, snap_step=C.HH_SNAP_STEP, sample=0, save=True):
    """Fit on the trailing `train_days` of plate appearances up to and including `end`; the models are valid for any day after `end`.
    Returns (number of rows, model blob). With save=False the models are returned but not written to disk (used for replays)."""
    _require_sklearn()
    all_days = sorted({d.date() for d in tables["pa"]["date"] if d.date() <= end})
    days = [d for d in all_days if d > end - dt.timedelta(days=train_days)]
    if not days:
        return 0, None
    feat = build_features(tables, days, snap_step, sample or None, verbose=False)
    if not len(feat):
        return 0, None
    models = fit_models(feat)
    through = end + dt.timedelta(days=1)
    if save:
        save_models(models, through)
    return len(feat), {"models": models, "through": through, "features": FEATURES, "schema": C.SCHEMA}


def backtest_text(tables, end, days=45, step=1, train_days=C.HH_TRAIN_DAYS, retrain_every=C.HH_RETRAIN_EVERY, snap_step=C.HH_SNAP_STEP, sample=0):
    """Walk-forward evaluation as a printable report."""
    _require_sklearn()
    all_days = sorted({d.date() for d in tables["pa"]["date"] if d.date() <= end})
    test_days = [d for d in all_days if d > end - dt.timedelta(days=days)][::step]
    if not test_days:
        return "Not enough cached data to backtest."
    first = test_days[0]
    use = [d for d in all_days if d > first - dt.timedelta(days=train_days + 1)]
    feat = build_features(tables, use, snap_step, sample or None, verbose=False)
    preds, last_fit = walk_forward(feat, test_days, retrain_every, train_days, verbose=False)
    L = [f"Walk-forward test: {len(test_days)} days ending {end}; models refit every {retrain_every} days on the previous {train_days} days.",
         "Brier score: lower is better. 'gain' = improvement over the league-average rate, +/- standard error."]
    for t in TARGETS:
        nm = TARGET_LABEL[t]
        d = preds[t]
        if not len(d):
            L.append(f"\n{nm}: not enough data to backtest (need a longer cache)")
            continue
        s = score_table(d)
        L.append(f"\n{nm} per plate appearance  (base rate {100 * d['y'].mean():.2f}%, {len(d)} PA scored)")
        out = s.copy()
        for c in ("brier", "logloss", "auc"):
            out[c] = out[c].map("{:.4f}".format)
        out["gain_vs_league"] = [f"{g:+.2f}% +/- {e:.2f}" for g, e in zip(s["brier_gain_pct"], s["gain_se_pct"])]
        L.append(out[["model", "brier", "logloss", "auc", "gain_vs_league"]].to_string(index=False))
        L.append(f"  calibration of the gradient-boosted model (predicted vs actual by decile):")
        L.append(calibration(d["gradient boosting"], d["y"]).round(4).to_string())
    if last_fit is not None:
        fitted, te = last_fit
        for t in TARGETS:
            imp = importance(fitted[t]["gradient boosting"], te, t)
            L.append(f"\n  most important inputs, {TARGET_LABEL[t].lower()} model: " + ", ".join(f"{k} {v:.5f}" for k, v in imp.head(6).items()))
    return "\n".join(L)


# ------------------------------------------------------------------ command line
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backtest", action="store_true", help="walk-forward evaluation")
    ap.add_argument("--train", action="store_true", help="fit and save the final models (used by lineup.py)")
    ap.add_argument("--days", type=int, default=45, help="backtest: days at the end of the cache to test")
    ap.add_argument("--step", type=int, default=1, help="backtest: test every Nth day")
    ap.add_argument("--train-days", type=int, default=C.HH_TRAIN_DAYS, help="trailing window of days the models are fit on")
    ap.add_argument("--retrain-every", type=int, default=C.HH_RETRAIN_EVERY)
    ap.add_argument("--snap-step", type=int, default=C.HH_SNAP_STEP, help="rebuild the matchup snapshot every N days")
    ap.add_argument("--sample", type=int, default=0, help="max plate appearances per day to use (0 = all)")
    ap.add_argument("--end", help="last day (default: last cached day)")
    a = ap.parse_args()
    if not (a.backtest or a.train):
        ap.error("choose --backtest or --train")
    _require_sklearn()
    last = DP.last_cached_day()
    if last is None:
        raise SystemExit("No cached data. Run:  python3 data_pull.py --seasons 2")
    end = dt.date.fromisoformat(a.end) if a.end else last
    tables = DP.load_tables(through=end + dt.timedelta(days=1))
    pd.set_option("display.width", 140)
    if a.train:
        print("Building features and fitting ...")
        n, _ = train_and_save(tables, end, a.train_days, a.snap_step, a.sample)
        print(f"Fit on {n} plate appearances through {end}. Saved to {MODEL_PATH}")
        print("Retrain about once a week:  python3 hit_hr_model.py --train")
        return
    print("Building features ...")
    print(backtest_text(tables, end, a.days, a.step, a.train_days, a.retrain_every, a.snap_step, a.sample))


if __name__ == "__main__":
    main()
