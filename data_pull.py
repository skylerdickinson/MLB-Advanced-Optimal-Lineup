"""Download Statcast pitch-level data from Baseball Savant one day at a time and boil each day down to small summary tables.

Run this once to build the cache (about 10-15 minutes for two seasons, one request per game day), then lineup.py tops it
up automatically each time you run it.

    python3 data_pull.py --seasons 2                 # last 2 seasons through yesterday
    python3 data_pull.py --start 2025-04-01 --end 2025-09-30
    python3 data_pull.py --refresh --start 2026-09-01 --end 2026-09-03    # re-download specific days

Five small tables are saved per day in cache/days/ (a full season is a few MB):
    pa        one row per plate appearance: batter, pitcher, hands, outcome class, wOBA value
    pf        pitch counts and run value by (batter, pitcher, pitch family)           -> pitch-mix matchup
    bat_ang   each batter's swing sums: attack angle, attack direction, tilt, bat speed  -> bat angle
    pit_ang   each pitcher's vertical / horizontal approach-angle sums by pitch family   -> pitch angle
    ridge     regression sums (X'X, X'y) for 'run value of a swing vs angles', by pitch family
"""
import argparse
import datetime as dt
import glob
import io
import os
import sys
import time

import numpy as np
import pandas as pd

import config as C

DAYS = os.path.join(C.CACHE, "days")
KINDS = ("pa", "pf", "bat_ang", "pit_ang", "ridge")

# feature map for the swing regression (scaled units so the numbers are well behaved)
FEATURES = ["1", "A", "V", "A2", "V2", "AV", "D", "H", "DH", "Z", "Z2"]
KF = len(FEATURES)
IDX_AV, IDX_DH = FEATURES.index("AV"), FEATURES.index("DH")
TRIU = [(i, j) for i in range(KF) for j in range(i, KF)]


def scale_angles(A, V, D, H, Z):
    """raw degrees / feet -> scaled model units"""
    return (A - 10.0) / 10.0, (V + 5.0) / 2.0, D / 10.0, H / 2.0, Z - 2.5


def design(A, V, D, H, Z):
    a, v, d, h, z = scale_angles(A, V, D, H, Z)
    return np.column_stack([np.ones_like(a), a, v, a * a, v * v, a * v, d, h, d * h, z, z * z])


def savant_url(day):
    d = day.isoformat()
    return ("https://baseballsavant.mlb.com/statcast_search/csv?all=true&hfPT=&hfAB=&hfBBT=&hfPR=&hfZ=&stadium=&hfBBL=&hfNewZones="
            f"&hfGT=R%7C&hfC=&hfSea={day.year}%7C&hfSit=&player_type=pitcher&hfOuts=&opponent=&pitcher_throws=&batter_stands=&hfSA="
            f"&game_date_gt={d}&game_date_lt={d}&hfInfield=&team=&position=&hfOutfield=&hfRO=&home_road=&hfFlag=&hfPull=&metric_1="
            "&hfInn=&min_pitches=0&min_results=0&group_by=name&sort_col=pitches&player_event_sort=h_launch_speed&sort_order=desc&min_abs=0&type=details")


def in_season(day):
    s = dt.date(day.year, *C.SEASON_START_MD)
    e = dt.date(day.year, *C.SEASON_END_MD)
    return s <= day <= e


def fetch_day(day, tries=4):
    """One day of pitch-level Statcast as a DataFrame (empty if no games). Raises if Savant keeps failing."""
    import requests
    last = None
    for k in range(tries):
        try:
            r = requests.get(savant_url(day), headers=C.HEADERS, timeout=120)
            if r.status_code == 200:
                txt = r.text.lstrip("﻿")
                if len(txt) < 200 or "pitch_type" not in txt.split("\n", 1)[0]:
                    return pd.DataFrame()               # no games that day
                return pd.read_csv(io.StringIO(txt), low_memory=False)
            last = f"HTTP {r.status_code}"
        except Exception as e:                           # network hiccup
            last = str(e)[:80]
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"Savant failed for {day}: {last}")


def approach_angles(df):
    """Vertical (VAA) and horizontal (HAA) approach angle at the front of the plate, in degrees (VAA is negative: pitch is falling).
    Standard constant-acceleration formulas from the Statcast release parameters at y = 50 ft."""
    y_f = 17.0 / 12.0
    vy0, vz0, vx0 = df["vy0"].astype(float), df["vz0"].astype(float), df["vx0"].astype(float)
    ay, az, ax = df["ay"].astype(float), df["az"].astype(float), df["ax"].astype(float)
    disc = vy0 ** 2 - 2.0 * ay * (50.0 - y_f)
    disc = disc.where(disc > 0)
    vy_f = -np.sqrt(disc)
    t = (vy_f - vy0) / ay
    vz_f = vz0 + az * t
    vx_f = vx0 + ax * t
    return np.degrees(np.arctan2(vz_f, -vy_f)), np.degrees(np.arctan2(vx_f, -vy_f))


def aggregate(df, day):
    """pitch-level frame -> dict of small tables"""
    out = {k: pd.DataFrame() for k in KINDS}
    if df.empty:
        return out
    df = df.copy()
    if "game_type" in df.columns:
        df = df[df["game_type"] == "R"]
    if df.empty:
        return out
    iso = day.isoformat()
    for c in ("batter", "pitcher", "game_pk"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["batter", "pitcher"])
    df["batter"], df["pitcher"] = df["batter"].astype(int), df["pitcher"].astype(int)
    df["stand"], df["p_throws"] = df["stand"].astype(str), df["p_throws"].astype(str)
    df = df[df["stand"].isin(["L", "R"]) & df["p_throws"].isin(["L", "R"])]
    # run value from the batter's side (home runs must be positive; flip if the file is the other way round)
    rv = pd.to_numeric(df.get("delta_run_exp"), errors="coerce")
    hr = rv[df["events"] == "home_run"]
    if hr.notna().sum() >= 3 and hr.mean() < 0:
        rv = -rv
    df["rv"] = rv
    df["fam"] = df["pitch_type"].map(C.FAMILY)

    # ---- plate appearances
    ev = df["events"].astype(object)
    pa = df[ev.notna() & (pd.to_numeric(df.get("woba_denom"), errors="coerce") == 1) & ~ev.isin(C.DROP_EVENTS)].copy()
    pa["cls"] = pa["events"].map(C.EVENT_TO_CLASS).fillna(C.OUT_CLASS).astype(int)
    pa["woba"] = pd.to_numeric(pa.get("woba_value"), errors="coerce").fillna(0.0)
    out["pa"] = pa[["game_pk", "batter", "pitcher", "stand", "p_throws", "cls", "woba"]].assign(date=iso)

    # ---- pitch family run values
    pf = df[df["fam"].notna() & df["rv"].notna()]
    if len(pf):
        g = pf.groupby(["batter", "pitcher", "stand", "p_throws", "fam"]).agg(n=("rv", "size"), rv=("rv", "sum")).reset_index()
        g["fam"] = g["fam"].astype(int)
        out["pf"] = g.assign(date=iso)

    # ---- angles (need release parameters; bat-tracking columns exist from 2024)
    need = ["vx0", "vy0", "vz0", "ax", "ay", "az", "plate_z"]
    if all(c in df.columns for c in need):
        a = df.copy()
        for c in need:
            a[c] = pd.to_numeric(a[c], errors="coerce")
        sgn = np.where(a["stand"] == "R", 1.0, -1.0)
        a["V"], haa = approach_angles(a)
        a["H"] = haa * sgn
        ok = a["V"].notna() & a["H"].notna() & a["fam"].notna()
        pit = a[ok]
        if len(pit):
            g = pit.groupby(["pitcher", "stand", "p_throws", "fam"]).agg(
                n=("V", "size"), sV=("V", "sum"), sV2=("V", lambda x: float((x ** 2).sum())),
                sH=("H", "sum"), sH2=("H", lambda x: float((x ** 2).sum()))).reset_index()
            g["fam"] = g["fam"].astype(int)
            out["pit_ang"] = g.assign(date=iso)
        if "attack_angle" in a.columns:
            a["A"] = pd.to_numeric(a["attack_angle"], errors="coerce")
            a["D"] = pd.to_numeric(a.get("attack_direction"), errors="coerce") * sgn
            a["T"] = pd.to_numeric(a.get("swing_path_tilt"), errors="coerce")
            a["B"] = pd.to_numeric(a.get("bat_speed"), errors="coerce")
            sw = a[a["A"].notna() & a["D"].notna() & a["plate_z"].notna() & ok]
            if len(sw):
                g = sw.groupby(["batter", "stand", "p_throws"]).agg(
                    n=("A", "size"), sA=("A", "sum"), sA2=("A", lambda x: float((x ** 2).sum())),
                    sD=("D", "sum"), sD2=("D", lambda x: float((x ** 2).sum())),
                    sT=("T", "sum"), sB=("B", "sum")).reset_index()
                out["bat_ang"] = g.assign(date=iso)
                s2 = sw[sw["rv"].notna()]
                rows = []
                for f in range(C.NF):
                    x = s2[s2["fam"] == f]
                    if len(x) < 5:
                        continue
                    X = design(x["A"].to_numpy(float), x["V"].to_numpy(float), x["D"].to_numpy(float), x["H"].to_numpy(float), x["plate_z"].to_numpy(float))
                    y = x["rv"].to_numpy(float)
                    xtx = X.T @ X
                    row = {"date": iso, "fam": f, "n": len(x), "xty_" + FEATURES[0]: 0.0}
                    for k in range(KF):
                        row["xty_" + FEATURES[k]] = float(X[:, k] @ y)
                    for (i, j) in TRIU:
                        row[f"xtx_{i}_{j}"] = float(xtx[i, j])
                    rows.append(row)
                if rows:
                    out["ridge"] = pd.DataFrame(rows)
    return out


def _path(kind, day):
    return os.path.join(DAYS, f"{kind}_{day.isoformat()}.csv.gz")


def save_day(day, tables):
    os.makedirs(DAYS, exist_ok=True)
    for k in KINDS:
        t = tables.get(k)
        if t is not None and len(t):
            t.to_csv(_path(k, day), index=False, compression="gzip")
    open(os.path.join(DAYS, "schema.txt"), "w").write(C.SCHEMA)
    open(os.path.join(DAYS, f"done_{day.isoformat()}.txt"), "w").write("ok")


def check_schema(verbose=True):
    """If the cached days were built with a different pitch-group layout (or before versioning existed), move them aside to
    cache/days_old_<timestamp>/ so they are re-downloaded in the current layout. Nothing is deleted."""
    if not os.path.isdir(DAYS) or not glob.glob(os.path.join(DAYS, "done_*.txt")):
        return False
    fp = os.path.join(DAYS, "schema.txt")
    cur = open(fp).read().strip() if os.path.exists(fp) else None
    if cur == C.SCHEMA:
        return False
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    new = os.path.join(C.CACHE, f"days_old_{stamp}")
    os.rename(DAYS, new)
    if verbose:
        print(f"  The cached Statcast files use an older pitch-type layout. Moved them to {new}")
        print("  and re-downloading in the new layout (about 10-15 minutes, once).")
    return True


def is_done(day):
    return os.path.exists(os.path.join(DAYS, f"done_{day.isoformat()}.txt"))


def pull(start, end, refresh=False, verbose=True):
    """Download and cache every in-season day from start..end (inclusive) that is not cached yet. Returns number of days fetched."""
    today = dt.date.today()
    end = min(end, today - dt.timedelta(days=1))
    day, n = start, 0
    todo = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    todo = [d for d in todo if in_season(d) and (refresh or not is_done(d))]
    for k, day in enumerate(todo):
        try:
            tables = aggregate(fetch_day(day), day)
        except Exception as e:
            print(f"  {day}: skipped ({str(e)[:100]})")
            continue
        save_day(day, tables)
        n += 1
        if verbose and (k % 10 == 0 or k == len(todo) - 1):
            print(f"  pulled {day}  ({k + 1}/{len(todo)}; {len(tables['pa'])} PA)")
        time.sleep(1.0)
    return n


def load_tables(through=None, since=None):
    """Concatenate every cached day. through: only days strictly before this date. since: only days on/after this date."""
    out = {}
    for kind in KINDS:
        parts = []
        for p in sorted(glob.glob(os.path.join(DAYS, f"{kind}_*.csv.gz"))):
            d = dt.date.fromisoformat(os.path.basename(p)[len(kind) + 1:-7])
            if (through is not None and d >= through) or (since is not None and d < since):
                continue
            parts.append(pd.read_csv(p))
        t = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if len(t):
            t["date"] = pd.to_datetime(t["date"])
        out[kind] = t
    return out


def last_cached_day():
    fs = glob.glob(os.path.join(DAYS, "done_*.txt"))
    if not fs:
        return None
    return max(dt.date.fromisoformat(os.path.basename(f)[5:-4]) for f in fs)


def ensure_fresh(through, seasons=2, verbose=True):
    """Make sure the cache covers up to the day before `through` (used by lineup.py before every run)."""
    through = min(through, dt.date.today())
    check_schema(verbose)
    last = last_cached_day()
    if last is None:
        y = through.year if through.month >= 3 else through.year - 1
        start = dt.date(y - seasons + 1, *C.SEASON_START_MD)
        if verbose:
            print(f"No cached Statcast yet: downloading {seasons} seasons (first run only, roughly 10-15 minutes)...")
    else:
        start = last + dt.timedelta(days=1)
    end = through - dt.timedelta(days=1)
    if start <= end:
        pull(start, end, verbose=verbose)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", type=int, default=2)
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    end = dt.date.fromisoformat(a.end) if a.end else dt.date.today() - dt.timedelta(days=1)
    if a.start:
        start = dt.date.fromisoformat(a.start)
    else:
        y = end.year if end.month >= 3 else end.year - 1
        start = dt.date(y - a.seasons + 1, *C.SEASON_START_MD)
    check_schema()
    print(f"Pulling Statcast {start} .. {end}")
    n = pull(start, end, refresh=a.refresh)
    print(f"done: {n} new days cached in {DAYS}")


if __name__ == "__main__":
    main()
