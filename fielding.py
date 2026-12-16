"""Fielding value per player from Baseball Savant's Outs Above Average leaderboard (fielding runs prevented), blended over the
last three seasons and regressed toward zero. Catchers use Savant's framing run value when that page can be read.
If a page cannot be downloaded the player simply gets 0 fielding runs and a warning is printed - nothing else breaks.

Result: {mlb player id: fielding runs per 162 games} (treats a qualified season as a full-time season)."""
import datetime as dt
import io
import os
import time

import pandas as pd

import config as C

SEASON_WEIGHTS = [1.0, 0.5, 0.25]          # this season, last season, two seasons ago


def _looks_like_csv(txt):
    head = txt.lstrip("\ufeff").lstrip()[:300].lower()
    return len(head) > 20 and not head.startswith("<") and "<html" not in head and "<!doctype" not in head and "," in head.split("\n")[0]


def _download(url, fp, ttl_hours=24.0):
    """Download a CSV and cache it. A response that is really a web page (Savant does this when a URL changes) is never cached."""
    import requests
    if os.path.exists(fp) and (time.time() - os.path.getmtime(fp)) < ttl_hours * 3600:
        cached = open(fp, encoding="utf-8").read()
        if _looks_like_csv(cached):
            return cached
    r = requests.get(url, headers=C.HEADERS, timeout=60)
    if r.status_code != 200 or len(r.text) < 50:
        raise RuntimeError(f"HTTP {r.status_code}")
    if not _looks_like_csv(r.text):
        raise RuntimeError("the page returned HTML instead of a CSV")
    open(fp, "w", encoding="utf-8").write(r.text)
    return r.text


def _read_csv(txt):
    """Tolerant CSV read: skips any text above the header row and any malformed lines."""
    txt = txt.lstrip("\ufeff")
    lines = txt.splitlines()
    start = next((k for k, ln in enumerate(lines[:60]) if ("player_id" in ln.lower() or "rv_tot" in ln.lower() or ln.lower().startswith('"id"')
                                                           or ln.lower().startswith("id,") or "outs_above_average" in ln.lower())), 0)
    return pd.read_csv(io.StringIO("\n".join(lines[start:])), engine="python", on_bad_lines="skip")


def _find(cols, *needles, exact=False):
    low = {c.lower().strip(): c for c in cols}
    for n in needles:
        for lc, c in low.items():
            if (lc == n) if exact else (n in lc):
                return c
    return None


def oaa_year(year):
    """DataFrame [player_id, frp] for one season (fielders other than catchers)."""
    os.makedirs(C.CACHE, exist_ok=True)
    url = ("https://baseballsavant.mlb.com/leaderboard/outs_above_average?type=Fielder"
           f"&startYear={year}&endYear={year}&split=no&team=&range=year&min=q&pos=&roles=&viz=hide&csv=true")
    txt = _download(url, os.path.join(C.CACHE, f"oaa_{year}.csv")).lstrip("﻿")
    df = pd.read_csv(io.StringIO(txt))
    pid = _find(df.columns, "player_id")
    frp = _find(df.columns, "fielding_runs_prevented")
    oaa = _find(df.columns, "outs_above_average")
    if pid is None or (frp is None and oaa is None):
        raise RuntimeError("unexpected columns: " + ", ".join(df.columns[:8]))
    runs = pd.to_numeric(df[frp], errors="coerce") if frp else pd.to_numeric(df[oaa], errors="coerce") * 0.9
    return pd.DataFrame({"player_id": pd.to_numeric(df[pid], errors="coerce"), "frp": runs}).dropna()


FRAMING_URLS = [
    "https://baseballsavant.mlb.com/leaderboard/catcher-framing?year={y}&team=&min=q&type=catcher&sortColumn=rv_tot&sortDirection=desc&csv=true",
    "https://baseballsavant.mlb.com/leaderboard/catcher-framing?year={y}&team=&min=1&type=catcher&csv=true",
    "https://baseballsavant.mlb.com/catcher_framing?year={y}&team=&min=q&sort=4,1&csv=true",
]


def framing_year(year):
    """DataFrame [player_id, frp] for catchers (framing runs). Best effort: Savant changes this page now and then, so several URLs are tried
    and a response that is not a usable CSV is skipped."""
    errs = []
    for k, u in enumerate(FRAMING_URLS):
        try:
            txt = _download(u.format(y=year), os.path.join(C.CACHE, f"framing_{year}.csv"))
            df = _read_csv(txt)
            pid = _find(df.columns, "player_id", "id", "mlbam", exact=True) or _find(df.columns, "player_id")
            rv = _find(df.columns, "rv_tot", "runs_extra_strikes", "framing_runs", "framing")
            if pid is None or rv is None:
                raise RuntimeError("unexpected columns: " + ", ".join(map(str, df.columns[:6])))
            out = pd.DataFrame({"player_id": pd.to_numeric(df[pid], errors="coerce"), "frp": pd.to_numeric(df[rv], errors="coerce")}).dropna()
            if len(out):
                return out
            raise RuntimeError("no rows")
        except Exception as e:
            errs.append(str(e)[:50])
    raise RuntimeError("; ".join(errs))


def field_runs(as_of, verbose=True):
    """{player id: shrunk fielding runs per 162} using the three most recent seasons before `as_of`."""
    cur = as_of.year if as_of.month >= 4 else as_of.year - 1
    per = {}                                       # pid -> list of (weight, runs)
    warned = set()
    for k, w in enumerate(SEASON_WEIGHTS):
        y = cur - k
        for name, fn in (("fielding", oaa_year), ("catcher framing", framing_year)):
            try:
                df = fn(y)
            except Exception as e:
                if (name, y) not in warned and verbose:
                    print(f"  (note: Savant {name} {y} unavailable: {str(e)[:110]}; those players get 0 fielding runs for that season)")
                warned.add((name, y))
                continue
            for pid, frp in zip(df["player_id"].astype(int), df["frp"]):
                per.setdefault(int(pid), []).append((w, float(frp)))
    out = {}
    for pid, lst in per.items():
        W = sum(w for w, _ in lst)
        mean = sum(w * r for w, r in lst) / W
        out[pid] = mean * (W / (W + C.FIELD_RELIABILITY_K))
    return out
