"""Small wrapper around the free MLB Stats API (statsapi.mlb.com): teams, players (with batting/throwing hand), rosters.
Responses are cached on disk so repeat runs are instant and gentle on the API."""
import datetime as dt
import difflib
import hashlib
import json
import os
import re
import time
import unicodedata

import config as C

BASE = "https://statsapi.mlb.com/api/v1"
API_CACHE = os.path.join(C.CACHE, "api")


def _get(path, params=None, ttl_hours=12.0):
    import requests
    os.makedirs(API_CACHE, exist_ok=True)
    key = hashlib.md5((path + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()
    fp = os.path.join(API_CACHE, key + ".json")
    if os.path.exists(fp) and (time.time() - os.path.getmtime(fp)) < ttl_hours * 3600:
        return json.load(open(fp))
    last = None
    for k in range(3):
        try:
            r = requests.get(BASE + path, params=params, headers=C.HEADERS, timeout=40)
            if r.status_code == 200:
                data = r.json()
                json.dump(data, open(fp, "w"))
                return data
            last = f"HTTP {r.status_code}"
        except Exception as e:
            last = str(e)[:80]
        time.sleep(2 * (k + 1))
    if os.path.exists(fp):                         # stale cache is better than nothing
        return json.load(open(fp))
    raise RuntimeError(f"MLB Stats API failed for {path}: {last}")


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def season_for(date):
    return date.year if date.month >= 3 else date.year - 1


def teams():
    d = _get("/teams", {"sportId": 1}, ttl_hours=24 * 30)
    out = []
    for t in d.get("teams", []):
        out.append(dict(id=t["id"], name=t["name"], abbr=t.get("abbreviation", ""), short=t.get("teamName", ""),
                        city=t.get("locationName", "")))
    return out


def find_team(query):
    """Match what a person types ('yankees', 'NYY', 'new york yankees', 'sox') to teams. Returns a list of candidates, best first."""
    q = norm(query)
    ts = teams()
    if not q:
        return []
    exact = [t for t in ts if q in (norm(t["abbr"]), norm(t["name"]), norm(t["short"]))]
    if exact:
        return exact
    hits = [t for t in ts if q in norm(t["name"]) or q in norm(t["short"]) or q in norm(t["city"])]
    if hits:
        return hits
    names = {norm(t["name"]): t for t in ts}
    close = difflib.get_close_matches(q, list(names), n=3, cutoff=0.6)
    return [names[c] for c in close]


def players(season):
    """Every MLB player for the season: id, name, hands, position, current team."""
    d = _get(f"/sports/1/players", {"season": season}, ttl_hours=24 * 3)
    out = []
    for p in d.get("people", []):
        out.append(dict(id=p["id"], name=p.get("fullName", ""), bats=(p.get("batSide") or {}).get("code", "R"),
                        throws=(p.get("pitchHand") or {}).get("code", "R"),
                        pos=(p.get("primaryPosition") or {}).get("abbreviation", ""),
                        pos_type=(p.get("primaryPosition") or {}).get("type", ""),
                        team_id=(p.get("currentTeam") or {}).get("id"), active=p.get("active", True)))
    return out


def find_player(query, season, pitchers_only=False):
    """Candidates for a typed name, best first."""
    q = norm(query)
    ps = players(season)
    if pitchers_only:
        ps = [p for p in ps if p["pos"] in ("P", "TWP") or p["pos_type"] == "Pitcher"]
    exact = [p for p in ps if norm(p["name"]) == q]
    if exact:
        return exact
    parts = q.split()
    hits = [p for p in ps if all(w in norm(p["name"]) for w in parts)]
    if hits:
        return hits[:8]
    names = {}
    for p in ps:
        names.setdefault(norm(p["name"]), p)
    close = difflib.get_close_matches(q, list(names), n=5, cutoff=0.6)
    return [names[c] for c in close]


def roster_hitters(team_id, date):
    """Active-roster position players for a team as of `date` (falls back to the 40-man roster in the offseason)."""
    season = season_for(date)
    by_id = {p["id"]: p for p in players(season)}
    out = []
    for rt in ("active", "40Man"):
        try:
            d = _get(f"/teams/{team_id}/roster", {"rosterType": rt, "date": date.isoformat()}, ttl_hours=6)
        except Exception:
            continue
        for r in d.get("roster", []):
            pid = r["person"]["id"]
            pos = (r.get("position") or {}).get("abbreviation", "")
            typ = (r.get("position") or {}).get("type", "")
            info = by_id.get(pid, {})
            if pos == "P" or typ == "Pitcher":
                continue
            out.append(dict(id=pid, name=r["person"].get("fullName", info.get("name", str(pid))), pos=pos or info.get("pos", "DH"),
                            bats=info.get("bats", "R")))
        if len(out) >= 9:
            return out
    return out


def risp_stats(player_ids, season):
    """{player id: {"ab", "h", "avg"}} batting with runners in scoring position for the season (MLB Stats API situational split, code 'risp').
    Players with no at-bats in that spot (or a failed lookup) are left out."""
    out, fails = {}, 0
    for pid in player_ids:
        if fails >= 2:                                  # the API is not answering: stop instead of waiting on every player
            break
        try:
            d = _get(f"/people/{pid}/stats", {"stats": "statSplits", "group": "hitting", "season": season, "sitCodes": "risp"}, ttl_hours=12)
            splits = [s for st in d.get("stats", []) for s in st.get("splits", [])]
            if not splits:
                continue
            st = splits[0].get("stat", {})
            ab, h = int(st.get("atBats", 0)), int(st.get("hits", 0))
            if ab > 0:
                out[int(pid)] = {"ab": ab, "h": h, "avg": h / ab}
            fails = 0
        except Exception:
            fails += 1
    return out
