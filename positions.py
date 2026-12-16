"""Choose the nine hitters AND the defensive position each one plays.

Every (player, slot) pairing gets a value in runs per game:
    batting runs   = (projected wOBA vs this pitcher - league wOBA) / wOBA scale * plate appearances per game
    position value = (positional adjustment of the slot + the player's fielding runs, if he plays his natural position
                      - a penalty for playing out of position) / 162
A small dynamic program then finds the set of nine players and slot assignment with the highest total, so a great hitter
can win a spot at DH or 1B while a glove-first shortstop only plays where his defence is worth more than the bat he costs.
"""
import numpy as np

import config as C

NATURAL = {"C": ["C"], "1B": ["1B"], "2B": ["2B"], "3B": ["3B"], "SS": ["SS"], "LF": ["LF"], "CF": ["CF"], "RF": ["RF"],
           "OF": ["LF", "CF", "RF"], "IF": ["2B", "3B", "SS"], "DH": ["DH"], "TWP": ["DH"], "UT": ["DH"]}
ALTERNATE = {"C": ["1B", "DH"], "1B": ["DH"], "2B": ["1B", "3B", "SS", "DH"], "3B": ["1B", "2B", "SS", "DH"],
             "SS": ["2B", "3B", "1B", "DH"], "LF": ["RF", "CF", "1B", "DH"], "CF": ["LF", "RF", "DH"], "RF": ["LF", "CF", "1B", "DH"],
             "OF": ["1B", "DH"], "IF": ["1B", "DH"], "DH": ["1B", "LF", "RF"], "TWP": ["1B", "LF", "RF"], "UT": ["1B", "LF", "RF", "2B", "3B"]}


def pair_penalty(primary, slot):
    """Runs per 162 lost by playing `slot` for a man whose listed position is `primary` (0 when it is his natural position)."""
    nat = NATURAL.get(primary, ["DH"])
    if slot in nat:
        return 0.0
    for listed, slots, cost in C.FLEX_GROUPS:                  # utility infielders cover 2B/3B/SS, outfielders cover LF/CF/RF
        if primary in listed and slot in slots:
            return cost
    base = nat[0] if nat else "DH"
    if slot in ALTERNATE.get(primary, []):
        if slot == "DH":
            return 0.0
        return C.OOP_BASE + 0.6 * max(0.0, C.POS_ADJ[slot] - C.POS_ADJ.get(base, 0.0))
    return C.OOP_ANY + (60.0 if slot == "C" else C.OOP_BASE)


def slot_values(players, woba, lg_woba, field_runs):
    """N x 9 matrix of values (runs per game). players: list of dicts with 'pos'; field_runs: {player id: fielding runs per 162}."""
    n = len(players)
    V = np.zeros((n, len(C.SLOTS)))
    for i, p in enumerate(players):
        bat = (woba[i] - lg_woba) / C.WOBA_SCALE * C.PA_PER_GAME
        for j, s in enumerate(C.SLOTS):
            pen = pair_penalty(p["pos"], s)
            fld = field_runs.get(p["id"], 0.0) if (pen == 0.0 and s != "DH") else 0.0
            V[i, j] = bat + (C.POS_ADJ[s] + fld - pen) / 162.0
    return V


def assign(V):
    """Best set of 9 distinct players, one per slot. Returns [(player index, slot index)] and the total value."""
    n, m = V.shape
    if n < m:
        raise ValueError(f"need at least {m} hitters, only {n} available")
    full = (1 << m) - 1
    NEG = -1e18
    dp = np.full((n + 1, full + 1), NEG)
    dp[0, 0] = 0.0
    take = {}
    for i in range(n):
        for mask in range(full + 1):
            cur = dp[i, mask]
            if cur == NEG:
                continue
            if cur > dp[i + 1, mask]:                       # sit this player
                dp[i + 1, mask] = cur
                take[(i + 1, mask)] = None
            for s in range(m):
                if not mask & (1 << s):
                    nm = mask | (1 << s)
                    v = cur + V[i, s]
                    if v > dp[i + 1, nm]:
                        dp[i + 1, nm] = v
                        take[(i + 1, nm)] = (mask, s)
    out, mask = [], full
    for i in range(n, 0, -1):
        t = take.get((i, mask))
        if t is not None:
            out.append((i - 1, t[1]))
            mask = t[0]
    out.reverse()
    return out, float(dp[n, full])


def assign_free(woba):
    """No-position mode: just the nine best bats."""
    order = list(np.argsort(-np.asarray(woba))[:9])
    return [(int(i), None) for i in order]
