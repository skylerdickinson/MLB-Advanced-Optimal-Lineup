#!/usr/bin/env python3
"""Optimal lineup vs a specific starting pitcher.

    python3 lineup.py
        asks for your team name, then the opposing pitcher's name, then prints and saves the lineup. Repeats until you press Enter.

    python3 lineup.py --team Yankees --pitcher "Gerrit Cole"       # one-shot, no questions
    python3 lineup.py --team Dodgers                                # no pitcher: shows best lineups vs righties / lefties
    python3 lineup.py --team Cubs --pitcher "Max Fried" --date 2026-09-14    # replay a past day using only data before it

What it does for every hitter on the active roster:
  1. projects the plate-appearance outcome mix against THAT pitcher (platoon, recency, regression to the mean, log5 matchup,
     pitch mix, and pitch-angle vs bat-angle),
  2. adds fielding value (Savant outs above average / fielding runs) and the positional adjustment,
  3. shows each hitter's chance of a hit, home run, strikeout and field out per plate appearance,
  4. picks the best nine AND the position each one plays,
  5. finds the batting order that scores the most in thousands of simulated games,
  6. shows the best lineup versus right-handers and left-handers in general.
"""
import argparse
import csv
import datetime as dt
import os
import sys

import numpy as np

import config as C
import data_pull as DP
import fielding as FLD
import hit_hr_model as HH
import mlbapi as API
import positions as POS
import simulate as SIM
from model import MatchupModel

SIDE_NAME = {"R": "right-handed", "L": "left-handed"}


# ------------------------------------------------------------------ prompts
def choose(cands, label, fmt):
    """Pick one of several candidates (or return the only one). None if the user gives up."""
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    print(f"  Several {label} match:")
    for i, c in enumerate(cands, 1):
        print(f"    {i}. {fmt(c)}")
    while True:
        s = input("  Which one? (number, Enter to cancel): ").strip()
        if not s:
            return None
        if s.isdigit() and 1 <= int(s) <= len(cands):
            return cands[int(s) - 1]


def pick_team(text):
    c = choose(API.find_team(text), "teams", lambda t: f"{t['name']} ({t['abbr']})")
    if c is None:
        print(f"  Couldn't find a team called '{text}'.")
    return c


def pick_pitcher(text, season):
    c = choose(API.find_player(text, season, pitchers_only=True), "pitchers",
               lambda p: f"{p['name']} ({p['throws']}HP, team id {p['team_id']})")
    if c is None:
        print(f"  Couldn't find a pitcher called '{text}'.")
    return c


# ------------------------------------------------------------------ the work
def project_all(snap, hitters, pitcher_id, throws, hh=None, date=None):
    """Matchup projection for every hitter, plus hit % and home-run % per plate appearance (from the trained gradient-boosted
    models when hit_hr_model.py --train has been run, otherwise from the matchup model's own probabilities)."""
    out = [snap.project(h["id"], h["bats"], pitcher_id, throws, detail=True) for h in hitters]
    try:
        scores, src = HH.score_many(hh, snap, hitters, pitcher_id, throws)
    except Exception:
        scores = [{"hit": float(pr["probs"][[3, 4, 5, 6]].sum()), "hr": float(pr["probs"][6]), "k": float(pr["probs"][0]), "out": float(pr["probs"][7])}
                  for pr in out]
        src = "matchup model"
    for pr, sc in zip(out, scores):
        pr["p_hit"], pr["p_hr"], pr["p_k"], pr["p_out"], pr["hh_src"] = sc["hit"], sc["hr"], sc["k"], sc["out"], src
    return out


def parse_locks(text, hitters):
    """'Cooper Pratt:SS, Joey Ortiz:3B' -> ({hitter index: slot}, [messages about anything that could not be used])."""
    locks, notes, used_slots = {}, [], set()
    for part in (text or "").split(","):
        if not part.strip():
            continue
        name, _, slot = part.rpartition(":")
        name, slot = API.norm(name), slot.strip().upper()
        if not name or slot not in C.SLOTS:
            notes.append(f"'{part.strip()}' ignored: use the form  Name:POSITION  with a position from {', '.join(C.SLOTS)}")
            continue
        hit = [i for i, h in enumerate(hitters) if name in API.norm(h["name"])]
        if len(hit) != 1:
            notes.append(f"'{part.strip()}' ignored: " + ("no hitter on the roster by that name (or he is out today)" if not hit else "more than one hitter matches, use the full name"))
        elif hit[0] in locks or slot in used_slots:
            notes.append(f"'{part.strip()}' ignored: that player or position is already locked")
        else:
            locks[hit[0]] = slot
            used_slots.add(slot)
    return locks, notes


def best_nine(snap, hitters, projs, field, use_positions, locks=None):
    woba = np.array([p["woba"] for p in projs])
    if use_positions:
        V = POS.slot_values(hitters, woba, snap.lg_woba, field)
        BIG = 1000.0
        for i, slot in (locks or {}).items():              # a locked player is forced into his position and nobody else can take it
            j = C.SLOTS.index(slot)
            V[:, j] -= BIG
            V[i, :] -= BIG
            V[i, j] += 2 * BIG
        pairs, total = POS.assign(V)
        return [(i, C.SLOTS[s]) for i, s in pairs], total
    return [(i, "-") for i, _ in POS.assign_free(woba)], None


def run_matchup(team, pitcher, date, model, args, field, hh=None):
    season = API.season_for(date)
    hitters = API.roster_hitters(team["id"], date)
    if args.exclude:
        ex = [API.norm(x) for x in args.exclude.split(",") if x.strip()]
        hitters = [h for h in hitters if not any(e in API.norm(h["name"]) for e in ex)]
    if len(hitters) < 9:
        print(f"  Only {len(hitters)} hitters found on the {team['name']} roster for {date}; need at least 9.")
        return None
    snap = model.snapshot(date)
    throws = pitcher["throws"] if pitcher else None
    use_pos = not args.no_positions

    res = {"team": team, "pitcher": pitcher, "date": date, "hitters": hitters}
    try:
        res["risp"] = API.risp_stats([h["id"] for h in hitters], season)
    except Exception:
        res["risp"] = {}
    # ---- versus the named pitcher
    if pitcher:
        projs = project_all(snap, hitters, pitcher["id"], throws, hh)
        locks, lock_notes = parse_locks(getattr(args, "play", None), hitters) if use_pos else ({}, [])
        for n in lock_notes:
            print("  " + n)
        chosen, _ = best_nine(snap, hitters, projs, field, use_pos, locks)
        idx = [i for i, _ in chosen]
        P = np.array([projs[i]["probs"] for i in idx])
        opt = SIM.optimize_order(P)
        order = opt["order"]
        lineup = []
        for spot, o in enumerate(order, 1):
            i, slot = chosen[o]
            fld = field.get(hitters[i]["id"], 0.0) if (use_pos and slot != "DH" and POS.pair_penalty(hitters[i]["pos"], slot) == 0.0) else 0.0   # his fielding number only counts at his own position
            lineup.append(dict(spot=spot, slot=slot, h=hitters[i], p=projs[i], field=fld))
        res.update(projs=projs, lineup=lineup, opt=opt, chosen=[hitters[i]["id"] for i in idx],
                   locks=[(hitters[i]["name"], sl) for i, sl in locks.items()])
        res["usage"] = snap.usage(pitcher["id"])
        res["bat_targets"] = {s: snap.bat_angle_targets(pitcher["id"], s, throws) for s in ("R", "L")}
        res["lg_A"] = snap.lg_A
    # ---- generic versus right-handers / left-handers
    plat = {}
    for t in ("R", "L"):
        pj = project_all(snap, hitters, None, t, hh)
        ch, _ = best_nine(snap, hitters, pj, field, use_pos)
        plat[t] = dict(projs=pj, nine=[(hitters[i], s, pj[i]["woba"]) for i, s in ch])
    res["plat"] = plat
    res["lg_woba"] = snap.lg_woba
    return res


# ------------------------------------------------------------------ output
def fmt_pct(p, c):
    return f"{100 * p[c]:4.1f}"


HEAT_MARK = "  Hitter's attack angle minus the angle that matches the pitch (degrees; + = swings steeper than the pitch needs, - = flatter):"


def bat_angle_section(r):
    """PITCH PATH vs BAT PATH: for every hitter and every pitch type this pitcher throws, how well the hitter's bat path matches the
    pitch's path. Colour grid in the PDF."""
    pitcher, tg = r["pitcher"], r.get("bat_targets")
    L = ["", "PITCH PATH vs BAT PATH"]
    if not tg or all(t is None for t in tg["R"]) and all(t is None for t in tg["L"]):
        L.append("  (not enough bat-tracking data in the cache yet: needs 2024+ Statcast)")
        r["bat_heat"] = None
        return L
    mix = {s: self_mix(r, s) for s in ("R", "L")}
    cols = []
    for f in range(C.NF):
        if max(mix["R"][f], mix["L"][f]) < 0.03:
            continue
        ents = [tg[s][f] for s in ("R", "L") if tg[s][f]]
        if ents:
            cols.append((f, float(np.mean([e["V"] for e in ents])), max(mix["R"][f], mix["L"][f])))
    rows = []
    in_lineup = {x["h"]["id"] for x in r["lineup"]}
    bench = sorted(({"h": h, "p": p} for h, p in zip(r["hitters"], r["projs"]) if h["id"] not in in_lineup), key=lambda x: -x["p"]["woba"])
    for x in list(r["lineup"]) + bench:                                  # the whole roster: the nine in the lineup first (*), then everyone else
        A, a = x["p"]["angle_info"]["A"], x["p"].get("arsenal")
        if A is None or a is None or not cols:
            continue
        stand = x["p"]["stand"]
        gaps = [None if tg[stand][f] is None else float(A - tg[stand][f]["A_plane"]) for f, _, _ in cols]
        use = [(a["use"][f], g) for (f, _, _), g in zip(cols, gaps) if g is not None]
        w = sum(u for u, _ in use)
        overall = sum(u * g for u, g in use) / w if w > 0 else None
        rows.append((("* " if x["h"]["id"] in in_lineup else "  ") + x["h"]["name"], float(A), gaps, overall, float(x["p"]["d_angle"])))
    r["bat_heat"] = {"cols": [(C.FAMILY_NAMES[f], V, u) for f, V, u in cols], "rows": rows}
    if not rows:
        L.append("  (not enough bat-tracking data in the cache yet: needs 2024+ Statcast)")
        return L
    L.append(f"  Attack angle = how steeply the bat moves upward at contact (league average about {r['lg_A']:.0f} deg). Pitch angle = how steeply the pitch drops (more negative = steeper).")
    L.append("  The bat should travel along the pitch's plane, so a steeper pitch calls for a steeper swing. A rule of thumb, not a fitted number.")
    L.append(HEAT_MARK)
    L.append(f"  (dark green = within {C.HEAT_DARK:.0f} deg, light green = within {C.HEAT_LIGHT:.0f} deg, yellow = further away; * = in the optimal lineup; the whole roster is shown)")
    L.append(f"  {'hitter':<24} {'attack angle':>12}  " + " ".join(f"{C.FAMILY_NAMES[f][:13]:>13}" for f, _, _ in cols) + f" {'overall':>9}")
    L.append(f"  {'pitch approach angle':<24} {'':>12}  " + " ".join(f"{V:10.1f} deg" for _, V, _ in cols))
    for name, A, gaps, overall, eff in rows:
        cells = " ".join(f"{g:+13.1f}" if g is not None else f"{'-':>13}" for g in gaps)
        ov = f"{overall:+9.1f}" if overall is not None else f"{'-':>9}"
        L.append(f"  {name[:24]:<24} {A:9.1f} deg  {cells} {ov}")
    return L


def self_mix(r, stand):
    """This pitcher's usage of each pitch group to hitters on the given side (from the hitters' arsenal data, else even)."""
    for x in r["lineup"]:
        a = x["p"].get("arsenal")
        if a is not None and x["p"]["stand"] == stand:
            return a["use"]
    for x in r["lineup"]:
        a = x["p"].get("arsenal")
        if a is not None:
            return a["use"]
    return [1.0 / C.NF] * C.NF


def report_text(r, field_ok, specific_extra=""):
    """specific_extra: more text about THIS pitcher (e.g. the whole-roster probability table), placed at the end of Part 1."""
    team, pitcher, date = r["team"], r["pitcher"], r["date"]
    L = []
    L.append("=" * 112)
    if pitcher:
        L.append(f"  {team['name'].upper()} vs {pitcher['name']} ({pitcher['throws']}HP)   {date}")
    else:
        L.append(f"  {team['name'].upper()}   {date}   (no pitcher given: general lineups vs right- and left-handers)")
    L.append("=" * 112)
    if pitcher:
        o = r["opt"]
        lgw = r["lg_woba"]
        S_lineup, S_ars, S_path = [], [], []
        S_lineup.append("")
        S_lineup.append("OPTIMAL LINEUP vs " + pitcher["name"].upper() + "  (projected wOBA includes platoon, pitch mix and pitch-angle/bat-angle effects vs this pitcher)")
        S_lineup.append(f"  {'#':>2} {'Pos':<3} {'Player':<24} {'B':<2} {'wOBA':>5} {'base':>5} {'mix':>6} {'angle':>6}  {'K%':>5} {'BB%':>4} {'Hit%':>5} {'HR%':>4} {'FOut%':>5}  {'bat runs':>8} {'field':>6}  {'RISP BA':>7}")
        for x in r["lineup"]:
            p, h = x["p"], x["h"]
            bat162 = (p["woba"] - lgw) / C.WOBA_SCALE * C.PA_PER_GAME * 162
            rs = r.get("risp", {}).get(h["id"])
            samp = f"{rs['avg']:.3f}".lstrip("0") if rs else "-"
            S_lineup.append(f"  {x['spot']:>2} {x['slot']:<3} {h['name'][:24]:<24} {p['stand'] if h['bats'] != 'S' else 'S':<2} {p['woba']:.3f} {p['base']:.3f} {p['d_mix']:+.3f} {p['d_angle']:+.3f}  "
                            f"{100 * p['p_k']:5.1f} {fmt_pct(p['probs'], 1)} {100 * p['p_hit']:5.1f} {100 * p['p_hr']:4.1f} {100 * p['p_out']:5.1f}  {bat162:+8.1f} {x['field']:+6.1f}  {samp:>7}")
        S_lineup.append(f"  K%, BB%, Hit%, HR%, FOut% = chance per plate appearance vs this pitcher (from the {'gradient-boosted model' if r['lineup'][0]['p']['hh_src'] == 'gradient boosting' else 'matchup model'}).  "
                        f"bat runs / field = runs per 162 games.  RISP BA = batting average with runners in scoring position this season.  League wOBA {lgw:.3f}.")
        S_lineup.append("")
        S_lineup.append("")
        S_lineup.append(f"  ESTIMATED RUNS PER GAME: {o['runs']:.2f}   ({o['gain_vs_baseline']:+.3f} vs. batting the same nine best-to-worst)")
        S_lineup.append("  Position flex: hitters listed at SS or 3B can play 2B, 3B or SS, and outfielders can play LF, CF or RF (cost "
                        + " / ".join(f"{c:.1f}" for _, _, c in C.FLEX_GROUPS) + " runs per 162 games).")
        if r.get("locks"):
            S_lineup.append("  Position locks applied (set by you, not chosen by the model): " + ", ".join(f"{n} at {sl}" for n, sl in r["locks"]))
        # bench
        used = set(r["chosen"])
        bench = [(h, pr) for h, pr in zip(r["hitters"], r["projs"]) if h["id"] not in used]
        if bench:
            S_lineup.append("")
            S_lineup.append("NOT IN THE LINEUP (projected wOBA vs this pitcher)")
            S_lineup.append("  " + "   ".join(f"{h['name']} {pr['woba']:.3f}" for h, pr in sorted(bench, key=lambda t: -t[1]["woba"])))
        # arsenal detail
        S_ars.append("")
        S_ars.append(f"{pitcher['name'].upper()}'S PITCH MIX  (% of his pitches that are each type; recent seasons weighted more)")
        u = r.get("usage")
        if u is None:
            S_ars.append("  (no pitch-level data for him in the cache yet)")
        else:
            S_ars.append(f"  {'':<24} " + "".join(f"{n:^22}" for n in C.FAMILY_NAMES) + f"{'pitches':^10}")
            for lab, key, n in (("overall", "all", u["n"]), ("vs right-handed hitters", "R", u["n_R"]), ("vs left-handed hitters", "L", u["n_L"])):
                S_ars.append(f"  {lab:<24} " + "".join(f"{('%.1f%%' % (100 * v)) if v == v else '-':^22}" for v in u[key]) + f"{n:^10.0f}")
        S_ars.append("")
        S_ars.append(f"{pitcher['name'].upper()}'S ARSENAL vs EACH HITTER  (usage % of each pitch type to that hitter's side / the hitter's run value per 100 pitches vs league average;")
        S_ars.append(f"  + = the hitter does better than average against that pitch type, - = worse; in the PDF the number is green at {C.ARS_GREEN:+.1f} or better, red at {C.ARS_RED:+.1f} or worse, yellow in between)")
        W = 22                                             # every column is W wide, header and numbers both centred in it
        S_ars.append(f"  {'':<24} " + "".join(f"{n:^{W}}" for n in C.FAMILY_NAMES))
        S_ars.append(f"  {'':<24} " + "".join(f"{'usage / vs lg':^{W}}" for _ in C.FAMILY_NAMES))
        any_ars = False
        r["ars"] = {"names": list(C.FAMILY_NAMES), "rows": []}
        for x in r["lineup"]:
            a = x["p"]["arsenal"]
            if a is None:
                continue
            any_ars = True
            r["ars"]["rows"].append((x["h"]["name"], [(100 * a["use"][f], 100 * a["edge"][f]) for f in range(C.NF)]))
            cells = "".join(f"{('%3.0f%%   %+.1f' % (100 * a['use'][f], 100 * a['edge'][f])):^{W}}" for f in range(C.NF))
            S_ars.append(f"  {x['h']['name'][:24]:<24} {cells}")
        if not any_ars:
            S_ars.append("  (no pitch-level data in the cache yet)")
        L.append("")
        L.append("#" * 112)
        L.append(f"  PART 1 - AGAINST {pitcher['name'].upper()}  (everything in this part is about this specific pitcher and tonight's game)")
        L.append("#" * 112)
        L.extend(S_ars)                                   # 1. the pitcher's arsenal against each hitter
        L.extend(S_lineup)                                # 2. optimal lineup (and who is not in it)
        if specific_extra:
            L.append(specific_extra)                      # 3. whole roster: K / BB / hit / HR / field-out % and past stat vs him
        L.extend(bat_angle_section(r))                    # 4. pitch path vs bat path (colour grid in the PDF)
    # ---- platoon (general, not about this pitcher)
    L.append("")
    L.append("#" * 112)
    if pitcher:
        L.append("  PART 2 - VERSUS GENERAL PITCHERS  (not about this pitcher: how the team lines up against ANY right-hander or ANY left-hander)")
    else:
        L.append("  VERSUS GENERAL PITCHERS  (no pitcher given: how the team lines up against ANY right-hander or ANY left-hander)")
    L.append("#" * 112)
    L.append("")
    L.append("BEST LINEUP vs ANY RIGHT-HANDER and vs ANY LEFT-HANDER  (a league-average pitcher of that hand; wOBA)")
    nr, nl = r["plat"]["R"]["nine"], r["plat"]["L"]["nine"]
    L.append(f"  {'vs RHP':<44} {'vs LHP'}")
    for k in range(9):
        a, b = nr[k], nl[k]
        L.append(f"  {a[1]:<3} {a[0]['name'][:28]:<28} {a[2]:.3f}      {b[1]:<3} {b[0]['name'][:28]:<28} {b[2]:.3f}")
    L.append("")
    L.append("EVERY HITTER: projected wOBA vs ANY RHP / vs ANY LHP (platoon gap; not specific to this pitcher)")
    rows = []
    for h, pr, pl in zip(r["hitters"], r["plat"]["R"]["projs"], r["plat"]["L"]["projs"]):
        rows.append((h["name"], h["bats"], h["pos"], pr["woba"], pl["woba"], pr["n_hand"], pl["n_hand"]))
    for name, b, pos, wr, wl, nr_, nl_ in sorted(rows, key=lambda t: -max(t[3], t[4])):
        better = "RHP" if wr > wl else "LHP"
        L.append(f"  {name[:26]:<26} {b} {pos:<3}  vs R {wr:.3f}  vs L {wl:.3f}  gap {abs(wr - wl):.3f} (better vs {better})   [{nr_:.0f} / {nl_:.0f} PA]")
    if not field_ok:
        L.append("")
        L.append("Note: Savant fielding numbers could not be loaded, so fielding runs are 0 (only positional adjustments applied).")
    L.append("")
    L.append("Projections, not guarantees: a model of past performance. Small samples are regressed toward the league average.")
    return "\n".join(L)


import re

_HEADER_RE = re.compile(r"^(OPTIMAL LINEUP|NOT IN THE LINEUP|BEST BAT ANGLE|PITCH PATH vs BAT PATH|BEST LINEUP vs ANY|EVERY HITTER|HOW WELL|[A-Z .'\-]{3,40}'S (PITCH MIX|ARSENAL vs EACH HITTER))")


def build_pdf(path, text, heat, ars=None):
    """Combined report as a PDF: big banner for each Part, a large shaded heading over every section, small monospaced tables, and the
    bat-angle heat map in colour."""
    import textwrap
    from xml.sax.saxutils import escape
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import KeepTogether, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle, XPreformatted

    navy, soft = colors.HexColor("#1f2a44"), colors.HexColor("#e3e9f5")
    body = getSampleStyleSheet()["Code"]
    body.fontSize, body.leading = 5.4, 6.4
    st_title = ParagraphStyle("T", fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=navy, spaceAfter=2)
    st_banner = ParagraphStyle("B", fontName="Helvetica-Bold", fontSize=9.5, leading=12, textColor=colors.white)
    st_head = ParagraphStyle("H", fontName="Helvetica-Bold", fontSize=8.5, leading=10.5, textColor=navy, backColor=soft, borderPadding=(2, 3, 2, 3),
                             spaceBefore=8, spaceAfter=3)
    st_key = ParagraphStyle("K", parent=st_head, textColor=colors.white, backColor=navy, fontSize=9, leading=11, borderPadding=(3, 4, 3, 4))
    body_bold = ParagraphStyle("BB", parent=body, fontName="Courier-Bold", fontSize=6.3, leading=7.6)
    st_runs = ParagraphStyle("R", fontName="Helvetica-Bold", fontSize=9, leading=11, textColor=navy, spaceBefore=3, spaceAfter=2)
    st_note = ParagraphStyle("N", fontName="Helvetica-Oblique", fontSize=6.4, leading=8, textColor=colors.HexColor("#555555"), spaceAfter=3)

    def wrap(lines, bold=False, vs_him=False):
        width = 138 if bold else 165                      # characters per line that fit the page at each font size
        hdr = next((ln for ln in lines if "vs him" in ln and "best / worst" in ln), None) if vs_him else None
        if hdr is not None:                               # whole-roster table: the "vs him" column is set in bold
            c0, c1 = hdr.index("vs him"), hdr.index("best / worst")
            out, in_table = [], True
            for ln in lines:
                if not ln.strip():
                    in_table = False
                if in_table and len(ln) > c0 and ln.rstrip() != ln.strip() and not ln.lstrip().startswith("*"):
                    out.append(escape(ln[:c0]) + "<b>" + escape(ln[c0:c1]) + "</b>" + escape(ln[c1:]))
                else:
                    out += [escape(x) for x in ((textwrap.wrap(ln, width, subsequent_indent="      ", drop_whitespace=False) or [""]) if len(ln) > width else [ln])]
            return XPreformatted("\n".join(out), body)
        out = []
        for ln in lines:
            out += (textwrap.wrap(ln, width, subsequent_indent="      ", drop_whitespace=False) or [""]) if len(ln) > width else [ln]
        return Preformatted("\n".join(out), body_bold if bold else body)

    def split_title(line):
        m = re.match(r"^(.*?)\s+(\(.*)$", line.strip())
        return (m.group(1), m.group(2)) if m else (line.strip(), "")

    def flow(lines, first):
        """Turn report lines into flowables."""
        out, buf, i = [], [], 0
        mode = {"bold": False}

        def flush():
            while buf and not buf[0].strip():
                buf.pop(0)
            while buf and not buf[-1].strip():
                buf.pop()
            if buf:
                out.append(wrap(list(buf), mode["bold"], mode.get("roster", False)))
            buf.clear()
        while i < len(lines):
            ln = lines[i]
            nxt2 = lines[i + 2] if i + 2 < len(lines) else ""
            if ln.startswith("#" * 20) and nxt2.startswith("#" * 20):                       # Part banner
                flush()
                mode["bold"] = False
                t = Table([[Paragraph(escape(lines[i + 1].strip()), st_banner)]], colWidths=[576])
                t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), navy), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                                       ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
                out += [Spacer(1, 10), t, Spacer(1, 4)]
                i += 3
            elif ln.startswith("=" * 20) and nxt2.startswith("=" * 20) and lines[i + 1].strip():     # title or boxed section heading
                flush()
                mode["bold"] = False
                title, note = split_title(lines[i + 1])
                mode["roster"] = title.startswith("WHOLE ROSTER")
                if first and not out:
                    out.append(Paragraph(escape(title), st_title))
                else:
                    out.append(Paragraph(escape(title), st_head))
                    if note:
                        out.append(Paragraph(escape(note), st_note))
                i += 3
            elif ln and not ln.startswith(" ") and _HEADER_RE.match(ln):                       # section heading
                flush()
                title, note = split_title(ln)
                if note.count("(") > note.count(")") and i + 1 < len(lines) and lines[i + 1].startswith(" "):
                    note += " " + lines[i + 1].strip()
                    i += 1
                mode["roster"] = False
                key = title.startswith("OPTIMAL LINEUP")
                mode["bold"] = key                                                                # the optimal lineup section is set in bold
                out.append(Paragraph(escape(title), st_key if key else st_head))
                if note:
                    out.append(Paragraph(escape(note), st_note))
                i += 1
            elif ln.startswith("  ESTIMATED RUNS PER GAME"):                                   # key number, set large and bold
                flush()
                out.append(Paragraph(escape(ln.strip()), st_runs))
                i += 1
            else:
                buf.append(ln)
                i += 1
        flush()
        return out

    def heat_story(lines, first):
        story = []
        k = next((i for i, ln in enumerate(lines) if ln == HEAT_MARK), None)
        if heat and heat["rows"] and k is not None:
            end = next((i for i in range(k + 2, len(lines)) if lines[i].strip() == ""), len(lines))     # grid rows run until the next blank line
            story += flow(lines[:k + 2], first)                                                       # up to and including the colour legend
            story.append(Spacer(1, 4))
            head = ["hitter", "attack angle"] + [f"{n}\npitch {a:.1f} deg" for n, a, _ in heat["cols"]] + ["overall"]
            data = [head]
            for name, A, gaps, overall, eff in heat["rows"]:
                data.append([name, f"{A:.1f} deg"] + [("-" if g is None else f"{g:+.1f}") for g in gaps] + ["-" if overall is None else f"{overall:+.1f}"])
            tbl = Table(data, colWidths=[110, 52] + [66] * len(heat["cols"]) + [48], hAlign="LEFT")
            sty = [("FONT", (0, 0), (-1, -1), "Courier", 6.2), ("FONT", (0, 0), (-1, 0), "Courier-Bold", 6.2),
                   ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#888888")), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                   ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8"))]
            dark, light, yellow, grey = colors.HexColor("#1b7f3b"), colors.HexColor("#9be3a6"), colors.HexColor("#ffe066"), colors.HexColor("#f2f2f2")

            def shade(v):
                if v is None:
                    return grey, colors.black
                d = abs(v)
                return (dark, colors.white) if d <= C.HEAT_DARK else ((light, colors.black) if d <= C.HEAT_LIGHT else (yellow, colors.black))
            for ri, (name, A, gaps, overall, eff) in enumerate(heat["rows"], 1):
                for ci, g in enumerate(list(gaps) + [overall], 2):
                    bg, fg = shade(g)
                    sty += [("BACKGROUND", (ci, ri), (ci, ri), bg), ("TEXTCOLOR", (ci, ri), (ci, ri), fg)]
            tbl.setStyle(TableStyle(sty))
            story.append(KeepTogether([tbl]))
            story.append(Spacer(1, 4))
            story += flow(lines[end:], False)
        else:
            story += flow(lines, first)
        return story

    def ars_table():
        names, rows = ars["names"], ars["rows"]
        data = [["hitter"] + [n for n in names for _ in (0, 1)], [""] + ["usage", "vs lg"] * len(names)]
        for name, cells in rows:
            data.append([name] + [x for u, e in cells for x in (f"{u:.0f}%", f"{e:+.1f}")])
        tbl = Table(data, colWidths=[110] + [38, 44] * len(names), hAlign="LEFT", repeatRows=2)
        sty = [("FONT", (0, 0), (-1, -1), "Courier", 6.2), ("FONT", (0, 0), (-1, 1), "Courier-Bold", 6.2),
               ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#888888")), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BACKGROUND", (0, 0), (-1, 1), colors.HexColor("#e8e8e8"))]
        for c in range(len(names)):
            sty.append(("SPAN", (1 + 2 * c, 0), (2 + 2 * c, 0)))
        green, yellow, red = colors.HexColor("#7fd68f"), colors.HexColor("#ffe066"), colors.HexColor("#f2877f")
        for ri, (name, cells) in enumerate(rows, 2):
            for c, (u, e) in enumerate(cells):
                bg = green if e >= C.ARS_GREEN else (red if e <= C.ARS_RED else yellow)
                sty.append(("BACKGROUND", (2 + 2 * c, ri), (2 + 2 * c, ri), bg))
        tbl.setStyle(TableStyle(sty))
        return tbl

    lines = text.split("\n")
    ka = next((i for i, ln in enumerate(lines) if "usage / vs lg" in ln), None) if (ars and ars.get("rows")) else None
    if ka is not None:
        end_a = next((i for i in range(ka + 1, len(lines)) if lines[i].strip() == ""), len(lines))     # arsenal rows run until the next blank line
        story = heat_story(lines[:ka - 1], True) + [Spacer(1, 3), ars_table(), Spacer(1, 4)] + heat_story(lines[end_a:], False)
    else:
        story = heat_story(lines, True)
    doc = SimpleDocTemplate(path, pagesize=letter, leftMargin=18, rightMargin=18, topMargin=18, bottomMargin=18)
    doc.build(story)


def save_outputs(r, text, make_pdf, txt=False, csv_file=False):
    """Writes the combined PDF (default). The plain-text copy and the lineup CSV are only written if asked for (txt / csv_file), and the
    text copy is also written when no PDF could be made so the report is never lost. The names of the files written are left in
    save_outputs.last."""
    os.makedirs(C.OUTDIR, exist_ok=True)
    tag = f"{r['team']['abbr']}_vs_{(r['pitcher']['name'].replace(' ', '_') if r['pitcher'] else 'general')}_{r['date']}"
    written = []
    pdf_ok = False
    if make_pdf:
        try:
            build_pdf(os.path.join(C.OUTDIR, tag + ".pdf"), text, r.get("bat_heat"), r.get("ars"))
            pdf_ok = True
            written.append(tag + ".pdf")
        except Exception as e:
            print(f"  (PDF skipped: {str(e)[:60]})")
    if txt or not pdf_ok:
        open(os.path.join(C.OUTDIR, tag + ".txt"), "w").write(text)
        written.append(tag + ".txt")
    if csv_file and r["pitcher"]:
        with open(os.path.join(C.OUTDIR, tag + ".csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["spot", "pos", "player", "bats", "proj_wOBA", "base_wOBA", "mix_delta", "angle_delta", "K%", "BB%", "Hit%", "HR%", "FieldOut%", "field_runs_162"])
            for x in r["lineup"]:
                p = x["p"]
                w.writerow([x["spot"], x["slot"], x["h"]["name"], x["h"]["bats"], f"{p['woba']:.3f}", f"{p['base']:.3f}", f"{p['d_mix']:+.4f}",
                            f"{p['d_angle']:+.4f}", f"{100 * p['p_k']:.1f}", f"{100 * p['probs'][1]:.1f}", f"{100 * p['p_hit']:.1f}", f"{100 * p['p_hr']:.1f}", f"{100 * p['p_out']:.1f}", f"{x['field']:+.1f}"])
        written.append(tag + ".csv")
    save_outputs.last = written
    return tag


def session(args, date, model, hh, field, field_ok, extra=None, footer=None):
    """Ask for team, pitcher and absentees, then print and save the report; repeat until the user quits.
    `extra(result)` returns more text about the named pitcher (placed at the end of Part 1); `footer(result)` returns text added at the very end."""
    season = API.season_for(date)
    first = True
    while True:
        tq = args.team if (first and args.team) else input("\nTeam name (Enter to quit): ").strip()
        if not tq:
            break
        team = pick_team(tq)
        if team is None:
            if args.team:
                break
            continue
        if first and args.team:
            pq = args.pitcher or ""
        else:
            pq = input("Opposing pitcher name (Enter to skip): ").strip()
        pitcher = pick_pitcher(pq, season) if pq else None
        if pq and pitcher is None and not (first and args.team):
            continue
        if not args.exclude and not (first and args.team):
            ex = input("Anyone out today? (names, comma-separated, Enter for nobody): ").strip()
            args.exclude = ex or None
        if not getattr(args, "play", None) and not (first and args.team) and not args.no_positions:
            pl = input("Lock anyone at a position? (e.g. Cooper Pratt:SS, Joey Ortiz:3B, Enter for none): ").strip()
            args.play = pl or None
        r = run_matchup(team, pitcher, date, model, args, field, hh)
        if r:
            text = report_text(r, field_ok, extra(r) if extra else "")
            if footer:
                text += "\n" + footer(r)
            print("\n" + text)
            save_outputs(r, text, not args.no_pdf, getattr(args, "txt", False), getattr(args, "csv", False))
            print("\nSaved to " + C.OUTDIR + ": " + ", ".join(save_outputs.last))
        if first and args.team:
            break
        first = False
        args.exclude = None



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--team", help="your team (name, city, or abbreviation); asked if left out")
    ap.add_argument("--pitcher", help="opposing starting pitcher; asked if left out")
    ap.add_argument("--date", help="YYYY-MM-DD (default today). Only data from before this day is used.")
    ap.add_argument("--exclude", help="comma-separated hitters who are out today")
    ap.add_argument("--play", help='lock hitters at positions, e.g. --play "Cooper Pratt:SS,Joey Ortiz:3B"')
    ap.add_argument("--no-positions", action="store_true", help="ignore fielding/position rules: just the best nine bats")
    ap.add_argument("--no-update", action="store_true", help="do not download new Statcast days before running")
    ap.add_argument("--no-pdf", action="store_true", help="skip the PDF (a text copy is saved instead)")
    ap.add_argument("--txt", action="store_true", help="also save a plain-text copy of the report")
    ap.add_argument("--csv", action="store_true", help="also save the lineup as a CSV")
    args = ap.parse_args()
    date = dt.date.fromisoformat(args.date) if args.date else dt.date.today()
    season = API.season_for(date)

    if not args.no_update:
        DP.ensure_fresh(date)
    tables = DP.load_tables(through=date)
    if not len(tables["pa"]):
        sys.exit("No Statcast data cached yet. Run:  python3 data_pull.py --seasons 2   (needs internet, about 10-15 minutes the first time)")
    model = MatchupModel(tables)
    hh = HH.load_models(date)
    if hh is None:
        print("  (K/Hit/HR/FOut% come from the matchup model. For the gradient-boosted version: python3 hit_hr_model.py --train)")
    try:
        field = FLD.field_runs(date)
        field_ok = bool(field)
    except Exception as e:
        print(f"  (fielding data unavailable: {str(e)[:70]})")
        field, field_ok = {}, False

    session(args, date, model, hh, field, field_ok)


if __name__ == "__main__":
    main()
