#!/usr/bin/env python3
"""One command for everything.

    python3 optimal_run_all.py

In order, it
  1. downloads any missing recent Statcast days,
  2. (re)trains the hit / home-run / strikeout / field-out models if they are missing or more than a week old,
  3. asks for your team and the opposing pitcher (and anyone who is out),
  4. builds the optimal lineup, batting order and positions, and every hitter's hit %, home-run %, strikeout % and field-out %
     from the pitcher's arsenal, pitch path and bat path and the hitter's history against each pitch type,
  5. writes ONE combined PDF: output/<team>_vs_<pitcher>_<date>.pdf   (add --txt and/or --csv for a text copy or a lineup spreadsheet).

Optional flags:
    --team Yankees --pitcher "Gerrit Cole"   skip the questions
    --date 2026-09-14                        replay a past day using only data from before it
    --exclude "Name1,Name2"                  hitters who are out
    --backtest                               also run the walk-forward test of the models and add it to the PDF (slower)
    --retrain                                refit the models even if they are recent
    --txt  --csv                             also save a plain-text copy / the lineup as a CSV
    --no-update  --no-positions  --no-pdf
"""
import argparse
import datetime as dt
import sys
import textwrap

import numpy as np

import config as C
import data_pull as DP
import fielding as FLD
import hit_hr_model as HH
import lineup as L
from model import MatchupModel

STALE_DAYS = 7


def prepare_models(tables, date, force=False, replay=None):
    """Load the trained probability models, retraining first when they are missing, stale, or would have seen the future."""
    try:
        import sklearn  # noqa: F401
    except ImportError:
        print("  (scikit-learn not installed: using the matchup model's probabilities.  pip install scikit-learn)")
        return None, "matchup model (scikit-learn not installed)"
    blob = HH.load_models(date)
    replay = (date < dt.date.today()) if replay is None else replay                 # a replay of a past day trains in memory only, so the saved current models are untouched
    stale = blob is None or (date - blob["through"]).days > STALE_DAYS
    if force or stale:
        end = date - dt.timedelta(days=1)
        print("  Training the hit / home-run / strikeout / field-out models (a few minutes) ...")
        n, fresh = HH.train_and_save(tables, end, save=not replay)
        if n:
            blob = fresh
            print(f"  Trained on {n} plate appearances through {end}.")
    if blob is None:
        return None, "matchup model (no trained models)"
    return blob, f"gradient-boosted models trained on data through {blob['through'] - dt.timedelta(days=1)}"


OUTCOME_WORD = {0: "strikeout", 1: "walk", 2: "hit by pitch", 3: "single", 4: "double", 5: "triple", 6: "home run", 7: "out in play"}


def risp_txt(r, pid):
    rs = r.get("risp", {}).get(pid)
    return f"{rs['avg']:.3f}".lstrip("0") if rs else "-"


def past_stat(pa, batter_id, pitcher_id):
    """His record against this pitcher in the cached seasons as one short stat, e.g.  5-25 .200 7K  ('-' if he has never faced him)."""
    if pa is None or not len(pa):
        return "-"
    h = pa[(pa["batter"] == batter_id) & (pa["pitcher"] == pitcher_id)]
    if not len(h):
        return "-"
    cls = h["cls"].astype(int)
    hits = int(cls.isin([3, 4, 5, 6]).sum())
    ab = int((~cls.isin([1, 2])).sum())
    avg = f"{hits / ab:.3f}".lstrip("0") if ab else "-"
    return f"{hits}-{ab} {avg} {int((cls == 0).sum())}K"


def probability_table(r, model_note, pa=None):
    """Every hitter on the roster vs this pitcher: strikeout, walk, hit, home run and field-out percentages and the arsenal edge."""
    if not r.get("pitcher"):
        return ""
    lines = ["", "=" * 112,
             f"WHOLE ROSTER: STRIKEOUT / HIT / HOME RUN / FIELD OUT % vs {r['pitcher']['name'].upper()}  (per plate appearance; * = in the optimal lineup above)",
             "=" * 112,
             f"  {'Player':<26} {'B':<2} {'Pos':<3} {'K%':>5} {'BB%':>5} {'Hit%':>5} {'HR%':>5} {'FOut%':>6}   {'wOBA':>5}  {'RISP':>5}  {'vs him':<14} best / worst pitch type for him",
             ]
    in_lineup = {x["h"]["id"] for x in r["lineup"]}
    rows = []
    for h, p in zip(r["hitters"], r["projs"]):
        a = p.get("arsenal")
        note = ""
        if a is not None:
            used = [f for f in range(C.NF) if a["use"][f] >= 0.04]
            if used:
                best = max(used, key=lambda f: a["edge"][f])
                worst = min(used, key=lambda f: a["edge"][f])
                note = f"{C.FAMILY_NAMES[best]} ({100 * a['edge'][best]:+.1f}) / {C.FAMILY_NAMES[worst]} ({100 * a['edge'][worst]:+.1f})"
        rows.append((p["woba"], h, p, note))
    for woba, h, p, note in sorted(rows, key=lambda t: -t[0]):
        star = "*" if h["id"] in in_lineup else " "
        lines.append(f"  {h['name'][:25]:<25}{star} {p['stand'] if h['bats'] != 'S' else 'S':<2} {h['pos']:<3} {100 * p['p_k']:5.1f} {100 * p['probs'][1]:5.1f} "
                     f"{100 * p['p_hit']:5.1f} {100 * p['p_hr']:5.1f} {100 * p['p_out']:6.1f}   {woba:.3f}  {risp_txt(r, h['id']):>5}  {past_stat(pa, h['id'], r['pitcher']['id']):<14} {note}")
    lines += ["", "  * = in the optimal lineup (above).   FOut% = ball in play that ends in an out.   RISP = batting average with runners in scoring position this season.   'vs him' = hits-at-bats, average and strikeouts against this pitcher in the seasons downloaded.",
              "  Best / worst pitch type = the pitch types he hits best / worst, in runs per 100 pitches vs average."]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--team")
    ap.add_argument("--pitcher")
    ap.add_argument("--date", help="YYYY-MM-DD (default today)")
    ap.add_argument("--exclude")
    ap.add_argument("--play", help='lock hitters at positions, e.g. --play "Cooper Pratt:SS,Joey Ortiz:3B"')
    ap.add_argument("--no-positions", action="store_true")
    ap.add_argument("--no-update", action="store_true")
    ap.add_argument("--no-pdf", action="store_true", help="skip the PDF (a text copy is saved instead)")
    ap.add_argument("--txt", action="store_true", help="also save a plain-text copy of the report")
    ap.add_argument("--csv", action="store_true", help="also save the lineup as a CSV")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--backtest", action="store_true", help="add the walk-forward model test to the report")
    args = ap.parse_args()
    date = dt.date.fromisoformat(args.date) if args.date else dt.date.today()

    print("1/4  Data")
    if not args.no_update:
        DP.ensure_fresh(date)
    tables = DP.load_tables(through=date)
    if not len(tables["pa"]):
        sys.exit("No Statcast data cached yet. Run:  python3 data_pull.py --seasons 2   (needs internet, about 10-15 minutes the first time)")
    print("2/4  Models")
    model = MatchupModel(tables)
    hh, model_note = prepare_models(tables, date, args.retrain)
    backtest = ""
    if args.backtest:
        print("     Walk-forward test of the models (this takes a while) ...")
        try:
            backtest = HH.backtest_text(tables, date - dt.timedelta(days=1))
        except SystemExit as e:
            backtest = str(e)
    print("3/4  Fielding")
    try:
        field = FLD.field_runs(date)
        field_ok = bool(field)
    except Exception as e:
        print(f"  (fielding data unavailable: {str(e)[:70]})")
        field, field_ok = {}, False
    print("4/4  Lineup")

    def extra(r):
        return probability_table(r, model_note, tables["pa"])

    def footer(r):
        if not backtest:
            return ""
        return "\n" + "=" * 112 + "\nHOW WELL THE PROBABILITY MODELS DO (walk-forward test)\n" + "=" * 112 + "\n" + backtest

    L.session(args, date, model, hh, field, field_ok, extra, footer)


if __name__ == "__main__":
    main()
