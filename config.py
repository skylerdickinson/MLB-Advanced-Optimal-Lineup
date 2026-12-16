"""Settings for the lineup optimizer. Every number that shapes the model lives here so it is easy to see and tune.

Plate-appearance outcome classes (order matters, arrays are indexed by it):
    K, BB, HBP, 1B, 2B, 3B, HR, OUT   (OUT = every other batted-ball or productive out)
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")           # Savant day files, API responses, fielding tables
OUTDIR = os.path.join(HERE, "output")

CLASSES = ["K", "BB", "HBP", "1B", "2B", "3B", "HR", "OUT"]
NC = len(CLASSES)
EVENT_TO_CLASS = {
    "strikeout": 0, "strikeout_double_play": 0,
    "walk": 1,
    "hit_by_pitch": 2,
    "single": 3, "double": 4, "triple": 5, "home_run": 6,
}
OUT_CLASS = 7
DROP_EVENTS = {"catcher_interf", "intent_walk"}      # not real plate-appearance outcomes for projection purposes

# ---- recency: every past observation is down-weighted by 0.5 ** (days_ago / HALF_LIFE_DAYS)
HALF_LIFE_DAYS = 240.0

# ---- regression to the mean. Pseudo-PA added from the league rate (roughly the published stabilization points,
#      i.e. how many PA a rate needs before it is about half signal). Order = CLASSES.
K_BAT = [60, 120, 240, 290, 1200, 1600, 170, 200]          # batters, plate appearances
K_PIT = [70, 170, 640, 670, 1450, 1450, 1320, 400]         # pitchers, batters faced
K_PLAT_BAT = 700.0       # platoon split: pseudo-PA pulling a batter's vs-hand rate toward his overall rate (+ league platoon shift)
K_PLAT_PIT = 900.0

# ---- pitch-mix matchup (how this batter does against the pitch types this pitcher actually throws)
FAMILY = {  # Savant pitch_type -> pitch group (the arsenal is modelled by these five groups)
    "FF": 0, "FA": 0,                       # four-seam fastball
    "SI": 1, "FC": 1,                       # sinker, cutter
    "SL": 2, "ST": 2, "SV": 2,              # slider, sweeper, slurve
    "CU": 3, "KC": 3, "CS": 3,              # curveball, knuckle-curve
    "CH": 4, "FS": 4, "FO": 4, "SC": 4,     # changeup, splitter, forkball, screwball
}
FAMILY_NAMES = ["four-seam", "sinker/cutter", "slider/sweeper", "curveball", "changeup/split"]
NF = len(FAMILY_NAMES)
SCHEMA = "fam5-1"        # version of the cached day files; bump it whenever the pitch groups or table layout change (old cache is archived, not deleted)
K_PF = 250.0             # pitches pulling a batter's run value vs a family toward his overall number
K_MIX_BAT = 400.0        # pitches pulling the mix of pitches a batter has faced toward the league mix
K_MIX_PIT = 300.0        # pitches pulling a pitcher's mix toward the league mix
K_RV_ALL = 600.0
ALPHA_MIX = 0.5          # how much of the pitch-mix effect to trust (backtest.py reports the ablation)
PITCHES_PER_PA = 3.9
WOBA_SCALE = 1.2         # runs per PA = (wOBA - league wOBA) / WOBA_SCALE

# ---- pitch angle vs bat angle (Statcast bat tracking, 2024+)
# swing-level regression of run value on: bat attack angle (A), pitch vertical approach angle (V), their product, controls.
# Only the A x V (and attack direction x horizontal approach) interaction is used, as a deviation from the league average,
# so average hitters and average pitchers get zero adjustment.
ANG_MIN_SWINGS = 3000     # fit needs at least this many tracked swings in the window, otherwise the angle step is skipped
ANG_RIDGE = 5.0
K_ANG_BAT = 150.0         # swings pulling a batter's average attack angle toward the league average
K_ANG_PIT = 100.0         # pitches pulling a pitcher's average approach angle toward the league average
SWING_RATE = 0.47
HEAT_DARK, HEAT_LIGHT = 3.0, 6.0   # bat-angle heat map: within this many degrees of the best angle = dark green / light green; further = yellow
ALPHA_ANGLE = 1.0

# ---- fielding / positions (runs per 162 games; FanGraphs-style positional adjustments)
POS_ADJ = {"C": 12.5, "1B": -12.5, "2B": 2.5, "3B": 2.5, "SS": 7.5, "LF": -7.5, "CF": 2.5, "RF": -7.5, "DH": -17.5}
SLOTS = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH"]
OOP_BASE = 5.0            # runs per 162 lost when a player plays a position other than his natural one
OOP_ANY = 25.0            # extra cost for a pairing that is not on the eligibility list (keeps the assignment always solvable)
FIELD_RELIABILITY_K = 0.45  # fielding runs: shrink = W / (W + K), W = seasons of data (recent seasons weighted 1, .5, .25)
PA_PER_GAME = 4.3

# ---- hit / home-run probability model (hit_hr_model.py)
HH_TRAIN_DAYS = 120       # trailing window the classifiers are fit on
HH_RETRAIN_EVERY = 7      # walk-forward: refit every N test days
HH_SNAP_STEP = 3          # rebuild the matchup snapshot (feature source) every N days

# ---- baserunning rules used by the lineup simulator
P_SAC_FLY = 0.30          # runner on 3rd scores on an out in play with < 2 outs
P_GIDP = 0.10             # double play on an out in play with a runner on 1st and < 2 outs
P_SCORE_2B_ON_1B = 0.60   # runner on 2nd scores on a single
P_FIRST_TO_SECOND_ON_1B = 0.72
P_SCORE_1B_ON_2B = 0.45   # runner on 1st scores on a double

HEADERS = {"User-Agent": "Mozilla/5.0 (lineup-optimizer research project)"}
SEASON_START_MD, SEASON_END_MD = (3, 15), (11, 5)   # days outside this window are skipped when pulling Statcast

# a best attack angle is only reported when the fitted peak lands in a realistic swing range (degrees)
ANG_BEST_MIN, ANG_BEST_MAX = 0.0, 25.0

# ---- position flexibility: (listed positions, slots they can all play, cost in runs per 162 games when moved between those slots)
#      utility infielders cover 2B / 3B / SS and outfielders cover LF / CF / RF (injuries, rest days). Raise a cost (e.g. 2.5) to be more cautious.
FLEX_GROUPS = [
    ({"SS", "3B"}, ("2B", "3B", "SS"), 0.0),
    ({"LF", "CF", "RF", "OF"}, ("LF", "CF", "RF"), 0.0),
]

# arsenal table colours (hitter's run value per 100 pitches vs league average against a pitch type)
ARS_GREEN, ARS_RED = 0.5, -0.5
