# Lineup Optimization

A command-line tool that builds the best baseball lineup against a specific starting pitcher. Type a team and an opposing pitcher; it
projects every hitter's plate-appearance outcomes against that pitcher, adds fielding value, chooses the nine players and the
position each one plays, and finds the batting order that scores the most runs in thousands of simulated games. It also shows
the best lineup against right-handers and left-handers in general.

```
$ python3 lineup.py
Team name (Enter to quit): <team>
Opposing pitcher name (Enter to skip): <pitcher>
Anyone out today? (names, comma-separated, Enter for nobody):
```

Output (console, plus one combined `.pdf` in `output/`; add `--txt` / `--csv` for a plain-text copy or the lineup as a spreadsheet): the lineup with positions, projected wOBA with the effect of
each model component, K/BB/HR rates, bat and fielding runs per 162 games, simulated runs per game, the bench, the pitch-angle
vs bat-angle detail, and platoon tables.

## How it works

**1. Data.** Pitch-level Statcast from Baseball Savant, downloaded one day at a time and reduced on the fly to compact summary
tables (plate-appearance outcomes, pitch-family run values, swing/approach-angle sums, regression sums). A full season is a few
MB. Rosters, handedness and positions come from the MLB Stats API; fielding runs from Savant's Outs Above Average and catcher
framing leaderboards.

**2. Matchup model** (`model.py`). For batter *b* against pitcher *p* it estimates the probability of eight outcomes
(K, BB, HBP, 1B, 2B, 3B, HR, other out):

- recency-weighted rates (exponential decay, 240-day half-life) regressed to the league mean with per-outcome pseudo-counts based
  on published stabilization points (strikeouts stabilize fast, extra-base hits slowly);
- platoon splits shrunk toward the player's overall rate plus the league-wide same-hand/opposite-hand shift;
- the generalized log5 (odds-ratio) method to combine batter, pitcher and league rates;
- **pitch mix:** the batter's run value against each pitch type (four-seam, sinker/cutter, slider/sweeper, curveball, changeup/splitter), weighted by what this pitcher throws versus what
  the batter normally faces;
- **pitch angle vs bat angle:** the pitcher's vertical and horizontal approach angle (computed from release parameters) against the
  batter's bat-tracking attack angle and attack direction. The size of the interaction is learned from league-wide swings with a
  ridge regression on stored sufficient statistics (X'X, X'y), and only the deviation from the league average is applied;
- wOBA adjustments are applied by exponentially tilting the outcome distribution, so the probabilities stay valid for the simulator.

**3. Players and positions** (`positions.py`, `fielding.py`). Each (player, position) pairing is valued in runs per game: batting
runs vs this pitcher + positional adjustment + fielding runs (three seasons, regressed toward zero) − an out-of-position penalty.
A dynamic program over position assignments picks the nine players and their positions together.

**4. Batting order** (`simulate.py`). A vectorized Monte Carlo of nine-inning games with explicit baserunning rules draws every plate
appearance from the hitter's projected outcome probabilities. A pairwise-swap hill climb searches for the best order using
common random numbers, and the result is verified on fresh simulated games; the research-based starting order is kept unless the
search beats it by more than the noise. Expect orders to move scoring by only a few runs a season.

**5. Validation** (`backtest.py`). Walk-forward: the model is rebuilt from only the data before each test day and scored on every
plate appearance that day. It compares seven versions that add one ingredient at a time (league average → batter only → platoon →
log5 → pitch mix → pitch/bat angles) using log loss and wOBA error, with standard errors and a calibration table by predicted-wOBA decile.

**6. Hit and home-run probability model** (`hit_hr_model.py`). The same question framed as supervised learning: for every plate
appearance, did it end in a hit / a home run / a strikeout / a field out? Features are everything known before that day (league platoon rate, batter-only and
pitcher-only rates, the full matchup projection, pitch-mix and angle adjustments, sample sizes, handedness, bat attack angle,
pitcher approach angle), built from a snapshot that never sees the row's own day. Four models are compared walk-forward (refit on a
trailing window, scored only on later days): league average, the analytic matchup model, logistic regression, and gradient-boosted
trees (scikit-learn). Scores are Brier score (main), log loss, ROC AUC, a calibration table and permutation importance. After
`python3 hit_hr_model.py --train`, `lineup.py` shows each hitter's **Hit%**, **HR%**, **K%** and **FOut%** (field out = ball in play that ends in an out) per plate appearance from the boosted
models; without a trained model it shows the matchup model's own probabilities. A model trained on data after the chosen
`--date` is never used for that replay.

**7. Report sections.** Part 1 is everything about the named pitcher: the optimal lineup, his arsenal against each hitter, pitch path vs bat path, a colour grid of each hitter's bat path against each pitch type's path (his attack angle versus the angle that matches the pitch's plane, a labelled rule of thumb), and a whole-roster table of strikeout / walk / hit / home-run / field-out percentages with each hitter's record against him (for example 5-25 .200 7K) and batting average with runners in scoring position. Part 2 is general: the best lineup against any right-hander or left-hander.

**8. One command** (`optimal_run_all.py`). Runs the whole pipeline: refresh Statcast, retrain the probability models if they are more than a
week old, ask for team and pitcher, then write one combined report (PDF, text and CSV) with the lineup, batting order, positions, the
pitcher's arsenal against each hitter, pitch path vs bat path, and every hitter's strikeout / walk / hit / home-run / field-out percentages.

## Setup

```
pip install -r requirements.txt
python3 data_pull.py --seasons 2        # first run: about 10-15 minutes, one request per game day; cached afterwards
python3 optimal_run_all.py              # everything in one go: data, models, questions, one combined PDF
python3 lineup.py                       # lineup only (asks for team and pitcher)
python3 backtest.py --days 60 --step 3  # walk-forward evaluation on the cached data
python3 hit_hr_model.py --backtest      # hit / home-run model: walk-forward Brier score, calibration, importance
python3 hit_hr_model.py --train         # fit the models lineup.py uses for Hit% / HR% (retrain about weekly)
python3 tests/test_pipeline.py          # offline tests on synthetic data with a known truth
python3 tests/test_lineup_flow.py
python3 tests/test_hit_hr.py
python3 tests/test_run_all.py
python3 tests/test_schema.py
python3 tests/test_run_all_prompts.py
```

`lineup.py` also downloads any missing recent days automatically before it runs. Useful flags: `--team`, `--pitcher`, `--date YYYY-MM-DD`
(replay a past day using only earlier data), `--exclude "Name1,Name2"`, `--no-positions` (just the nine best bats), `--no-update`.

## Files

| File | Purpose |
|---|---|
| `optimal_run_all.py` | one command: data, models, questions, one combined PDF |
| `lineup.py` | interactive command-line tool and report |
| `data_pull.py` | Statcast download and daily aggregation, angle calculations |
| `model.py` | batter-vs-pitcher matchup model |
| `positions.py` | position eligibility, values, optimal assignment |
| `fielding.py` | fielding runs from Savant |
| `simulate.py` | lineup simulator and batting-order search |
| `mlbapi.py` | MLB Stats API helpers (teams, players, rosters) |
| `backtest.py` | walk-forward validation of the matchup model |
| `hit_hr_model.py` | hit / home-run / strikeout / field-out probability model: features, models, walk-forward validation |
| `config.py` | every tunable constant |
| `tests/` | synthetic-data generator with planted effects and tests |

## Limitations

- Plate-appearance outcomes are very noisy, so expect small Brier-score gains over the league average; the report shows the real size.
- Projections of past performance, not predictions of results. Small samples are heavily regressed toward the league average.
- Bat-tracking fields (attack angle and direction) exist only from the 2024 season on; without them the angle step is skipped.
- Fielding values treat a qualified season as full-time and use listed positions; the eligibility and out-of-position penalties are simple rules.
- Baserunning, bullpen usage, ballpark and weather are not modeled. The simulator uses fixed advancement probabilities.
- Defensive and platoon evidence in a single game is noisy; use the output as one input to a decision.

Data: Baseball Savant (Statcast) and the MLB Stats API. Respect their terms of use and rate limits.
