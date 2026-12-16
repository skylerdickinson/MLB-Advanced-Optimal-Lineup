"""Batting-order optimiser: play thousands of simulated 9-inning games for a given order, then search for the best order.

Every plate appearance is drawn from the batter's own projected outcome probabilities (K, BB, HBP, 1B, 2B, 3B, HR, OUT) with
simple, fixed baserunning rules (config.py). Random numbers are reused across orders (common random numbers), so differences
between two orders are measured far more precisely than the raw run totals.
Be realistic: batting order moves expected runs by about 0.02-0.07 runs per game (roughly 3-10 runs a season). The big
value is picking the right nine players; the order is a smaller refinement.
"""
import itertools

import numpy as np

import config as C

MAXPA = 80


def make_draws(n, seed):
    rng = np.random.default_rng(seed)
    return rng.random((n, MAXPA, 3))


def simulate(P, draws, innings=9):
    """P: 9 x 8 outcome probabilities in batting order. Returns the runs scored in each simulated game (length n)."""
    n = draws.shape[0]
    cdf = np.cumsum(P, axis=1)
    cdf[:, -1] = 1.0
    slot = np.zeros(n, int)
    runs = np.zeros(n, int)
    pa_i = np.zeros(n, int)
    ar = np.arange(n)
    for _ in range(innings):
        outs = np.zeros(n, int)
        bases = np.zeros(n, int)
        while True:
            act = np.nonzero(outs < 3)[0]
            if act.size == 0:
                break
            k = np.minimum(pa_i[act], MAXPA - 1)
            u = draws[act, k]                                   # (m, 3)
            res = (u[:, 0][:, None] > cdf[slot[act]]).sum(1)
            res = np.minimum(res, 7)
            o, b = outs[act], bases[act]
            b1, b2, b3 = b & 1, (b >> 1) & 1, (b >> 2) & 1
            r = np.zeros(act.size, int)
            nb1, nb2, nb3 = b1.copy(), b2.copy(), b3.copy()
            no = o.copy()
            u2, u3 = u[:, 1], u[:, 2]

            m = res == 0                                         # strikeout
            no[m] += 1
            m = res == 7                                         # out in play
            gidp = m & (o < 2) & (b1 == 1) & (u3 < C.P_GIDP)
            sac = m & (o < 2) & (b3 == 1) & (u2 < C.P_SAC_FLY) & ~gidp
            no[m] += 1
            no[gidp] += 1
            nb1[gidp] = 0
            r[sac] += 1
            nb3[sac] = 0
            m = (res == 1) | (res == 2)                          # walk / hit by pitch (forced advances)
            r[m] += (b1 & b2 & b3)[m]
            nb3[m] = (b3 | (b1 & b2))[m]
            nb2[m] = (b2 | b1)[m]
            nb1[m] = 1
            m = res == 3                                         # single
            s2 = b2 & (u2 < C.P_SCORE_2B_ON_1B)
            r2_to3 = b2 & (1 - s2)
            r1_to3 = b1 & (u3 >= C.P_FIRST_TO_SECOND_ON_1B) & (1 - r2_to3)
            r1_to2 = b1 & (1 - r1_to3)
            r[m] += (b3 + s2)[m]
            nb3[m] = (r2_to3 | r1_to3)[m]
            nb2[m] = r1_to2[m]
            nb1[m] = 1
            m = res == 4                                         # double
            s1 = b1 & (u2 < C.P_SCORE_1B_ON_2B)
            r[m] += (b3 + b2 + s1)[m]
            nb3[m] = (b1 & (1 - s1))[m]
            nb2[m] = 1
            nb1[m] = 0
            m = res == 5                                         # triple
            r[m] += (b1 + b2 + b3)[m]
            nb1[m], nb2[m], nb3[m] = 0, 0, 1
            m = res == 6                                         # home run
            r[m] += (b1 + b2 + b3 + 1)[m]
            nb1[m], nb2[m], nb3[m] = 0, 0, 0

            ended = no >= 3                                      # no run counts on the play that makes the 3rd out
            runs[act] += np.where(ended, 0, r)
            outs[act] = np.minimum(no, 3)
            bases[act] = nb1 | (nb2 << 1) | (nb3 << 2)
            slot[act] = (slot[act] + 1) % 9
            pa_i[act] += 1
    return runs


def mean_runs(P, draws):
    r = simulate(P, draws)
    return float(r.mean()), float(r.std() / np.sqrt(len(r)))


def book_order(woba):
    """A sensible starting point from published lineup research: the 2nd-best hitter leads off, the best bats bat 1st-4th
    (with the 3rd and 5th slots getting the next best), weakest last."""
    r = list(np.argsort(-np.asarray(woba)))               # ranks, best first
    if len(r) < 9:
        return r
    return [r[1], r[0], r[3], r[2], r[4], r[5], r[6], r[7], r[8]]


def optimize_order(P, names=None, n_search=8000, n_final=40000, seed=11, rounds=6):
    """Best batting order by pairwise-swap hill climbing from the research-based starting order.
    The search order is only kept if it beats the starting order on a fresh set of simulated games by more than the noise;
    otherwise the starting order is returned (many orders are genuinely tied).
    P: 9 x 8 probabilities (any order). Returns dict with order (indices into P), expected runs and comparisons."""
    wts = np.array([0.0, 0.69, 0.72, 0.88, 1.25, 1.58, 2.03, 0.0])
    woba = P @ wts
    start = book_order(woba)
    draws = make_draws(n_search, seed)

    def val(order):
        return mean_runs(P[list(order)], draws)[0]

    best, best_v = list(start), val(start)
    for _ in range(rounds):
        cand = None
        for i, j in itertools.combinations(range(9), 2):
            o = best.copy()
            o[i], o[j] = o[j], o[i]
            v = val(o)
            if v > best_v + 1e-4 and (cand is None or v > cand[0]):
                cand = (v, o)
        if cand is None:
            break
        best_v, best = cand
    fin = make_draws(n_final, seed + 1)                      # fresh draws, so the verdict is not tuned to the search sample
    diff = simulate(P[best], fin) - simulate(P[start], fin)
    gain, gse = float(diff.mean()), float(diff.std() / np.sqrt(len(diff)))
    chosen = best if (best != list(start) and gain > gse) else list(start)
    m_ch, se_ch = mean_runs(P[chosen], fin)
    m_desc, _ = mean_runs(P[list(np.argsort(-woba))], fin)
    m_worst, _ = mean_runs(P[list(np.argsort(woba))], fin)
    return dict(order=[int(i) for i in chosen], runs=m_ch, se=se_ch, runs_baseline=m_desc, runs_worst=m_worst,
                gain_vs_baseline=m_ch - m_desc, gain_se=gse, searched=(chosen != list(start)))


def lineup_runs(P_ordered, n=30000, seed=21):
    return mean_runs(P_ordered, make_draws(n, seed))
