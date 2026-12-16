"""Batter-vs-pitcher matchup model.

For one batter against one pitcher it produces a probability for each plate-appearance outcome
(K, BB, HBP, 1B, 2B, 3B, HR, OUT) and the expected wOBA, built from these steps (each step can be switched off, which is
how backtest.py measures what every ingredient is worth):

 1. Batter and pitcher rates, recency-weighted over the cached seasons and regressed to the league mean
    (per-outcome stabilization points in config.py).
 2. Platoon: the rate against this pitcher's hand (batter) / this batter's hand (pitcher), shrunk toward the overall rate
    plus the league-wide platoon shift, so small samples borrow strength instead of overreacting.
 3. Generalised log5 (odds-ratio) combination: p ~ batter * pitcher / league, per outcome, renormalised.
 4. Pitch-mix: how the batter's run value differs by pitch type (four-seam / sinker-cutter / slider-sweeper / curveball /
    changeup-splitter) weighted by what this pitcher throws versus what the batter usually faces.
 5. Pitch angle vs bat angle: the pitcher's vertical and horizontal approach angle against the batter's attack angle and
    direction. The size of the interaction is learned each time from league-wide swings (ridge regression on the cached
    sufficient statistics), and only the deviation from the league average is applied.

Steps 4 and 5 shift expected wOBA; the outcome probabilities are re-tilted (exponentially, along the wOBA weights) to match.
"""
import datetime as dt

import numpy as np
import pandas as pd

import config as C
import data_pull as DP

DEFAULT_WTS = np.array([0.0, 0.69, 0.72, 0.88, 1.25, 1.58, 2.03, 0.0])
K_BAT = np.array(C.K_BAT, float)
K_PIT = np.array(C.K_PIT, float)
SIDE = {"L": 0, "R": 1}


def shrink(counts, prior, K):
    """(count_c + K_c * prior_c) / (N + K_c), renormalised. K can be a scalar or one value per class."""
    n = counts.sum()
    r = (counts + K * prior) / (n + K)
    return r / r.sum()


def tilt_to_woba(p, w, target):
    """Exponentially tilt distribution p along weights w until its mean is `target` (clamped to what is reachable)."""
    cur = float(p @ w)
    lo_t, hi_t = float(w.min()), float(w.max())
    target = min(max(target, cur - 0.25), cur + 0.25)
    target = min(max(target, lo_t + 1e-4), hi_t - 1e-4)
    if abs(target - cur) < 1e-7:
        return p
    c = w - cur
    lo, hi = -30.0, 30.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        q = p * np.exp(mid * c)
        m = float((q / q.sum()) @ w)
        if m < target:
            lo = mid
        else:
            hi = mid
    q = p * np.exp(0.5 * (lo + hi) * c)
    return q / q.sum()


def _groups(df, keys, cols):
    g = df.groupby(keys)[cols].sum()
    return {(k if isinstance(k, tuple) else (k,)): v for k, v in zip(g.index, g.to_numpy())}


class Snapshot:
    """Everything the model knows as of one date (only data from before that date)."""

    def __init__(self, tables, as_of):
        self.as_of = as_of
        ts = pd.Timestamp(as_of)
        hl = C.HALF_LIFE_DAYS

        def weights(t):
            return 0.5 ** ((ts - t["date"]).dt.days.to_numpy(float) / hl)

        pa = tables["pa"]
        pa = pa[pa["date"] < ts] if len(pa) else pa
        self.n_pa = len(pa)
        self.wts = DEFAULT_WTS.copy()
        if len(pa):
            w = weights(pa)
            n = len(pa)
            oh = np.zeros((n, C.NC))
            oh[np.arange(n), pa["cls"].to_numpy(int)] = w
            d = pd.DataFrame(oh, columns=list(range(C.NC)))
            d["b"], d["p"] = pa["batter"].to_numpy(), pa["pitcher"].to_numpy()
            d["s"] = (pa["stand"] == "R").to_numpy(int)
            d["t"] = (pa["p_throws"] == "R").to_numpy(int)
            cols = list(range(C.NC))
            self.bat_all = _groups(d, ["b"], cols)
            self.bat_hand = _groups(d, ["b", "t"], cols)
            self.pit_all = _groups(d, ["p"], cols)
            self.pit_hand = _groups(d, ["p", "s"], cols)
            self.lg_sh = _groups(d, ["s", "t"], cols)
            self.lg_all = d[cols].sum().to_numpy()
            for c in range(C.NC):                                   # league wOBA weights straight from the data
                m = pa.loc[pa["cls"] == c, "woba"]
                if c not in (0, C.OUT_CLASS) and len(m) > 30:
                    self.wts[c] = float(m.mean())
        else:
            self.bat_all = self.bat_hand = self.pit_all = self.pit_hand = self.lg_sh = {}
            self.lg_all = np.ones(C.NC)
        self.lg_rate = self.lg_all / self.lg_all.sum()
        self.lg_woba = float(self.lg_rate @ self.wts)

        # ---- pitch families
        pf = tables["pf"]
        pf = pf[pf["date"] < ts] if len(pf) else pf
        self.pf_bat, self.pf_pit, self.pf_lg = {}, {}, {}
        if len(pf):
            w = weights(pf)
            d = pd.DataFrame({"b": pf["batter"].to_numpy(), "p": pf["pitcher"].to_numpy(), "s": (pf["stand"] == "R").to_numpy(int),
                              "t": (pf["p_throws"] == "R").to_numpy(int), "f": pf["fam"].to_numpy(int),
                              "n": pf["n"].to_numpy(float) * w, "rv": pf["rv"].to_numpy(float) * w})
            self.pf_bat = _groups(d, ["b", "t", "f"], ["n", "rv"])
            self.pf_pit = _groups(d, ["p", "s", "f"], ["n"])
            self.pf_lg = _groups(d, ["s", "t", "f"], ["n", "rv"])

        # ---- angles
        self.beta = [None] * C.NF
        self.bat_ang, self.pit_ang, self.lg_pit_ang = {}, {}, {}
        self.lg_A = self.lg_D = 0.0
        ba, pit, rd = tables["bat_ang"], tables["pit_ang"], tables["ridge"]
        if len(ba) and len(pit) and len(rd):
            ba, pit, rd = ba[ba["date"] < ts], pit[pit["date"] < ts], rd[rd["date"] < ts]
        if len(ba) and len(pit) and len(rd):
            w = weights(ba)
            d = pd.DataFrame({"b": ba["batter"].to_numpy(), "n": ba["n"].to_numpy(float) * w, "sA": ba["sA"].to_numpy(float) * w,
                              "sD": ba["sD"].to_numpy(float) * w})
            self.bat_ang = _groups(d, ["b"], ["n", "sA", "sD"])
            tot = d[["n", "sA", "sD"]].sum()
            if tot["n"] > 0:
                self.lg_A, self.lg_D = float(tot["sA"] / tot["n"]), float(tot["sD"] / tot["n"])
            w = weights(pit)
            d = pd.DataFrame({"p": pit["pitcher"].to_numpy(), "s": (pit["stand"] == "R").to_numpy(int), "t": (pit["p_throws"] == "R").to_numpy(int),
                              "f": pit["fam"].to_numpy(int), "n": pit["n"].to_numpy(float) * w, "sV": pit["sV"].to_numpy(float) * w,
                              "sH": pit["sH"].to_numpy(float) * w})
            self.pit_ang = _groups(d, ["p", "s", "f"], ["n", "sV", "sH"])
            self.lg_pit_ang = _groups(d, ["s", "t", "f"], ["n", "sV", "sH"])
            # learn the angle interaction: weighted ridge regression of swing run value on the angle features
            w = weights(rd)
            for f in range(C.NF):
                m = (rd["fam"] == f).to_numpy()
                if not m.any() or rd.loc[m, "n"].sum() < C.ANG_MIN_SWINGS:
                    continue
                ww = w[m]
                XtX = np.zeros((DP.KF, DP.KF))
                Xty = np.zeros(DP.KF)
                sub = rd[m]
                for k, (i, j) in enumerate(DP.TRIU):
                    v = float((sub[f"xtx_{i}_{j}"].to_numpy() * ww).sum())
                    XtX[i, j] = XtX[j, i] = v
                for k, nm in enumerate(DP.FEATURES):
                    Xty[k] = float((sub["xty_" + nm].to_numpy() * ww).sum())
                lam = np.eye(DP.KF) * C.ANG_RIDGE
                lam[0, 0] = 0.0
                try:
                    self.beta[f] = np.linalg.solve(XtX + lam, Xty)
                except np.linalg.LinAlgError:
                    self.beta[f] = None

    # ---------------------------------------------------------------- pieces
    def _rates(self, b, p, stand, throws, platoon, use_pitcher):
        s_i, t_i = SIDE[stand], SIDE[throws]
        zero = np.zeros(C.NC)
        lg_sh = self.lg_sh.get((s_i, t_i))
        lg_sh = self.lg_rate if lg_sh is None or lg_sh.sum() < 50 else lg_sh / lg_sh.sum()
        ref = lg_sh if platoon else self.lg_rate
        ba = self.bat_all.get((b,), zero)
        rb_all = shrink(ba, self.lg_rate, K_BAT)
        n_hand = 0.0
        if platoon:
            prior = rb_all * lg_sh / self.lg_rate
            prior /= prior.sum()
            ch = self.bat_hand.get((b, t_i), zero)
            n_hand = float(ch.sum())
            rb = (ch + C.K_PLAT_BAT * prior) / (n_hand + C.K_PLAT_BAT)
            rb /= rb.sum()
        else:
            rb = rb_all
        n_pit = 0.0
        if use_pitcher and p is not None:
            pa_ = self.pit_all.get((p,), zero)
            rp_all = shrink(pa_, self.lg_rate, K_PIT)
            if platoon:
                prior = rp_all * lg_sh / self.lg_rate
                prior /= prior.sum()
                cp = self.pit_hand.get((p, s_i), zero)
                n_pit = float(cp.sum())
                rp = (cp + C.K_PLAT_PIT * prior) / (n_pit + C.K_PLAT_PIT)
                rp /= rp.sum()
            else:
                rp = rp_all
                n_pit = float(pa_.sum())
        else:
            rp = ref
        probs = rb * rp / ref
        probs /= probs.sum()
        return probs, float(ba.sum()), n_hand, n_pit

    def _lg_fam(self, stand, throws):
        s_i, t_i = SIDE[stand], SIDE[throws]
        n = np.array([self.pf_lg.get((s_i, t_i, f), np.array([0.0, 0.0]))[0] for f in range(C.NF)])
        s = np.array([self.pf_lg.get((s_i, t_i, f), np.array([0.0, 0.0]))[1] for f in range(C.NF)])
        return n, s

    def pitcher_mix(self, p, stand, throws):
        n_lg, _ = self._lg_fam(stand, throws)
        lg_mix = n_lg / n_lg.sum() if n_lg.sum() > 0 else np.ones(C.NF) / C.NF
        npf = np.array([self.pf_pit.get((p, SIDE[stand], f), np.array([0.0]))[0] for f in range(C.NF)])
        return (npf + C.K_MIX_PIT * lg_mix) / (npf.sum() + C.K_MIX_PIT), lg_mix

    def usage(self, p):
        """Share of this pitcher's pitches in each pitch group (recent seasons weighted more): overall, to right-handed hitters, to
        left-handed hitters, plus the pitch count behind it. None if there is no pitch data for him."""
        cnt = np.array([[self.pf_pit.get((p, s, f), np.array([0.0]))[0] for f in range(C.NF)] for s in (0, 1)])   # rows: L hitters, R hitters
        if cnt.sum() <= 0:
            return None
        norm = lambda v: v / v.sum() if v.sum() > 0 else np.full(C.NF, np.nan)
        return {"all": norm(cnt.sum(0)), "R": norm(cnt[1]), "L": norm(cnt[0]), "n": float(cnt.sum()), "n_R": float(cnt[1].sum()), "n_L": float(cnt[0].sum())}

    def arsenal(self, b, p, stand, throws):
        """The pitcher's arsenal against this hitter: usage of each pitch group (shrunk to the league mix), the hitter's run value per
        pitch against each group (shrunk), the league's, and how many pitches of each group the hitter has seen. None if no pitch data."""
        if not self.pf_lg:
            return None
        n_lg, s_lg = self._lg_fam(stand, throws)
        if n_lg.sum() <= 0:
            return None
        n_lg = np.maximum(n_lg, 1.0)                 # a pitch group nobody has thrown to this matchup yet: neutral instead of failing
        lg_rv_f = s_lg / n_lg
        lg_rv_all = s_lg.sum() / n_lg.sum()
        t_i = SIDE[throws]
        nb = np.array([self.pf_bat.get((b, t_i, f), np.array([0.0, 0.0]))[0] for f in range(C.NF)])
        sb = np.array([self.pf_bat.get((b, t_i, f), np.array([0.0, 0.0]))[1] for f in range(C.NF)])
        Rb = (sb.sum() + C.K_RV_ALL * lg_rv_all) / (nb.sum() + C.K_RV_ALL)
        prior_f = Rb + (lg_rv_f - lg_rv_all)
        rv_bf = (sb + C.K_PF * prior_f) / (nb + C.K_PF)
        mb = (nb + C.K_MIX_BAT * (n_lg / n_lg.sum())) / (nb.sum() + C.K_MIX_BAT)
        mp, _ = self.pitcher_mix(p, stand, throws)
        return {"use": mp, "batter_mix": mb, "rv": rv_bf, "lg_rv": lg_rv_f, "edge": rv_bf - lg_rv_f, "n": nb}

    def _mix_delta(self, b, p, stand, throws):
        a = self.arsenal(b, p, stand, throws)
        if a is None:
            return 0.0
        d_rv = float(((a["use"] - a["batter_mix"]) * a["rv"]).sum())
        return d_rv * C.PITCHES_PER_PA * C.WOBA_SCALE

    def _angle_delta(self, b, p, stand, throws):
        """returns (delta wOBA, info dict)"""
        info = {"A": None, "D": None, "V": [None] * C.NF, "dV": [None] * C.NF, "dH": [None] * C.NF}
        if not self.bat_ang or all(x is None for x in self.beta):
            return 0.0, info
        s_i, t_i = SIDE[stand], SIDE[throws]
        nb, sA, sD = self.bat_ang.get((b,), np.zeros(3))
        A_b = (sA + C.K_ANG_BAT * self.lg_A) / (nb + C.K_ANG_BAT)
        D_b = (sD + C.K_ANG_BAT * self.lg_D) / (nb + C.K_ANG_BAT)
        info["A"], info["D"] = float(A_b), float(D_b)
        mp, _ = self.pitcher_mix(p, stand, throws)
        tot = 0.0
        for f in range(C.NF):
            beta = self.beta[f]
            lg = self.lg_pit_ang.get((s_i, t_i, f))
            if beta is None or lg is None or lg[0] <= 0:
                continue
            V_lg, H_lg = lg[1] / lg[0], lg[2] / lg[0]
            npf, sV, sH = self.pit_ang.get((p, s_i, f), np.zeros(3))
            V_p = (sV + C.K_ANG_PIT * V_lg) / (npf + C.K_ANG_PIT)
            H_p = (sH + C.K_ANG_PIT * H_lg) / (npf + C.K_ANG_PIT)
            info["V"][f], info["dV"][f], info["dH"][f] = float(V_p), float(V_p - V_lg), float(H_p - H_lg)
            dA, dD = (A_b - self.lg_A) / 10.0, (D_b - self.lg_D) / 10.0
            dV, dH = (V_p - V_lg) / 2.0, (H_p - H_lg) / 2.0
            tot += mp[f] * (beta[DP.IDX_AV] * dA * dV + beta[DP.IDX_DH] * dD * dH)
        return float(tot * C.PITCHES_PER_PA * C.SWING_RATE * C.WOBA_SCALE), info

    def bat_angle_targets(self, p, stand, throws):
        """For each pitch group this pitcher throws: his average vertical approach angle and the bat attack angle that the league-wide
        swing regression says works best against a pitch coming in at that angle (the peak of run value in attack angle, holding the rest
        fixed). Entries are None when there is no data or the fitted curve has no peak. `gain` is the estimated run value per 100 swings
        at the best angle compared with the league-average attack angle."""
        s_i, t_i = SIDE[stand], SIDE[throws]
        n_all = sum(v[0] for v in self.lg_pit_ang.values())
        V_all = (sum(v[1] for v in self.lg_pit_ang.values()) / n_all) if n_all > 0 else None
        out = []
        for f in range(C.NF):
            beta, lg = self.beta[f], self.lg_pit_ang.get((s_i, t_i, f))
            if lg is None or lg[0] <= 0 or not self.bat_ang or V_all is None:
                out.append(None)
                continue
            V_lg = lg[1] / lg[0]
            npf, sV, _ = self.pit_ang.get((p, s_i, f), np.zeros(3))
            V_p = (sV + C.K_ANG_PIT * V_lg) / (npf + C.K_ANG_PIT)
            # rule of thumb (not learned): the bat should travel along the pitch's plane, so a pitch that drops more steeply than the league
            # norm calls for a proportionally steeper (more upward) attack angle than the league-average one
            A_plane = float(self.lg_A + (V_all - V_p))
            ent = {"V": float(V_p), "A_star": None, "gain": None, "A_plane": A_plane}
            if beta is not None:
                v = (V_p + 5.0) / 2.0
                bA, bAA, bAV = beta[DP.FEATURES.index("A")], beta[DP.FEATURES.index("A2")], beta[DP.FEATURES.index("AV")]
                if bAA < -1e-6:
                    a_star = -(bA + bAV * v) / (2.0 * bAA)
                    A_star = float(10.0 + 10.0 * a_star)
                    if C.ANG_BEST_MIN <= A_star <= C.ANG_BEST_MAX:      # outside a realistic swing the fitted peak is noise
                        a_s, a_l = (A_star - 10.0) / 10.0, (self.lg_A - 10.0) / 10.0
                        g = lambda a: bA * a + bAA * a * a + bAV * a * v
                        ent["A_star"], ent["gain"] = A_star, float(100.0 * (g(a_s) - g(a_l)))
            out.append(ent)
        return out

    # ---------------------------------------------------------------- public
    def project(self, batter, bats, pitcher, throws, platoon=True, use_pitcher=True, mix=True, angle=True, detail=False):
        """Outcome probabilities and expected wOBA for `batter` (bats 'L'/'R'/'S') against `pitcher` (id or None = a league-average
        pitcher with that throwing hand)."""
        stand = ("L" if throws == "R" else "R") if bats == "S" else bats
        if stand not in SIDE:
            stand = "R"
        probs, n_all, n_hand, n_pit = self._rates(batter, pitcher, stand, throws, platoon, use_pitcher)
        base = float(probs @ self.wts)
        d_mix = d_ang = 0.0
        info = {"A": None, "D": None, "V": [None] * C.NF, "dV": [None] * C.NF, "dH": [None] * C.NF}
        arsenal = None
        if pitcher is not None and use_pitcher:
            if detail:
                arsenal = self.arsenal(batter, pitcher, stand, throws)
            if mix:
                d_mix = C.ALPHA_MIX * self._mix_delta(batter, pitcher, stand, throws)
            if angle:
                d_ang, info = self._angle_delta(batter, pitcher, stand, throws)
                d_ang *= C.ALPHA_ANGLE
        target = base + d_mix + d_ang
        probs2 = tilt_to_woba(probs, self.wts, target) if abs(target - base) > 1e-7 else probs
        return {"probs": probs2, "woba": float(probs2 @ self.wts), "base": base, "d_mix": d_mix, "d_angle": d_ang,
                "stand": stand, "n_all": n_all, "n_hand": n_hand, "n_pit": n_pit, "angle_info": info, "arsenal": arsenal}


class MatchupModel:
    def __init__(self, tables):
        self.tables = tables
        self._cache = {}

    def snapshot(self, as_of):
        if as_of not in self._cache:
            self._cache = {as_of: Snapshot(self.tables, as_of)}      # keep one snapshot at a time (memory)
        return self._cache[as_of]
