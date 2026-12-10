"""Distribution of household-income changes after one large software rise: the jump against its CGM-equivalent normal
stand-in (Richard, 2026-12-10). Text-level check of how far the CGM mapping of ai_cgm_equiv.py reproduces the jump's
distribution of income changes, not only its variance, mean and welfare cost.

Model (exact, no simulation): change in relative log household income from the year before the rise (age 40) to h years
after it, h = 2, 4, 6, 8. Baseline CGM process: normal, variance h*s2p + 2*s2t (permanent shocks over h years plus the
two transitory draws), centred at zero (its own log drift is common to all columns). Jump: with probability p the
household's income is lower by the jump depth L_h (years 1-2, 3-4, 5-6; after six years the lasting part: 0, the
six-year loss, or the ordinary path's six-year loss). CGM stand-in (ai_cgm_equiv.once_map): extra normal with variance
dvp + dvt_h and log mean -(mp + mt_h)/100 - (dvp + dvt_h)/2, so expected income equals the jump's.

PSID data: the same relative household income (ai_review.hh_frame: male heads 25-60, cgm_inc above the floor, log minus
a year-specific age cubic), changes from t to t+2/4/6 in windows from 1990 without a large rise (software/sales rise
below 0.3 pts over t-2..t). Unweighted.

Usage: python3 -I tech_risk/scripts/ai_dist.py  -> tech_risk/output/ai_est_dist.csv (about 3 minutes)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ai_changes as A  # noqa: E402

OUT = os.path.join(HERE, "..", "output")
QS = (50, 25, 10, 5, 1)
CUTS = (30, 50, 75, 100)
HS = (2, 4, 6, 8)


def est_table():
    E = pd.concat([pd.read_csv(os.path.join(OUT, f)) for f in ("ai_est_cgmeq.csv", "ai_est_jump.csv")]).set_index("key")["coef"]
    return E


def model(E, put):
    s2p, s2t, p = E["cgmeq.s2p_full"], E["cgmeq.s2t_full"], E["cgmeq.p"] / 100
    hp = [E[f"jump.hpath.{i}"] / 100 for i in range(3)]
    op = [E[f"jump.opath.{i}"] / 100 for i in range(3)]
    paths = {"rec": hp + [0.0], "last": hp + [hp[2]], "ord": op + [op[2]]}
    put("dist.p", p * 100, 2)
    for h in HS:
        v = h * s2p + 2 * s2t
        s = np.sqrt(v)
        put(f"dist.h{h}.sd", 100 * s, 1)
        cdf_b = lambda t: norm.cdf(t / s)
        for q in QS:
            put(f"dist.h{h}.base.q{q}", 100 * brentq(lambda t: cdf_b(t) - q / 100, -5, 3), 1)
        for c in CUTS:
            put(f"dist.h{h}.base.loss{c}", 100 * cdf_b(-c / 100), 2)
        blk = {2: "12", 4: "34", 6: "56"}.get(h)
        for nm, d in paths.items():
            L = d[{2: 0, 4: 1, 6: 2, 8: 3}[h]]
            dv = E[f"cgmeq.once.{nm}.dvp"] + (E[f"cgmeq.once.{nm}.dvt{blk}"] if blk else 0.0)
            mu = -(E[f"cgmeq.once.{nm}.mp"] + (E[f"cgmeq.once.{nm}.mt{blk}"] if blk else 0.0)) / 100 - dv / 2
            cdf_j = lambda t: (1 - p) * norm.cdf(t / s) + p * norm.cdf((t + L) / s)
            cdf_c = lambda t: norm.cdf((t - mu) / np.sqrt(v + dv))
            for q in QS:
                put(f"dist.h{h}.{nm}.jump.q{q}", 100 * brentq(lambda t: cdf_j(t) - q / 100, -5, 3), 1)
                put(f"dist.h{h}.{nm}.cgm.q{q}", 100 * brentq(lambda t: cdf_c(t) - q / 100, -5, 3), 1)
            for c in CUTS:
                put(f"dist.h{h}.{nm}.jump.loss{c}", 100 * (cdf_j(-c / 100) - cdf_b(-c / 100)), 2)
                put(f"dist.h{h}.{nm}.cgm.loss{c}", 100 * (cdf_c(-c / 100) - cdf_b(-c / 100)), 2)
            # skewness of the whole change under the jump (two-point mixture on top of the normal)
            m1 = -p * L
            m2 = p * (1 - p) * L ** 2
            m3 = p * (1 - p) * (1 - 2 * p) * (-L) ** 3
            put(f"dist.h{h}.{nm}.jump.skew", m3 / (v + m2) ** 1.5, 3)


def data(put):
    import ai_review as R
    W, Gx, H = A.prepare_all(1)
    H, _ = R.hh_frame(H)
    D = H[(H["t"] >= A.SPLIT) & H["dx_sw"].notna() & (H["dx_sw"] < A.BIG)]
    for h, c in [(2, "gh"), (4, "gh4"), (6, "gh6")]:
        g = D[c].dropna().to_numpy(float) * 100
        put(f"dist.h{h}.data.n", len(g), 0)
        put(f"dist.h{h}.data.sd", g.std(), 1)
        med = np.percentile(g, 50)
        put(f"dist.h{h}.data.med", med, 1)
        for q in QS:
            put(f"dist.h{h}.data.q{q}", np.percentile(g, q) - med, 1)
        for cc in CUTS:
            put(f"dist.h{h}.data.loss{cc}", (g - med <= -cc).mean() * 100, 2)


def main():
    put = lambda k, x, d: A.put(k, float(x), k=d)
    model(est_table(), put)
    data(put)
    A.flush("dist")


if __name__ == "__main__":
    main()
