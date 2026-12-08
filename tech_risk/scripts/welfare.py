"""Welfare translation of the shock variances by R&D/sales third: a standard life-cycle consumption-savings model
(Carroll 1997; Gourinchas-Parker 2002; the income side of Cocco-Gomes-Maenhout 2005).

Agent works from 25 to 64 and is retired from 65 to 90 (no mortality risk). Log labor income = f(age) + v + e,
v a random walk with annual innovation variance s2_perm, e iid with variance s2_trans; both shocks lognormal and
mean-one (log mean -s2/2), so the thirds differ only in risk, not in expected income. f(age) is the project's
pooled PSID profile (dataset/age_profiles.csv, 'full' period, all), the same for every third. Retirement income =
0.69 x permanent income at 64 (project default replacement rate, 'all'). CRRA utility, beta = 0.96, R = 1.02, no
borrowing, no initial wealth. Solved by the endogenous grid method on cash-on-hand normalized by permanent income;
lifetime utility at 25 from the value function (Gauss-Hermite quadrature).

Cost of risk = the share of consumption in every period and state that the agent would give up to have the
riskless income path with the same mean: 1 - (V_risk / V_none)^(1 / (1 - gamma)). The difference between two
thirds is the consumption a man would pay to have the other third's risk.

Household-scaled version: individual men's variances include measurement error and leave out the spouse, taxes and
transfers, so their levels overstate what households bear. The project's household process (dataset/
income_process_model.json, baseline 1969-2022, 'all', Carroll-Samwick: permanent 0.0146, transitory 0.0931) is scaled
for each third by that third's variance relative to the mean of the three private thirds (same estimator for the
ratio), so the thirds keep their relative risk at a household level of risk.

Usage: python3 -I tech_risk/scripts/welfare.py -> tech_risk/output/welfare.csv, welfare_household.csv
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "tech_risk", "output")
BETA, R, KAPPA = 0.96, 1.02, 0.69
A0, AR, AD = 25, 65, 90           # start, first retired age, last age
NQ = 9


def profile():
    p = pd.read_csv(os.path.join(ROOT, "dataset", "age_profiles.csv"))
    p = p[(p["period"] == "full") & (p["cut"] == "all") & (p["group"] == "all")].set_index("age")["log_level"]
    return p.loc[A0:AR - 1]


def quad(s2):
    z, w = np.polynomial.hermite_e.hermegauss(NQ)
    w = w / w.sum()
    return np.exp(np.sqrt(s2) * z - s2 / 2), w


def solve(s2p, s2t, gamma, f):
    u = (lambda c: np.log(c)) if gamma == 1 else (lambda c: c ** (1 - gamma) / (1 - gamma))
    G = np.exp(np.diff(f.to_numpy()))                           # growth of the profile, age a -> a+1 (working)
    psi, wp = quad(s2p) if s2p > 0 else (np.ones(1), np.ones(1))
    eps, we = quad(s2t) if s2t > 0 else (np.ones(1), np.ones(1))
    agrid = np.concatenate([[0], np.geomspace(1e-4, 60, 140)])
    T = AD - A0 + 1
    pol, val = [None] * T, [None] * T
    # last period: eat everything
    xg = np.concatenate([[1e-8], np.geomspace(1e-3, 80, 200)])
    pol[-1] = (xg, xg.copy())
    val[-1] = (xg, u(xg))
    for i in range(T - 2, -1, -1):
        age = A0 + i
        xn, cn = pol[i + 1]
        vxn, vn = val[i + 1]
        if age >= AR - 1:      # next period retired: income KAPPA x permanent income at 64, which stays the norm
            sh_g, sh_w, inc, inc_w = np.ones(1), np.ones(1), np.array([KAPPA]), np.ones(1)
        else:
            sh_g, sh_w = G[i] * psi, wp
            inc, inc_w = eps, we
        # next-period cash on hand on grid (a, shocks)
        gg = sh_g[:, None, None]
        xp = agrid[None, :, None] * R / gg + inc[None, None, :]
        cp = np.interp(xp, xn, cn)
        vp = np.interp(xp, vxn, vn)
        W = sh_w[:, None, None] * inc_w[None, None, :]
        emu = (W * gg ** (-gamma) * cp ** (-gamma)).sum(axis=(0, 2))
        ev = (W * gg ** (1 - gamma) * vp).sum(axis=(0, 2))
        c = (BETA * R * emu) ** (-1 / gamma)
        x = agrid + c
        # borrowing constraint: below x[0] eat everything
        xs = np.concatenate([[1e-8], x])
        cs = np.concatenate([[1e-8], c])
        pol[i] = (xs, cs)
        vv = u(c) + BETA * ev
        # below the kink: c = x, a = 0, continuation ev[0]
        xl = np.geomspace(1e-3, x[0], 30)[:-1]
        val[i] = (np.concatenate([xl, x]), np.concatenate([u(xl) + BETA * ev[0], vv]))
    return pol, val, G


def lifetime(s2p, s2t, gamma, f):
    """Expected discounted utility at 25 (in units of exp(f(25))^(1-gamma)): value at cash-on-hand = first income,
    integrated over the first transitory shock."""
    _, val, _ = solve(s2p, s2t, gamma, f)
    xs, vs = val[0]
    eps, we = quad(s2t) if s2t > 0 else (np.ones(1), np.ones(1))
    return (we * np.interp(eps, xs, vs)).sum()


def ce(v_risk, v_none, gamma):
    return 1 - (v_risk / v_none) ** (1 / (1 - gamma))


def main():
    f = profile()
    sm = pd.read_csv(os.path.join(OUT, "shocks_moments.csv"))
    cs = pd.read_csv(os.path.join(OUT, "shocks_cs.csv"))
    sets = []
    for src, D in [("two-year moments", sm[sm["sex"] == "men"]), ("Carroll-Samwick", cs[cs["sex"] == "men"])]:
        for m in ["rdgo", "rd", "ict", "swgo"]:
            for bn in ["low", "mid", "high", "gov"]:
                r = D[(D["measure"] == m) & (D["period"] == "all") & (D["bin"] == bn)].iloc[0]
                sets.append(dict(estimator=src, measure=m, bin=bn, s2_perm=r["s2_perm"], s2_trans=r["s2_trans"]))
    rows = []
    for gamma in [2, 5]:
        v0 = lifetime(0.0, 0.0, gamma, f)
        for s in sets:
            vp = lifetime(s["s2_perm"], 0.0, gamma, f)
            vt = lifetime(0.0, s["s2_trans"], gamma, f)
            vb = lifetime(s["s2_perm"], s["s2_trans"], gamma, f)
            rows.append(dict(**s, gamma=gamma, cost_total=ce(vb, v0, gamma), cost_perm_only=ce(vp, v0, gamma),
                             cost_trans_only=ce(vt, v0, gamma), v=vb))
        print(f"  gamma {gamma}", flush=True)
    out = pd.DataFrame(rows)
    # consumption a man in each third would give up to have the high third's risk instead
    out["pay_for_high"] = np.nan
    for (e, m, g), D in out.groupby(["estimator", "measure", "gamma"]):
        vh = D.loc[D["bin"] == "high", "v"].iloc[0]
        out.loc[D.index, "pay_for_high"] = ce(D["v"], vh, g)
    out.to_csv(os.path.join(OUT, "welfare.csv"), index=False, float_format="%.6g")
    print(out[out["measure"] == "rdgo"].round(4).to_string())
    household(f, sets)


def household(f, sets):
    hh = json.load(open(os.path.join(ROOT, "dataset", "income_process_model.json")))["baseline_1969_2022"]["all"]
    hp, ht = hh["s2_perm"], hh["s2_trans"]
    S = pd.DataFrame(sets)
    priv = S[S["bin"] != "gov"].groupby(["estimator", "measure"])[["s2_perm", "s2_trans"]].mean()
    rows = []
    for gamma in [2, 5]:
        v0 = lifetime(0.0, 0.0, gamma, f)
        vbase = lifetime(hp, ht, gamma, f)
        for _, s in S.iterrows():
            m = priv.loc[(s["estimator"], s["measure"])]
            rp, rt = s["s2_perm"] / m["s2_perm"], s["s2_trans"] / m["s2_trans"]
            p2, t2 = hp * rp, ht * rt
            vb, vt = lifetime(p2, t2, gamma, f), lifetime(0.0, t2, gamma, f)
            rows.append(dict(estimator=s["estimator"], measure=s["measure"], bin=s["bin"], gamma=gamma, ratio_perm=rp,
                             ratio_trans=rt, s2_perm_hh=p2, s2_trans_hh=t2, cost_total=ce(vb, v0, gamma),
                             cost_trans_only=ce(vt, v0, gamma), cost_avg_household=ce(vbase, v0, gamma), v=vb))
        print(f"  household gamma {gamma}", flush=True)
    out = pd.DataFrame(rows)
    out["pay_for_high"] = np.nan
    for (e, m, g), D in out.groupby(["estimator", "measure", "gamma"]):
        vh = D.loc[D["bin"] == "high", "v"].iloc[0]
        out.loc[D.index, "pay_for_high"] = ce(D["v"], vh, g)
    out.to_csv(os.path.join(OUT, "welfare_household.csv"), index=False, float_format="%.6g")
    print(out[out["measure"] == "rdgo"].drop(columns="v").round(4).to_string())


if __name__ == "__main__":
    main()
