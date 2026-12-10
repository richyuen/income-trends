"""Welfare translation of the shock variances by technology-intensity third: a standard life-cycle consumption-savings
model (Carroll 1997; Gourinchas-Parker 2002; the income side of Cocco-Gomes-Maenhout 2005).

Agent works from 25 to 64 and is retired from 65 to 90 (no mortality risk). Log labor income = f(age) + v + e,
v a random walk with annual innovation variance s2_perm, e iid with variance s2_trans; both shocks lognormal and
mean-one (log mean -s2/2), so the thirds differ only in risk, not in expected income. f(age) is the project's
pooled PSID profile (dataset/age_profiles.csv, 'full' period, all), the same for every third. Retirement income =
0.69 x permanent income at 64 (project default replacement rate, 'all'). CRRA utility, beta = 0.96, R = 1.02, no
borrowing, no initial wealth.

Solver (2026-12-10, review of the tech risk report): the AI report's endogenous-grid solver (ai_jump.egm_state) with
the stock share fixed at zero, so this is the same riskless consumption-savings model as before. It interpolates the
value function in consumption-equivalent (transformed) units, ((1 - gamma) V)^(1 / (1 - gamma)), which is close to
linear in cash on hand. The earlier version interpolated the raw CRRA value c^(1-gamma)/(1-gamma) on a short grid,
which is extremely steep near zero cash; at risk aversion 5 with individual-level variances that made the welfare
costs depend on the grid (published 88% for the low R&D third, about 60% on a finer grid). grid_check() reruns the
headline cells on several cash/asset grids and quadrature sizes (output/welfare_grid.csv).

Cost of risk = the share of consumption in every period and state that the agent would give up to have the
riskless income path with the same mean: 1 - (V_risk / V_none)^(1 / (1 - gamma)). The difference between two
thirds is the consumption a man would pay to have the other third's risk.

Household-scaled version: individual men's variances include measurement error and leave out the spouse, taxes and
transfers, so their levels overstate what households bear. The project's household process (dataset/
income_process_model.json, baseline 1969-2022, 'all', Carroll-Samwick: permanent 0.0146, transitory 0.0931) is scaled
for each third by that third's variance relative to the mean of the three private thirds (same estimator for the
ratio), so the thirds keep their relative risk at a household level of risk. A third set of ratios comes from household
income itself (level_review.py, output/level_hh_variances.csv: two-year moments of male heads' household income by the man's
origin third), estimator 'household two-year moments'.

Usage: python3 -I tech_risk/scripts/welfare.py [--grid]  -> tech_risk/output/welfare.csv, welfare_household.csv
       (--grid also writes welfare_grid.csv)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ai_jump as J  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "tech_risk", "output")
BETA, R, KAPPA = J.BETA, J.RF, J.KAPPA           # 0.96, 1.02, 0.69: the same parameters as before
A0, AR, AD = J.A0, J.AR, J.AD
# default numerical settings, chosen from grid_check(): costs move by < 0.05 pp between this and the finest grid tried
GRID = dict(nx=300, xmin=1e-4, xmax=200.0, nq=9)


def set_grid(nx, xmin, xmax, nq):
    """Cash-on-hand grid XG and end-of-period asset grid AG (both normalised by permanent income) for the shared
    solver; nq Gauss-Hermite nodes for each income shock."""
    J.XG = np.concatenate([[min(1e-6, xmin / 10)], np.geomspace(xmin, xmax, nx)])
    J.AG = np.concatenate([[0.0], np.geomspace(xmin, xmax, nx - 10)])
    J.ALPHAS = np.array([0.0])                    # riskless saving only
    return nq


def profile():
    return J.profile()


def lifetime(s2p, s2t, gamma, f=None, nq=None, policies=False):
    """Expected discounted utility at 25 (in units of exp(f(25))^(1-gamma)), integrated over the first transitory
    shock, from the endogenous-grid solver with the stock share fixed at zero."""
    nq = GRID["nq"] if nq is None else nq
    f = J.profile() if f is None else np.asarray(f)
    G = np.exp(np.diff(f))
    zp, wp = J.nodes(nq)
    zt, wt = J.nodes(nq)
    psi = np.exp(np.sqrt(s2p) * zp - s2p / 2) if s2p > 0 else np.ones(1)
    wp = wp if s2p > 0 else np.ones(1)
    eps = np.exp(np.sqrt(s2t) * zt - s2t / 2) if s2t > 0 else np.ones(1)
    wt = wt if s2t > 0 else np.ones(1)
    zr, wr = np.zeros(1), np.ones(1)
    Rp = np.full((1, 1), R)
    T = AD - A0 + 1
    C, W = J.XG.copy()[None, :], J.XG.copy()[None, :]           # last age: eat everything; transformed value = c
    pol = [None] * T
    pol[-1] = C[0]
    for i in range(T - 2, -1, -1):
        age = A0 + i
        if age + 1 >= AR:
            trans = [(1.0, 0, np.ones(1), np.ones(1), np.array([KAPPA]), np.ones(1))]
        else:
            trans = [(1.0, 0, G[i] * psi, wp, eps, wt)]
        c, _, w = J.egm_state(gamma, trans, C, W, Rp, zr, wr)
        C, W = c[None, :], w[None, :]
        pol[i] = c
    if policies:
        return pol, W[0]
    v = np.interp(eps, J.XG, W[0])
    return (wt * v ** (1 - gamma) / (1 - gamma)).sum()


def ce(v_risk, v_none, gamma):
    return 1 - (v_risk / v_none) ** (1 / (1 - gamma))


def shock_sets():
    sm = pd.read_csv(os.path.join(OUT, "shocks_moments.csv"))
    cs = pd.read_csv(os.path.join(OUT, "shocks_cs.csv"))
    sets = []
    for src, D in [("two-year moments", sm[sm["sex"] == "men"]), ("Carroll-Samwick", cs[cs["sex"] == "men"])]:
        for m in ["rdgo", "rd", "ict", "swgo"]:
            for bn in ["low", "mid", "high", "gov"]:
                r = D[(D["measure"] == m) & (D["period"] == "all") & (D["bin"] == bn)].iloc[0]
                sets.append(dict(estimator=src, measure=m, bin=bn, s2_perm=r["s2_perm"], s2_trans=r["s2_trans"]))
    return sets


def main():
    set_grid(**GRID)
    f = J.profile()
    sets = shock_sets()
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


def household_sets(sets):
    """Ratio sets: the individual estimators' ratios, plus ratios estimated on household income directly (if
    level_review.py has written output/level_hh.csv)."""
    S = pd.DataFrame(sets)
    p = os.path.join(OUT, "level_hh_variances.csv")
    if os.path.exists(p):
        H = pd.read_csv(p)
        H = H[(H["income"] == "household") & (H["classify"] == "origin") & H["measure"].isin(["rdgo", "swgo"])]
        names = {"all": "household two-year moments", "employees": "household two-year moments, employees"}
        for smp, name in names.items():
            add = H[H["sample"] == smp][["measure", "bin", "s2_perm", "s2_trans"]].assign(estimator=name)
            S = pd.concat([S, add], ignore_index=True)
            # sensitivity for the CGM guide: permanent variance held at the pooled value (ratio 1 in every third),
            # only the transitory ratio varies
            fix = add.copy()
            fix["s2_perm"] = fix.groupby("measure")["s2_perm"].transform("mean")
            S = pd.concat([S, fix.assign(estimator=name + ", permanent fixed")], ignore_index=True)
    return S


def household(f, sets):
    hh = json.load(open(os.path.join(ROOT, "dataset", "income_process_model.json")))["baseline_1969_2022"]["all"]
    hp, ht = hh["s2_perm"], hh["s2_trans"]
    S = household_sets(sets)
    priv = S[S["bin"] != "gov"].groupby(["estimator", "measure"])[["s2_perm", "s2_trans"]].mean()
    rows = []
    for gamma in [2, 5]:
        v0 = lifetime(0.0, 0.0, gamma, f)
        vbase = lifetime(hp, ht, gamma, f)
        for _, s in S.iterrows():
            m = priv.loc[(s["estimator"], s["measure"])]
            rp, rt = s["s2_perm"] / m["s2_perm"], s["s2_trans"] / m["s2_trans"]
            p2, t2 = hp * rp, ht * rt
            vb, vt, vp = lifetime(p2, t2, gamma, f), lifetime(0.0, t2, gamma, f), lifetime(p2, 0.0, gamma, f)
            rows.append(dict(estimator=s["estimator"], measure=s["measure"], bin=s["bin"], gamma=gamma, ratio_perm=rp,
                             ratio_trans=rt, s2_perm_hh=p2, s2_trans_hh=t2, cost_total=ce(vb, v0, gamma),
                             cost_perm_only=ce(vp, v0, gamma), cost_trans_only=ce(vt, v0, gamma),
                             cost_avg_household=ce(vbase, v0, gamma), v=vb))
        print(f"  household gamma {gamma}", flush=True)
    out = pd.DataFrame(rows)
    out["pay_for_high"] = np.nan
    for (e, m, g), D in out.groupby(["estimator", "measure", "gamma"]):
        vh = D.loc[D["bin"] == "high", "v"].iloc[0]
        out.loc[D.index, "pay_for_high"] = ce(D["v"], vh, g)
    out.to_csv(os.path.join(OUT, "welfare_household.csv"), index=False, float_format="%.6g")
    print(out[out["measure"] == "rdgo"].drop(columns="v").round(4).to_string())


def simulate(s2p, s2t, gamma, n=400000, seed=20261210):
    """Monte Carlo check of the solver: simulate n lives under its consumption policy and average realised lifetime
    utility (normalised like the value function). Returns (model value, simulated value, its standard error)."""
    f = J.profile()
    G = np.exp(np.diff(f))
    pol, W = lifetime(s2p, s2t, gamma, f, policies=True)
    rng = np.random.default_rng(seed)
    x = np.exp(np.sqrt(s2t) * rng.standard_normal(n) - s2t / 2)
    v_model = (np.interp(x, J.XG, W) ** (1 - gamma) / (1 - gamma)).mean()
    P, U = np.ones(n), np.zeros(n)
    T = AD - A0 + 1
    for i in range(T):
        c = np.minimum(J.lin_ext(x, J.XG, pol[i]), x)
        U += BETA ** i * P ** (1 - gamma) * c ** (1 - gamma) / (1 - gamma)
        if i == T - 1:
            break
        if A0 + i + 1 >= AR:
            gg, inc = np.ones(n), KAPPA
        else:
            gg = G[i] * np.exp(np.sqrt(s2p) * rng.standard_normal(n) - s2p / 2)
            inc = np.exp(np.sqrt(s2t) * rng.standard_normal(n) - s2t / 2)
        x = (x - c) * R / gg + inc
        P = P * gg
    return v_model, U.mean(), U.std() / np.sqrt(n)


GRIDS = [("default", GRID),
         ("old grid (raw-value solver's range)", dict(nx=140, xmin=1e-4, xmax=60.0, nq=9)),
         ("coarse", dict(nx=150, xmin=1e-4, xmax=200.0, nq=9)),
         ("fine", dict(nx=600, xmin=1e-4, xmax=200.0, nq=9)),
         ("lower minimum", dict(nx=300, xmin=1e-6, xmax=200.0, nq=9)),
         ("higher minimum", dict(nx=300, xmin=1e-2, xmax=200.0, nq=9)),
         ("lower maximum", dict(nx=300, xmin=1e-4, xmax=60.0, nq=9)),
         ("higher maximum", dict(nx=300, xmin=1e-4, xmax=600.0, nq=9)),
         ("5 quadrature nodes", dict(nx=300, xmin=1e-4, xmax=200.0, nq=5)),
         ("15 quadrature nodes", dict(nx=300, xmin=1e-4, xmax=200.0, nq=15)),
         ("finest", dict(nx=1000, xmin=1e-6, xmax=600.0, nq=15))]


def grid_check():
    """Welfare costs of the headline cells (R&D/sales and software/sales, low and high thirds, individual and
    household-scaled two-year-moment variances, risk aversion 2 and 5) under each numerical setting in GRIDS."""
    f = J.profile()
    sets = [s for s in shock_sets() if s["estimator"] == "two-year moments" and s["measure"] in ("rdgo", "swgo")
            and s["bin"] in ("low", "high")]
    hh = json.load(open(os.path.join(ROOT, "dataset", "income_process_model.json")))["baseline_1969_2022"]["all"]
    priv = pd.DataFrame([s for s in shock_sets() if s["estimator"] == "two-year moments" and s["bin"] != "gov"]) \
        .groupby("measure")[["s2_perm", "s2_trans"]].mean()
    rows = []
    for name, g in GRIDS:
        nq = set_grid(**g)
        for gamma in [2, 5]:
            v0 = lifetime(0.0, 0.0, gamma, f, nq)
            for s in sets:
                for lvl in ("individual", "household-scaled"):
                    if lvl == "individual":
                        p2, t2 = s["s2_perm"], s["s2_trans"]
                    else:
                        m = priv.loc[s["measure"]]
                        p2, t2 = hh["s2_perm"] * s["s2_perm"] / m["s2_perm"], hh["s2_trans"] * s["s2_trans"] / m["s2_trans"]
                    rows.append(dict(grid=name, **g, gamma=gamma, level=lvl, measure=s["measure"], bin=s["bin"],
                                     cost_total=ce(lifetime(p2, t2, gamma, f, nq), v0, gamma),
                                     cost_trans_only=ce(lifetime(0.0, t2, gamma, f, nq), v0, gamma)))
        print("  grid", name, flush=True)
    set_grid(**GRID)
    # simulation check at risk aversion 5 (the setting where the old solver failed)
    for s in sets:
        for lvl in ("individual", "household-scaled"):
            m = priv.loc[s["measure"]]
            p2, t2 = (s["s2_perm"], s["s2_trans"]) if lvl == "individual" else \
                (hh["s2_perm"] * s["s2_perm"] / m["s2_perm"], hh["s2_trans"] * s["s2_trans"] / m["s2_trans"])
            v0 = lifetime(0.0, 0.0, 5, f)
            vm, vs, se = simulate(p2, t2, 5)
            rows.append(dict(grid="simulation, 400,000 lives", gamma=5, level=lvl, measure=s["measure"], bin=s["bin"],
                             cost_total=ce(vs, v0, 5), cost_model=ce(vm, v0, 5),
                             cost_lo=ce(vs + 1.96 * se, v0, 5), cost_hi=ce(vs - 1.96 * se, v0, 5)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "welfare_grid.csv"), index=False, float_format="%.6g")
    piv = out.pivot_table(index=["level", "measure", "bin", "gamma"], columns="grid", values="cost_total")
    print((piv * 100).round(2).to_string())


if __name__ == "__main__":
    if "--grid" in sys.argv:
        grid_check()
    main()
