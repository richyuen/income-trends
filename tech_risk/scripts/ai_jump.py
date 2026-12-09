"""A jump component for the income process and what it does in a life-cycle consumption and portfolio model
(item 3 of the 2026-12-09 review).

Income process (household income, the project's Cocco-Gomes-Maenhout definition): log Y = f(age) + v + e + j, with
v a random walk (annual variance s2_perm) and e transitory (s2_trans) from dataset/income_process_model.json
(baseline 1969-2022, all), f the project's pooled profile, and j a large-loss jump (mostly pay and hours cuts, not job loss): with probability lam in a year,
household income falls by d2 log points for two years, d4 for the next two and d6 for the two after that; after six
years d6 either stays as a permanent fall ('lasting' paths) or is gone. The jump's size and recovery come from
ai_est_hh.csv (household income of the men pushed into a large own-earnings loss by a large software rise; band
estimates) and its probability from ai_est_main/dose (3.04 pp more men with a large loss after a large rise).

Model (Cocco, Gomes and Maenhout 2005 without housing or mortality): work 25-64, retire 65-90 on 0.69 x permanent
income at 64; CRRA utility, beta 0.96; riskless return 2%, stock excess return 4% with SD 15.7%, independent of
labour income (the review's returns block finds no link between the extra losses and stock returns); no borrowing,
no short sales. Solved on a grid normalized by permanent income (consumption and stock share by grid search); the
jump state is the years since a jump (0-6). Welfare cost = share of consumption in every period and state the
household would give up to remove the jump; stock shares are averages over 20,000 simulated lives.

Usage: python3 -I tech_risk/scripts/ai_jump.py  -> tech_risk/output/ai_est_jump.csv, ai_jump_shares.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ai_changes as A  # noqa: E402
import tech_risk as tr  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
BETA, RF, MU, SIG, KAPPA = 0.96, 1.02, 0.04, 0.157, 0.69
A0, AR, AD = 25, 65, 90
ALPHAS = np.linspace(0, 1, 11)
XG = np.concatenate([[1e-6], np.geomspace(1e-3, 80, 160)])
AG = np.concatenate([[0.0], np.geomspace(1e-3, 80, 150)])


def nodes(n, s=1.0):
    z, w = np.polynomial.hermite_e.hermegauss(n)
    return z * s, w / w.sum()


def profile():
    p = pd.read_csv(os.path.join(ROOT, "dataset", "age_profiles.csv"))
    p = p[(p["period"] == "full") & (p["cut"] == "all") & (p["group"] == "all")].set_index("age")["log_level"]
    return p.loc[A0:AR - 1].to_numpy()


def depth_of(k, d):
    """Income factor in jump state k (years since the jump): d = (d2, d4, d6, lasting) in log points."""
    if k == 0:
        return 1.0
    return np.exp(-[d[0], d[0], d[1], d[1], d[2], d[2]][k - 1] / 100)


def solve(gamma, s2p, s2t, lam, d):
    """lam: array of jump probabilities by age 25..64 (the jump starts the next year). Returns policies per age and
    jump state: (c(x), alpha(x)) on XG, and the value at 25."""
    f = profile()
    G = np.exp(np.diff(f))
    zp, wp = nodes(5)
    ze, we = nodes(5)
    zr, wr = nodes(5)
    psi = np.exp(np.sqrt(s2p) * zp - s2p / 2)
    eps = np.exp(np.sqrt(s2t) * ze - s2t / 2)
    Rp = RF + ALPHAS[:, None] * (MU + SIG * zr[None, :])            # (alpha, r)
    T = AD - A0 + 1
    K = 7
    u = lambda c: c ** (1 - gamma) / (1 - gamma)
    inv = lambda v: ((1 - gamma) * v) ** (1 / (1 - gamma))           # value -> consumption-equivalent scale
    fwd = lambda w: w ** (1 - gamma) / (1 - gamma)
    # last age: consume everything (retired: only state 0 matters)
    W = np.tile(XG, (K, 1))                                          # transformed value, per state
    pol = [None] * T
    pol[-1] = (np.tile(XG, (K, 1)), np.zeros((K, len(XG))))
    lasting = np.exp(-d[3] / 100)
    for i in range(T - 2, -1, -1):
        age = A0 + i
        retired_next = age + 1 >= AR
        Wn = W.copy()
        C, AL, Wc = np.zeros((K, len(XG))), np.zeros((K, len(XG))), np.zeros((K, len(XG)))
        for k in range(K):
            if retired_next:           # retired next year: pension KAPPA x permanent income at 64 (jump effects end)
                trans = [(1.0, 0, np.ones(1), np.ones(1), np.ones(1) * KAPPA, np.ones(1))]
            else:
                g = G[i]
                if k == 0:
                    pj = lam[i]
                    trans = [(1 - pj, 0, g * psi, wp, eps, we), (pj, 1, g * psi, wp, eps * depth_of(1, d), we)]
                elif k < 6:
                    trans = [(1.0, k + 1, g * psi, wp, eps * depth_of(k + 1, d), we)]
                else:                  # six years after: back to state 0, the lasting part becomes permanent
                    trans = [(1.0, 0, g * psi * lasting, wp, eps, we)]
            EV = np.zeros((len(ALPHAS), len(AG)))
            for pr, kn, gg, gw, inc, iw in trans:
                if pr == 0:
                    continue
                # x' = a * Rp / gg + inc ; grid (alpha, a, r, psi, eps)
                xp = (AG[None, :, None, None, None] * Rp[:, None, :, None, None] / gg[None, None, None, :, None]
                      + inc[None, None, None, None, :])
                wv = np.interp(xp, XG, Wn[kn])
                v = fwd(wv) * gg[None, None, None, :, None] ** (1 - gamma)
                wt = wr[None, None, :, None, None] * gw[None, None, None, :, None] * iw[None, None, None, None, :]
                EV += pr * (v * wt).sum(axis=(2, 3, 4))
            # choose a (<= x) and alpha for each x
            cc = XG[:, None] - AG[None, :]                               # (x, a)
            ok = cc > 0
            uu = np.where(ok, u(np.where(ok, cc, 1.0)), -np.inf)
            tot = uu[None, :, :] + BETA * EV[:, None, :]                  # (alpha, x, a)
            flat = tot.reshape(len(ALPHAS), len(XG) * len(AG))
            best_al = flat.argmax(axis=0).reshape(len(XG), len(AG))
            bestv = flat.max(axis=0).reshape(len(XG), len(AG))
            ja = bestv.argmax(axis=1)
            vbest = bestv[np.arange(len(XG)), ja]
            C[k] = XG - AG[ja]
            AL[k] = ALPHAS[best_al[np.arange(len(XG)), ja]]
            Wc[k] = inv(vbest)
        W = Wc
        pol[i] = (C, AL)
    return pol, W


def value25(W, s2t, gamma):
    ze, we = nodes(9)
    eps = np.exp(np.sqrt(s2t) * ze - s2t / 2)
    return (we * np.interp(eps, XG, W[0]) ** (1 - gamma) / (1 - gamma)).sum()


def simulate(pol, gamma, s2p, s2t, lam, d, n=20000, seed=1):
    rng = np.random.default_rng(seed)
    f = profile()
    G = np.exp(np.diff(f))
    T = AD - A0 + 1
    P = np.ones(n)
    k = np.zeros(n, int)
    x = np.exp(np.sqrt(s2t) * rng.standard_normal(n) - s2t / 2)
    shares, wealth, inc_path = [], [], []
    lasting = np.exp(-d[3] / 100)
    for i in range(T - 1):
        age = A0 + i
        C, AL = pol[i]
        c = np.choose(k, [np.interp(x, XG, C[kk]) for kk in range(7)])
        al = np.choose(k, [np.interp(x, XG, AL[kk]) for kk in range(7)])
        a = np.maximum(x - c, 0)
        shares.append(al[a > 0].mean() if (a > 0).any() else np.nan)
        wealth.append(np.median(a * P))
        r = RF + al * (MU + SIG * rng.standard_normal(n))
        if age + 1 < AR:
            hit = (k == 0) & (rng.random(n) < lam[i])
            kn = np.where(k == 0, hit.astype(int), np.where(k < 6, k + 1, 0))
            q = np.where(k == 6, lasting, 1.0)
            g = G[i] * np.exp(np.sqrt(s2p) * rng.standard_normal(n) - s2p / 2) * q
            e = np.exp(np.sqrt(s2t) * rng.standard_normal(n) - s2t / 2) * np.array([depth_of(kk, d) for kk in range(7)])[kn]
            P = P * g
            x = a * r / g + e
            k = kn
            inc_path.append((e * P).mean())
        else:
            x = a * r + KAPPA
            k = np.zeros(n, int)
    return np.array(shares), np.array(inc_path)


def main():
    hh = json.load(open(os.path.join(ROOT, "dataset", "income_process_model.json")))["baseline_1969_2022"]["all"]
    s2p, s2t = hh["s2_perm"], hh["s2_trans"]
    EE = pd.concat([pd.read_csv(os.path.join(tr.OUT, f"ai_est_{b}.csv"))
                    for b in ("hh", "dose", "recon_psid", "cps", "sipp")]).set_index("key")
    E = EE["coef"]
    p_big = E["sw.loss30.band.rise30"] / 100
    # Low case (sensitivity): scale the PSID probability by how much of the PSID effect survives when the three surveys are put
    # on one footing (one-year changes): inverse-variance pooled slope of PSID, matched CPS and SIPP divided by the
    # PSID's own one-year slope.
    ks = ["rc.alone.s5b", "cps.main.loss30", "sipp.one_year.loss30"]
    b_, s_ = EE.loc[ks, "coef"].to_numpy(float), EE.loc[ks, "se"].to_numpy(float)
    w_ = 1 / s_ ** 2
    pool, pool_se = float((w_ * b_).sum() / w_.sum()), float(np.sqrt(1 / w_.sum()))
    mult = max(pool, 0.0) / E["rc.alone.s5b"]
    mult_hi = (pool + 1.96 * pool_se) / E["rc.alone.s5b"]
    p_cen = p_big * mult
    hpath = (-E["hh.band.path.2"], -E["hh.band.path.4"], -E["hh.band.path.6"])
    opath = (-E["hh.ord.path.2"], -E["hh.ord.path.4"], -E["hh.ord.path.6"])
    nW = AR - A0
    once40 = np.zeros(nW)
    once40[40 - A0] = p_big
    every = np.full(nW, p_big / 2)                    # repeated-exposure stress test: 2-yr probability spread as half a year, every year with no jump under way
    avg = np.full(nW, p_big / 2 * 0.07)               # annual rate x 7% of worker-years in large-rise industries
    once40_c = once40 * mult                          # low case: the PSID probability scaled by the pooled survey evidence
    avg_c = avg * mult
    scen = [("none", np.zeros(nW), (0, 0, 0, 0)),
            ("once40", once40, hpath + (0.0,)), ("once40_lasting", once40, hpath + (hpath[2],)),
            ("once40_ordinary", once40, opath + (opath[2],)),
            ("avg", avg, hpath + (hpath[2],)), ("every", every, hpath + (hpath[2],)),
            ("every_ordinary", every, opath + (opath[2],)),
            ("once40_low", once40_c, hpath + (hpath[2],)), ("avg_low", avg_c, hpath + (hpath[2],))]
    put = A.put
    put("jump.p_big", p_big * 100)
    put("jump.low.pool", pool, pool_se)
    put("jump.low.mult", mult, k=2)
    put("jump.low.mult_hi", mult_hi, k=2)
    put("jump.low.p", p_cen * 100, k=2)
    put("jump.low.p_hi", p_big * mult_hi * 100, k=2)
    for i, v in enumerate(hpath):
        put(f"jump.hpath.{i}", v, k=0)
    for i, v in enumerate(opath):
        put(f"jump.opath.{i}", v, k=0)
    put("jump.s2p", s2p, k=4), put("jump.s2t", s2t, k=4)
    rows = []
    for gamma in (5, 10):
        res = {}
        for nm, lam, d in scen:
            pol, W = solve(gamma, s2p, s2t, lam, d)
            v = value25(W, s2t, gamma)
            sh, inc = simulate(pol, gamma, s2p, s2t, lam, d)
            res[nm] = (v, sh, inc)
            print("  ", gamma, nm, round(v, 6), np.round(sh[[5, 20, 35]], 3), flush=True)
        v0, sh0, inc0 = res["none"]
        for nm, lam, d in scen:
            v, sh, inc = res[nm]
            cost = 1 - (v / v0) ** (1 / (1 - gamma))
            disc = (1 / RF) ** np.arange(1, len(inc) + 1)
            put(f"jump.g{gamma}.{nm}.cost", cost * 100, k=2)
            put(f"jump.g{gamma}.{nm}.incloss", (1 - (inc * disc).sum() / (inc0 * disc).sum()) * 100, k=2)
            for age in (30, 45, 60):
                put(f"jump.g{gamma}.{nm}.share{age}", sh[age - A0] * 100, k=1)
            for age, s_ in zip(range(A0, AD), sh):
                rows.append(dict(gamma=gamma, scenario=nm, age=age, stock_share=s_))
    pd.DataFrame(rows).to_csv(os.path.join(tr.OUT, "ai_jump_shares.csv"), index=False, float_format="%.5g")
    STATUS = (f"extra_jump_probability_per_large_rise is the PSID estimate (men 1990-2022; industry, year, age, education, "
              f"occupation, state and union-coverage controls; bootstrap p {EE.loc['sw.loss30.band.rise30', 'p_wild']:.3f}): the report's "
              f"main case. The matched March CPS ({E['cps.main.loss30']:+.2f} pp per 1-pt rise) and the SIPP "
              f"({E['sipp.main.loss30']:+.2f}) do not reproduce it, though both designs push towards zero; public LEHD data "
              f"show a modest rise in industry job loss. low_case scales the probability by the pooled one-year survey "
              f"evidence (x {mult:.2f}) as a sensitivity. See the AI report, 'Summary for a life-cycle model' and the "
              f"reconciliation part.")
    spec = {
        "description": ("Large-loss jump (mostly pay and hours cuts among men who keep working) to add to the household income process (log Y = f + v + e + j) for workers "
                        "whose industry has a large software rise (software investment up 0.3+ points of sales over "
                        "two years). Scenario, not a structural estimate: from the PSID 1990-2022 (men, origin "
                        "industry before the window), tech_risk/scripts/ai_review.py and ai_jump.py."),
        "status": STATUS,
        "extra_jump_probability_per_large_rise": round(float(p_big), 4),
        "low_case": {
            "extra_jump_probability_per_large_rise": round(float(p_cen), 4),
            "how_sized": (f"PSID large-rise probability ({p_big:.4f}) x pooled one-year slope of PSID, matched CPS and "
                          f"SIPP ({pool:+.2f}, SE {pool_se:.2f}) / PSID one-year slope ({E['rc.alone.s5b']:+.2f}) = "
                          f"x {mult:.2f}. A sensitivity for readers who weight the CPS and SIPP fully; the pooled interval "
                          f"also includes zero. Same depth and recovery path as the main case."),
        },
        "share_of_worker_years_with_large_rise_1990_2022": 0.07,
        "how_applied_in_report_model": ("extra_jump_probability_per_large_rise is per two-year window. The report's model "
                                        "applies it as half that probability in each year with no jump under way (a new "
                                        "jump cannot start during the six years of an earlier one): the 'repeated-exposure "
                                        "stress test' rows use that annual rate at every age 25-63 (as if the industry had a "
                                        "large rise in every window); 'average exposure' multiplies the annual rate by 0.07; "
                                        "'one large rise at 40' applies the full two-year probability at 40 only."),
        "household_income_depth_log_points": {"years_1_2": round(float(hpath[0]), 1), "years_3_4": round(float(hpath[1]), 1),
                                              "years_5_6": round(float(hpath[2]), 1)},
        "after_six_years": "either recovered (0) or the years_5_6 depth becomes permanent; test both",
        "ordinary_large_loss_path_for_comparison": {"years_1_2": round(float(opath[0]), 1), "years_3_4": round(float(opath[1]), 1),
                                                    "years_5_6": round(float(opath[2]), 1)},
        "correlation_with_stock_returns": "none found (ai_review.py returns block); treat as independent",
        "precision": f"depths are point estimates with wide intervals (ai_est_hh.csv); PSID probability bootstrap p {EE.loc['sw.loss30.band.rise30', 'p_wild']:.3f}",
        "base_process": "baseline_1969_2022 / all in income_process_model.json (s2_perm, s2_trans)"}
    json.dump(spec, open(os.path.join(ROOT, "dataset", "tech_jump_scenario.json"), "w"), indent=1)
    A.flush("jump")
    import ai_review
    ai_review.stamp("ai_jump.py")


if __name__ == "__main__":
    main()
