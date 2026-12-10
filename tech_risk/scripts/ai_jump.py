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
no short sales. Solved on a grid normalized by permanent income (saving by the endogenous grid method, stock share on a 1-point grid); the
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
ALPHA_STEP = float(os.environ.get("ALPHA_STEP", 0.01))      # stock-share grid (was 0.10 before 2026-12-09)
ALPHAS = np.round(np.arange(0, 1 + 1e-9, ALPHA_STEP), 4)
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


def jump_weights(c, zr, wr):
    """Relative jump probability by stock-return node: exp(-c z) normalised to mean 1 over the return distribution
    (c > 0: jumps more likely after bad stock years; c = 0: independent)."""
    w = np.exp(-c * zr)
    return w / (wr * w).sum()


def lin_ext(xq, xg, y):
    """np.interp with linear extrapolation above the grid (consumption and the consumption-scale value are close to
    linear in cash on hand for large cash), clamped below."""
    out = np.interp(xq, xg, y)
    hi = xq > xg[-1]
    if hi.any():
        sl = (y[-1] - y[-2]) / (xg[-1] - xg[-2])
        out = np.where(hi, y[-1] + sl * (xq - xg[-1]), out)
    return out


def egm_state(gamma, trans, Cn, Wn, Rp, zr, wr):
    """One age and state of the household problem by the endogenous grid method (Carroll 2006) with the stock share
    chosen on ALPHAS. For each end-of-period asset level a (AG): the stock share maximises expected continuation value;
    consumption follows from the Euler equation c = (beta E[gg^-gamma Rp c'^-gamma])^(-1/gamma); cash on hand x = a + c.
    Below the cash level at which a = 0 the household is constrained and consumes x. Policies and the value (in
    consumption-equivalent scale) are then interpolated onto XG. trans: (prob [scalar or by return node], next state,
    permanent growth nodes, weights, income nodes, weights). Cn, Wn: next-age consumption and value by state on XG.
    Replaced a grid search over (x, a) on 2026-12-10: that search made welfare differences of a few tenths of a percent
    depend on the asset grid."""
    u = lambda c: c ** (1 - gamma) / (1 - gamma)
    inv = lambda v: ((1 - gamma) * v) ** (1 / (1 - gamma))
    fwd = lambda w: w ** (1 - gamma) / (1 - gamma)
    EV = np.zeros((len(ALPHAS), len(AG)))
    MV = np.zeros((len(ALPHAS), len(AG)))
    for pr, kn, gg, gw, inc, iw in trans:
        pr = np.broadcast_to(np.asarray(pr, float), zr.shape)
        if not pr.any():
            continue
        xp = (AG[None, :, None, None, None] * Rp[:, None, :, None, None] / gg[None, None, None, :, None]
              + inc[None, None, None, None, :])
        wv = np.maximum(lin_ext(xp, XG, Wn[kn]), 1e-300)
        cv = np.maximum(lin_ext(xp, XG, Cn[kn]), 1e-300)
        wt = (wr * pr)[None, None, :, None, None] * gw[None, None, None, :, None] * iw[None, None, None, None, :]
        g_ = gg[None, None, None, :, None]
        EV += (fwd(wv) * g_ ** (1 - gamma) * wt).sum(axis=(2, 3, 4))
        MV += (g_ ** (-gamma) * Rp[:, None, :, None, None] * cv ** (-gamma) * wt).sum(axis=(2, 3, 4))
    ja = EV.argmax(axis=0)
    ar = np.arange(len(AG))
    ev, mv = EV[ja, ar], MV[ja, ar]
    c = (BETA * mv) ** (-1 / gamma)
    xe = AG + c
    xe = np.maximum.accumulate(xe)
    we = inv(u(c) + BETA * ev)
    con = XG < xe[0]
    C = np.where(con, XG, lin_ext(XG, xe, c))
    W = np.where(con, inv(u(np.where(con, XG, 1.0)) + BETA * ev[0]), lin_ext(XG, xe, we))
    AL = np.interp(np.maximum(XG - C, 0), AG, ALPHAS[ja])
    return C, AL, W


def solve(gamma, s2p, s2t, lam, d, mult=None, c_ret=0.0):
    """lam: array of jump probabilities by age 25..64 (the jump starts the next year). mult: optional income
    multiplier for the income drawn in transition i (age A0+i+1; the pension in retirement transitions), used for the
    deterministic and mean-preserving versions. c_ret: dependence of the jump on the stock return (jump_weights).
    Returns policies per age and jump state: (c(x), alpha(x)) on XG, and the value at 25."""
    f = profile()
    G = np.exp(np.diff(f))
    zp, wp = nodes(5)
    ze, we = nodes(5)
    zr, wr = nodes(5)
    mult = np.ones(AD - A0) if mult is None else np.asarray(mult, float)
    rw = jump_weights(c_ret, zr, wr)
    psi = np.exp(np.sqrt(s2p) * zp - s2p / 2)
    eps = np.exp(np.sqrt(s2t) * ze - s2t / 2)
    Rp = RF + ALPHAS[:, None] * (MU + SIG * zr[None, :])            # (alpha, r)
    T = AD - A0 + 1
    K = 7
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
            m_ = mult[i]
            if retired_next:           # retired next year: pension KAPPA x permanent income at 64; a jump under way at
                # 64 ends, but its lasting part is applied to permanent income first (fixed 2026-12-09: it used to vanish)
                gr = np.ones(1) * (lasting if (k > 0 and age + 1 == AR) else 1.0)
                trans = [(1.0, 0, gr, np.ones(1), np.ones(1) * KAPPA * m_, np.ones(1))]
            else:
                g = G[i]
                if k == 0:
                    pj = lam[i] * rw                                    # by return node
                    trans = [(1 - pj, 0, g * psi, wp, eps * m_, we), (pj, 1, g * psi, wp, eps * depth_of(1, d) * m_, we)]
                elif k < 6:
                    trans = [(1.0, k + 1, g * psi, wp, eps * depth_of(k + 1, d) * m_, we)]
                else:                  # six years after: back to state 0, the lasting part becomes permanent
                    trans = [(1.0, 0, g * psi * lasting, wp, eps * m_, we)]
            C[k], AL[k], Wc[k] = egm_state(gamma, trans, pol[i + 1][0], Wn, Rp, zr, wr)
        W = Wc
        pol[i] = (C, AL)
    return pol, W


def value25(W, s2t, gamma):
    ze, we = nodes(9)
    eps = np.exp(np.sqrt(s2t) * ze - s2t / 2)
    return (we * np.interp(eps, XG, W[0]) ** (1 - gamma) / (1 - gamma)).sum()


def simulate(pol, gamma, s2p, s2t, lam, d, n=20000, seed=1, mult=None, c_ret=0.0):
    rng = np.random.default_rng(seed)
    f = profile()
    G = np.exp(np.diff(f))
    T = AD - A0 + 1
    P = np.ones(n)
    k = np.zeros(n, int)
    x = np.exp(np.sqrt(s2t) * rng.standard_normal(n) - s2t / 2)
    shares, wealth, inc_path = [], [], []
    lasting = np.exp(-d[3] / 100)
    mult = np.ones(T - 1) if mult is None else np.asarray(mult, float)
    zr_, wr_ = nodes(5)
    rw_norm = (wr_ * np.exp(-c_ret * zr_)).sum()
    for i in range(T - 1):
        age = A0 + i
        C, AL = pol[i]
        c = np.choose(k, [np.interp(x, XG, C[kk]) for kk in range(7)])
        al = np.choose(k, [np.interp(x, XG, AL[kk]) for kk in range(7)])
        a = np.maximum(x - c, 0)
        shares.append(al[a > 0].mean() if (a > 0).any() else np.nan)
        wealth.append(np.median(a * P))
        z = rng.standard_normal(n)
        r = RF + al * (MU + SIG * z)
        if age + 1 < AR:
            hit = (k == 0) & (rng.random(n) < lam[i] * np.exp(-c_ret * z) / rw_norm)
            kn = np.where(k == 0, hit.astype(int), np.where(k < 6, k + 1, 0))
            q = np.where(k == 6, lasting, 1.0)
            g = G[i] * np.exp(np.sqrt(s2p) * rng.standard_normal(n) - s2p / 2) * q
            e = np.exp(np.sqrt(s2t) * rng.standard_normal(n) - s2t / 2) * np.array([depth_of(kk, d) for kk in range(7)])[kn] * mult[i]
            P = P * g
            x = a * r / g + e
            k = kn
            inc_path.append((e * P).mean())
        else:
            if age + 1 == AR:
                P = P * np.where(k > 0, lasting, 1.0)      # lasting part of a jump under way at 64 enters the pension
            x = a * r / (np.where(k > 0, lasting, 1.0) if age + 1 == AR else 1.0) + KAPPA * mult[i]
            k = np.zeros(n, int)
    return np.array(shares), np.array(inc_path)


def jump_factor(lam, d, n=200000, seed=7):
    """Expected income factor of the jump process alone (no other shocks), for the income drawn in each transition
    (ages 26..64, then the pension): E[lasting^N x depth(state)]. Used for the deterministic and mean-preserving
    versions. Same rules as simulate: no new jump while one is under way; lasting part applied after six years or at
    retirement."""
    rng = np.random.default_rng(seed)
    T = AD - A0
    lasting = np.exp(-d[3] / 100)
    dep = np.array([depth_of(kk, d) for kk in range(7)])
    k, Lf = np.zeros(n, int), np.ones(n)
    out = np.ones(T)
    for i in range(T):
        age = A0 + i
        if age + 1 < AR:
            hit = (k == 0) & (rng.random(n) < lam[i])
            Lf = Lf * np.where(k == 6, lasting, 1.0)
            k = np.where(k == 0, hit.astype(int), np.where(k < 6, k + 1, 0))
            out[i] = (Lf * dep[k]).mean()
        elif age + 1 == AR:
            Lf = Lf * np.where(k > 0, lasting, 1.0)
            k = np.zeros(n, int)
            out[i:] = Lf.mean()
            break
    return out


def jump_log_moments(lam, d, n=100000, seed=11, max_d=22, min_d=1):
    """Carroll-Samwick decomposition of the jump process alone: Var of d-year differences of the log income factor
    (working ages), OLS on d as in incproc.cs_variances -> (added transitory variance, added permanent variance)."""
    rng = np.random.default_rng(seed)
    nW = AR - A0
    lasting = d[3]
    dep = np.array([0.0] + [d[0], d[0], d[1], d[1], d[2], d[2]])
    k, L = np.zeros(n, int), np.zeros(n)
    J = np.zeros((n, nW))
    for i in range(nW):
        J[:, i] = -(L + dep[k]) / 100
        hit = (k == 0) & (rng.random(n) < lam[i])
        L = L + np.where(k == 6, lasting, 0.0)
        k = np.where(k == 0, hit.astype(int), np.where(k < 6, k + 1, 0))
    ds = np.arange(min_d, max_d + 1)
    v = np.array([(J[:, dd:] - J[:, :-dd]).var() for dd in ds])
    X = np.column_stack([np.full(len(ds), 2.0), ds])
    c = np.linalg.lstsq(X, v, rcond=None)[0]
    return float(c[0]), float(c[1])


def run(gamma, s2p, s2t, lam, d, mult=None, c_ret=0.0):
    pol, W = solve(gamma, s2p, s2t, lam, d, mult, c_ret)
    v = value25(W, s2t, gamma)
    sh, inc = simulate(pol, gamma, s2p, s2t, lam, d, mult=mult, c_ret=c_ret)
    return v, sh, inc


AVG_SHARE = 0.07     # share of worker-years in industries with a large rise, men 1990-2022
HIGH_SHARE = 0.25    # high-exposure career: a large rise in a quarter of two-year windows (see exposure_shares)


def exposure_shares():
    """How often men's industries had a large rise, 1990-2022: the share of each man's two-year windows (origin
    industry at t-2) with a rise of 0.3+ points, for men with 5+ windows; and the share of windows with a large rise in
    the industry at the 90th percentile of worker-years. Sizes the high-exposure career."""
    W, Gx, H = A.prepare_all()
    D = H[H["t"].between(1990, 2022) & H["dx_sw"].notna()]
    big = (D["dx_sw"] >= A.BIG).astype(float)
    P = big.groupby(D["person_id"]).agg(["size", "mean"])
    sh = P.loc[P["size"] >= 5, "mean"]
    ind = big.groupby(D["bea_code_m2"]).agg(["size", "mean"]).sort_values("mean")
    cum = (ind["size"] / ind["size"].sum()).cumsum()
    return {"all": float(big.mean()), "p50": float(sh.quantile(.5)), "p75": float(sh.quantile(.75)),
            "p90": float(sh.quantile(.9)), "p95": float(sh.quantile(.95)),
            "top10": float(sh[sh >= sh.quantile(.9)].mean()), "ind90": float(ind["mean"][cum >= 0.9].iloc[0])}


def main():
    hh = json.load(open(os.path.join(ROOT, "dataset", "income_process_model.json")))["baseline_1969_2022"]["all"]
    s2p, s2t = hh["s2_perm"], hh["s2_trans"]
    EE = pd.concat([pd.read_csv(os.path.join(tr.OUT, f"ai_est_{b}.csv"))
                    for b in ("hh", "dose", "recon_psid", "cps", "sipp", "mix")]).set_index("key")
    E = EE["coef"]
    p_big = E["sw.loss30.band.rise30"] / 100
    p_alt = E["sw.cut.30"] / 100                      # large rise against ALL other windows (not just flat ones)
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
    P_STRESS = 0.05                                   # illustrative stress assumption, not an estimate
    hpath = (-E["hh.band.path.2"], -E["hh.band.path.4"], -E["hh.band.path.6"])
    opath = (-E["hh.ord.path.2"], -E["hh.ord.path.4"], -E["hh.ord.path.6"])
    # moment-matched alternative (ai_review2 mix block): own-earnings shock pi, delta_h, scaled to household income by
    # the household/own depth ratio of the extra losers (hh block)
    cush = E["hh.band.depth_of_own"] / E["hh.band.own_depth"]
    p_mm = E["mx.own.pi"] / 100
    mpath = tuple(E[f"mx.own.delta.{h}"] * cush for h in (2, 4, 6))
    nW = AR - A0
    once40 = np.zeros(nW)
    once40[40 - A0] = 1.0
    # exposure over a career: annual hazard = the two-year probability spread as half a year, times the share of
    # two-year windows a worker spends in an industry with a large rise
    ex_ = exposure_shares()
    for k_, v_ in ex_.items():
        A.put(f"jump.exp.{k_}", v_ * 100, k=1)
    avg = np.full(nW, p_big / 2 * AVG_SHARE)          # average exposure: 7% of worker-years in large-rise industries
    high = np.full(nW, p_big / 2 * HIGH_SHARE)        # high-exposure career: large rises in a quarter of windows
    put = A.put
    REC, LAST, ORD = hpath + (0.0,), hpath + (hpath[2],), opath + (opath[2],)
    # historical-risk overlap (review item 3.3): how much transitory and permanent variance the jump adds at the
    # historical average exposure; the 'net' baseline removes it so baseline + average-exposure jump reproduces history
    dt_, dp_ = jump_log_moments(avg, LAST)
    s2p_net, s2t_net = s2p - dp_, s2t - dt_
    put("jump.avg.add_s2t", dt_, k=5), put("jump.avg.add_s2p", dp_, k=5)
    put("jump.avg.add_s2t_pct", dt_ / s2t * 100, k=2), put("jump.avg.add_s2p_pct", dp_ / s2p * 100, k=2)
    dte, dpe = jump_log_moments(high, LAST)
    put("jump.high.add_s2t", dte, k=5), put("jump.high.add_s2p", dpe, k=5)
    put("jump.high.add_s2t_pct", dte / s2t * 100, k=1), put("jump.high.add_s2p_pct", dpe / s2p * 100, k=1)
    # scenarios: name, lam, depth path, income multiplier, return dependence, (s2p, s2t)
    base_v = (s2p, s2t)
    scen = [("none", np.zeros(nW), (0, 0, 0, 0), None, 0.0, base_v),
            ("once40", once40 * p_big, REC, None, 0.0, base_v), ("once40_lasting", once40 * p_big, LAST, None, 0.0, base_v),
            ("once40_ordinary", once40 * p_big, ORD, None, 0.0, base_v),
            ("avg", avg, LAST, None, 0.0, base_v), ("avg_ordinary", avg, ORD, None, 0.0, base_v),
            ("high", high, LAST, None, 0.0, base_v), ("high_ordinary", high, ORD, None, 0.0, base_v),
            ("once40_low", once40 * p_cen, LAST, None, 0.0, base_v), ("avg_low", avg * mult, LAST, None, 0.0, base_v),
            ("once40_mm", once40 * p_mm, mpath + (mpath[2],), None, 0.0, base_v),
            ("none_net", np.zeros(nW), (0, 0, 0, 0), None, 0.0, (s2p_net, s2t_net)),
            ("avg_net", avg, LAST, None, 0.0, (s2p_net, s2t_net))]
    # the scenario grid: probability x persistence, one large rise at 40
    PROBS = {"zero": 0.0, "low": p_cen, "alt": p_alt, "psid": p_big, "stress": P_STRESS}
    PERS = {"rec": REC, "last": LAST, "ord": ORD}
    for pn, pv in PROBS.items():
        if pn == "zero":
            continue
        for qn, qd in PERS.items():
            scen.append((f"grid.{pn}.{qn}", once40 * pv, qd, None, 0.0, base_v))
    # deterministic and mean-preserving versions (review item 7.2)
    for nm, lam, d in [("once40_lasting", once40 * p_big, LAST), ("once40_ordinary", once40 * p_big, ORD),
                       ("high", high, LAST), ("high_ordinary", high, ORD)]:
        f = jump_factor(lam, d)
        scen.append((f"{nm}.det", np.zeros(nW), (0, 0, 0, 0), f, 0.0, base_v))
        scen.append((f"{nm}.mp", lam, d, 1 / f, 0.0, base_v))
    # dependence on stock returns (review item 7.4): c > 0 = jumps likelier after bad stock years
    for c in (0.5, -0.5):
        tag = "neg" if c > 0 else "pos"
        scen.append((f"once40_lasting.ret{tag}", once40 * p_big, LAST, None, c, base_v))
        scen.append((f"high.ret{tag}", high, LAST, None, c, base_v))
    put("jump.p_big", p_big * 100)
    put("jump.p_alt", p_alt * 100)
    put("jump.p_stress", P_STRESS * 100, k=1)
    put("jump.p_mm", p_mm * 100)
    put("jump.cushion", cush, k=2)
    for i, v in enumerate(mpath):
        put(f"jump.mpath.{i}", v, k=0)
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
    put("jump.s2p_net", s2p_net, k=5), put("jump.s2t_net", s2t_net, k=5)
    put("jump.alpha_step", ALPHA_STEP * 100, k=0)
    rows = []
    for gamma in (5, 10):
        res = {}
        for nm, lam, d, mu, c, (sp, st) in scen:
            res[nm] = run(gamma, sp, st, lam, d, mu, c)
            print("  ", gamma, nm, round(res[nm][0], 6), np.round(res[nm][1][[5, 20, 35]], 3), flush=True)
        for nm, lam, d, mu, c, (sp, st) in scen:
            ref = "none_net" if nm == "avg_net" else "none"
            v0, sh0, inc0 = res[ref]
            v, sh, inc = res[nm]
            cost = 1 - (v / v0) ** (1 / (1 - gamma))
            disc = (1 / RF) ** np.arange(1, len(inc) + 1)
            put(f"jump.g{gamma}.{nm}.cost", cost * 100, k=2)
            put(f"jump.g{gamma}.{nm}.incloss", (1 - (inc * disc).sum() / (inc0 * disc).sum()) * 100, k=2)
            for age in (30, 45, 60):
                put(f"jump.g{gamma}.{nm}.share{age}", sh[age - A0] * 100, k=1)
            for age, s_ in zip(range(A0, AD), sh):
                rows.append(dict(gamma=gamma, scenario=nm, age=age, stock_share=s_))
        # baseline with the jump netted out, plus the average-exposure jump, against the original baseline
        v0 = res["none"][0]
        put(f"jump.g{gamma}.avg_net.vs_hist", (1 - (res["avg_net"][0] / v0) ** (1 / (1 - gamma))) * 100, k=3)
        put(f"jump.g{gamma}.none_net.vs_hist", (1 - (res["none_net"][0] / v0) ** (1 / (1 - gamma))) * 100, k=3)
    # portfolio-grid convergence (review item 7.3): coarser grids, risk aversion 5
    global ALPHAS
    keep = ALPHAS
    for step in (0.10, 0.05, 0.02):
        ALPHAS = np.round(np.arange(0, 1 + 1e-9, step), 4)
        r = {nm: run(5, s2p, s2t, lam, d) for nm, lam, d in [("none", np.zeros(nW), (0, 0, 0, 0)),
                                                             ("once40_lasting", once40 * p_big, LAST),
                                                             ("high", high, LAST), ("high_ordinary", high, ORD)]}
        tag = f"{int(round(step * 100)):02d}"
        for nm in ("once40_lasting", "high", "high_ordinary"):
            put(f"jump.conv{tag}.{nm}.cost", (1 - (r[nm][0] / r["none"][0]) ** (1 / (1 - 5))) * 100, k=2)
            for age in (30, 45, 60):
                put(f"jump.conv{tag}.{nm}.share{age}", r[nm][1][age - A0] * 100, k=1)
        for age in (30, 45, 60):
            put(f"jump.conv{tag}.none.share{age}", r["none"][1][age - A0] * 100, k=1)
        print("   conv", step, flush=True)
    ALPHAS = keep
    pd.DataFrame(rows).to_csv(os.path.join(tr.OUT, "ai_jump_shares.csv"), index=False, float_format="%.5g")
    import subprocess
    try:
        commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = ""
    pval = EE.loc["sw.loss30.band.rise30", "p_wild"]
    STATUS = (f"extra_jump_probability_per_large_rise is the PSID estimate (men 25-60 in private industries, PSID SRC sample, "
              f"1990-2022; industry, year, age, education, occupation, state and union-coverage controls; bootstrap p "
              f"{pval:.3f}): the report's main case. Neither the matched March CPS ({E['cps.main.loss30']:+.2f} pp per 1-pt "
              f"rise) nor the SIPP ({E['sipp.main.loss30']:+.2f}) reproduces it. Design differences (one-year changes, "
              f"industry at the start) explain part of the CPS gap but not the SIPP's; public LEHD data show a modest rise "
              f"in industry job loss, which does not measure pay cuts among men who keep working. low_case scales the "
              f"probability by the pooled one-year survey evidence (x {mult:.2f}) as a sensitivity; scenario_grid lists "
              f"the other probabilities to test. See the AI report, 'Summary for a life-cycle model' and the "
              f"reconciliation part.")
    spec = {
        "description": ("Large-loss jump (mostly pay and hours cuts among men who keep working) to add to the household income process (log Y = f + v + e + j) for workers "
                        "whose industry has a large software rise (software investment up 0.3+ points of sales over "
                        "two years). Scenario, not a structural estimate: from the PSID 1990-2022 (men, origin "
                        "industry before the window), tech_risk/scripts/ai_review.py and ai_jump.py."),
        "status": STATUS,
        "intended_use": ("INCREMENTAL risk on top of baseline_1969_2022, whose variances already contain historical "
                         "technology episodes. For a scenario at the historical average exposure use the "
                         "net_baseline_for_decomposition variances instead (baseline + average-exposure jump then "
                         "reproduces the historical variance decomposition); for a high-exposure career add only the "
                         "excess over the historical average."),
        "target_population": "men aged 25-60 in private industries, PSID SRC (original representative) sample, earnings above $2,000 of 1992",
        "earnings_horizon": "two-year change in relative log earnings, t to t+2; industry = job held before the window (t-2)",
        "exposure_measure": ("BEA software investment / gross output of the origin industry, rise over t-2..t, nominal, "
                             "as now published (retrospective vintage; a real-time user would see earlier BEA vintages)"),
        "extra_jump_probability_per_large_rise": round(float(p_big), 4),
        "comparison_baseline": "windows with roughly flat software/sales (change within +-0.03 points), other bands dummied",
        "alternative_probabilities": {
            "large_rise_vs_all_other_windows": round(float(p_alt), 4),
            "pooled_survey_low_case": round(float(p_cen), 4),
            "zero": 0.0,
            "stress_assumption_not_estimate": P_STRESS},
        "low_case": {
            "extra_jump_probability_per_large_rise": round(float(p_cen), 4),
            "how_sized": (f"PSID large-rise probability ({p_big:.4f}) x pooled one-year slope of PSID, matched CPS and "
                          f"SIPP ({pool:+.2f}, SE {pool_se:.2f}) / PSID one-year slope ({E['rc.alone.s5b']:+.2f}) = "
                          f"x {mult:.2f}. A calibration convention for readers who weight the CPS and SIPP fully, not a "
                          f"confidence bound: the pooling assumes independent errors and one common effect, and the "
                          f"PSID slope in the denominator is itself imprecise. The pooled interval includes zero. Same "
                          f"depth and recovery path as the main case."),
        },
        "share_of_worker_years_with_large_rise_1990_2022": AVG_SHARE,
        "high_exposure_share_of_windows": HIGH_SHARE,
        "exposure_distribution_1990_2022": {
            "men_with_5plus_windows_share_in_large_rise_industries": {"p50": round(ex_["p50"], 3), "p75": round(ex_["p75"], 3),
                                                                      "p90": round(ex_["p90"], 3), "p95": round(ex_["p95"], 3),
                                                                      "top_decile_mean": round(ex_["top10"], 3)},
            "industry_share_at_90th_percentile_of_worker_years": round(ex_["ind90"], 3)},
        "how_applied_in_report_model": ("extra_jump_probability_per_large_rise is per two-year window. 'one large rise at "
                                        "40' applies it once, in the year the worker turns 40 (income falls from 41). "
                                        "Career exposure applies an annual hazard of half of it times the share of "
                                        "two-year windows spent in an industry with a large rise, in each year from 25 to "
                                        "63 with no jump under way (a new jump cannot start during the six years of an "
                                        f"earlier one): 'average exposure' uses {AVG_SHARE} (the share of worker-years in "
                                        f"large-rise industries, 1990-2022), 'high-exposure career' {HIGH_SHARE} (about "
                                        "the 90th-95th percentile of men's own careers). A lasting part still under way "
                                        "at retirement is applied to the pension."),
        "household_income_depth_log_points": {"years_1_2": round(float(hpath[0]), 1), "years_3_4": round(float(hpath[1]), 1),
                                              "years_5_6": round(float(hpath[2]), 1)},
        "depth_identification": ("The depths are ratios of regression effects (effect on loss x change / effect on the "
                                 "loss rate): implied shock depths under an extensive-margin assumption (the rise adds "
                                 "large losers without deepening existing losses). The individual shock size is not "
                                 "separately identified. moment_matched_alternative fits the size to several loss "
                                 "thresholds and the mean jointly."),
        "moment_matched_alternative": {
            "extra_jump_probability_per_large_rise": round(float(p_mm), 4),
            "household_income_depth_log_points": {"years_1_2": round(float(mpath[0]), 1), "years_3_4": round(float(mpath[1]), 1),
                                                  "years_5_6": round(float(mpath[2]), 1)},
            "how_sized": (f"share pi and extra fall delta_h of own earnings fitted to the effects on 20-100 log point loss "
                          f"shares and the mean at 2, 4 and 6 years (ai_review2.py mix), times the household/own depth "
                          f"ratio {cush:.2f}; no recovery after six years")},
        "after_six_years": "either recovered (0) or the years_5_6 depth becomes permanent; test both",
        "ordinary_large_loss_path_for_comparison": {"years_1_2": round(float(opath[0]), 1), "years_3_4": round(float(opath[1]), 1),
                                                    "years_5_6": round(float(opath[2]), 1)},
        "scenario_grid": {"probabilities": {k: round(float(v), 4) for k, v in PROBS.items()},
                          "persistence": {"full_recovery": "years_1_2..5_6 path, nothing after six years",
                                          "psid_path_lasting": "years_5_6 depth permanent",
                                          "ordinary_loss_path": "ordinary_large_loss_path, years_5_6 permanent"},
                          "results": "tech_risk/output/ai_est_jump.csv keys jump.g{5,10}.grid.<prob>.<persistence>.cost"},
        "net_baseline_for_decomposition": {"s2_perm": round(float(s2p_net), 6), "s2_trans": round(float(s2t_net), 6),
                                           "removed_s2_perm": round(float(dp_), 6), "removed_s2_trans": round(float(dt_), 6)},
        "correlation_with_stock_returns": ("no reliable dependence found (ai_review.py returns block; the industry-return "
                                           "difference has a wide interval). Treated as independent as a baseline "
                                           "assumption; the report also runs jumps likelier after bad and after good "
                                           "stock years."),
        "precision": (f"depths and recovery are point estimates with wide intervals (ai_est_hh.csv; the recovery "
                      f"bootstrap sets are unbounded on the tested grid); PSID probability bootstrap p {pval:.3f}"),
        "base_process": "baseline_1969_2022 / all in income_process_model.json (s2_perm, s2_trans)",
        "source_commit": commit}
    fn = os.path.join(ROOT, "dataset", "tech_jump_scenario.json")
    if os.path.exists(fn):                            # keep the block written by ai_cgm_equiv.py
        old = json.load(open(fn))
        if "cgm_equivalent" in old:
            spec["cgm_equivalent"] = old["cgm_equivalent"]
    json.dump(spec, open(fn, "w"), indent=1)
    A.flush("jump")
    import ai_review
    ai_review.stamp("ai_jump.py")


if __name__ == "__main__":
    main()
