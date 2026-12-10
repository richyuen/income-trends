"""A normal (Gaussian) alternative to the large-loss jump, in the same life-cycle model as ai_jump.py.

Question (Richard, 2026-12-10): could the software risk be modelled as an intermediate normal shock instead of a jump?
The prior: even if a risk is symmetric, its welfare effect sits in the left tail. Two normal versions, each for one
large rise at 40 (income from 41), against the jump on the same persistence paths:

A. Same mean and variance as the jump. The jump lowers log household income by L_h at horizon h (h = years 1-2, 3-4,
   5-6, then lasting or recovered) with probability p. Its mean is -p L_h and its variance p (1 - p) L_h^2. The normal
   version gives every exposed household -L_h (p + sqrt(p (1 - p)) z), z ~ N(0, 1) drawn once at the rise, so it has
   the same log mean and variance at every horizon and the same correlation across horizons; only the shape differs
   (symmetric instead of a rare deep loss). This isolates the left-tail question.
B. Calibrated to the quantile evidence. After a large rise (against flat windows) the mean and the 10th percentile of
   the change in own log earnings move by m_h and q_h at 2, 4 and 6 years (ai_est_recov.csv rc.band.mean/p10). A
   normal shift that moves both needs extra standard deviation (m_h - q_h) / 1.2816 on top of the base spread implied by
   the unconditional 10th percentile; the extra variance and the mean shift are scaled to household income by the
   household/own depth ratio of the extra losers (as for the jump). Every exposed household gets it (probability 1).

The normal draw is discretised with Gauss-Hermite nodes; each node is a jump 'type' with its own path, so the model is
the ai_jump.py model with several jump types (state = type x years since the rise).

Usage: python3 -I tech_risk/scripts/ai_gauss.py  -> tech_risk/output/ai_est_gauss.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ai_changes as A  # noqa: E402
import ai_jump as J  # noqa: E402
import tech_risk as tr  # noqa: E402

NODES = int(os.environ.get("GAUSS_NODES", 7))


def fac(k, d):
    """Income factor k years after the rise (1-6) on path d = (d2, d4, d6, lasting), log points (negative = gain)."""
    return np.exp(-[d[0], d[0], d[1], d[1], d[2], d[2]][k - 1] / 100)


def solve_multi(gamma, s2p, s2t, lam, D, w):
    """ai_jump.solve with several jump types: lam[i] = probability of an event at age A0+i; the event is type j with
    probability w[j] and follows path D[j]. State 0 = no event under way; state 1 + 6 j + (k - 1) = type j, k years
    after the event. Same rules as ai_jump: no new event while one is under way, lasting part applied after six years
    or at retirement."""
    f = J.profile()
    G = np.exp(np.diff(f))
    zp, wp = J.nodes(5)
    ze, we = J.nodes(5)
    zr, wr = J.nodes(5)
    psi = np.exp(np.sqrt(s2p) * zp - s2p / 2)
    eps = np.exp(np.sqrt(s2t) * ze - s2t / 2)
    Rp = J.RF + J.ALPHAS[:, None] * (J.MU + J.SIG * zr[None, :])
    T = J.AD - J.A0 + 1
    nT = len(D)
    K = 1 + 6 * nT
    st = lambda j, k: 1 + 6 * j + (k - 1)
    u = lambda c: c ** (1 - gamma) / (1 - gamma)
    inv = lambda v: ((1 - gamma) * v) ** (1 / (1 - gamma))
    fwd = lambda x: x ** (1 - gamma) / (1 - gamma)
    W = np.tile(J.XG, (K, 1))
    pol = [None] * T
    pol[-1] = (np.tile(J.XG, (K, 1)), np.zeros((K, len(J.XG))))
    last = [np.exp(-d[3] / 100) for d in D]
    cc = J.XG[:, None] - J.AG[None, :]
    ok = cc > 0
    uu = np.where(ok, u(np.where(ok, cc, 1.0)), -np.inf)
    for i in range(T - 2, -1, -1):
        age = J.A0 + i
        retired_next = age + 1 >= J.AR
        Wn = W.copy()
        C, AL, Wc = np.zeros((K, len(J.XG))), np.zeros((K, len(J.XG))), np.zeros((K, len(J.XG)))
        for s in range(K):
            j, k = (None, 0) if s == 0 else divmod(s - 1, 6)
            if s:
                k += 1
            if retired_next:
                gr = np.ones(1) * (last[j] if (s > 0 and age + 1 == J.AR) else 1.0)
                trans = [(1.0, 0, gr, np.ones(1), np.ones(1) * J.KAPPA, np.ones(1))]
            else:
                g = G[i]
                if s == 0:
                    trans = [(1 - lam[i], 0, g * psi, wp, eps, we)]
                    if lam[i] > 0:
                        trans += [(lam[i] * w[jj], st(jj, 1), g * psi, wp, eps * fac(1, D[jj]), we) for jj in range(nT)]
                elif k < 6:
                    trans = [(1.0, st(j, k + 1), g * psi, wp, eps * fac(k + 1, D[j]), we)]
                else:
                    trans = [(1.0, 0, g * psi * last[j], wp, eps, we)]
            EV = np.zeros((len(J.ALPHAS), len(J.AG)))
            for pr, kn, gg, gw, inc, iw in trans:
                if pr <= 0:
                    continue
                xp = (J.AG[None, :, None, None, None] * Rp[:, None, :, None, None] / gg[None, None, None, :, None]
                      + inc[None, None, None, None, :])
                wv = np.interp(xp, J.XG, Wn[kn])
                v = fwd(wv) * gg[None, None, None, :, None] ** (1 - gamma)
                wt = wr[None, None, :, None, None] * gw[None, None, None, :, None] * iw[None, None, None, None, :]
                EV += pr * (v * wt).sum(axis=(2, 3, 4))
            tot = uu[None, :, :] + J.BETA * EV[:, None, :]
            flat = tot.reshape(len(J.ALPHAS), len(J.XG) * len(J.AG))
            best_al = flat.argmax(axis=0).reshape(len(J.XG), len(J.AG))
            bestv = flat.max(axis=0).reshape(len(J.XG), len(J.AG))
            ja = bestv.argmax(axis=1)
            C[s] = J.XG - J.AG[ja]
            AL[s] = J.ALPHAS[best_al[np.arange(len(J.XG)), ja]]
            Wc[s] = inv(bestv[np.arange(len(J.XG)), ja])
        W = Wc
        pol[i] = (C, AL)
    return pol, W


def simulate_multi(pol, s2p, s2t, lam, D, w, n=20000, seed=1):
    rng = np.random.default_rng(seed)
    G = np.exp(np.diff(J.profile()))
    T = J.AD - J.A0 + 1
    nT = len(D)
    K = 1 + 6 * nT
    P, s = np.ones(n), np.zeros(n, int)
    x = np.exp(np.sqrt(s2t) * rng.standard_normal(n) - s2t / 2)
    fac_s = np.ones(K)
    last_s = np.ones(K)
    for j in range(nT):
        for k in range(1, 7):
            fac_s[1 + 6 * j + k - 1] = fac(k, D[j])
            last_s[1 + 6 * j + k - 1] = np.exp(-D[j][3] / 100)
    shares, inc_path = [], []
    cw = np.cumsum(w)
    for i in range(T - 1):
        age = J.A0 + i
        C, AL = pol[i]
        c = np.empty(n)
        al = np.empty(n)
        for kk in np.unique(s):
            m = s == kk
            c[m] = np.interp(x[m], J.XG, C[kk])
            al[m] = np.interp(x[m], J.XG, AL[kk])
        a = np.maximum(x - c, 0)
        shares.append(al[a > 0].mean() if (a > 0).any() else np.nan)
        r = J.RF + al * (J.MU + J.SIG * rng.standard_normal(n))
        if age + 1 < J.AR:
            k_of = np.where(s == 0, 0, (s - 1) % 6 + 1)
            hit = (s == 0) & (rng.random(n) < lam[i])
            typ = np.searchsorted(cw, rng.random(n) * cw[-1])
            sn = np.where(s == 0, np.where(hit, 1 + 6 * typ, 0), np.where(k_of < 6, s + 1, 0))
            q = np.where((s > 0) & (k_of == 6), last_s[s], 1.0)
            g = G[i] * np.exp(np.sqrt(s2p) * rng.standard_normal(n) - s2p / 2) * q
            e = np.exp(np.sqrt(s2t) * rng.standard_normal(n) - s2t / 2) * fac_s[sn]
            P = P * g
            x = a * r / g + e
            s = sn
            inc_path.append((e * P).mean())
        else:
            lq = np.where(s > 0, last_s[s], 1.0) if age + 1 == J.AR else np.ones(n)
            P = P * lq
            x = a * r / lq + J.KAPPA
            s = np.zeros(n, int)
    return np.array(shares), np.array(inc_path)


def incloss(lam_age, q, D, w):
    """Expected present value of household income lost to 65 and in retirement (at RF), % of the no-shock PV, for one
    event at age lam_age with probability q, type j (path D[j]) with probability w[j]. Exact: the shock is independent
    of the other income shocks, whose means are one, so expected income at each age is the profile times the expected
    factor. Same timing as the model: the event at age a lowers income from a+1; a lasting part stays to 65 and enters
    the pension (KAPPA x permanent income at 64)."""
    f = J.profile()
    T = J.AD - J.A0
    base = np.empty(T)
    fac_e = np.ones(T)
    for i in range(T):
        age_next = J.A0 + i + 1
        if age_next < J.AR:
            base[i] = np.exp(f[i + 1] - f[0])
        else:
            base[i] = J.KAPPA * np.exp(f[-1] - f[0])
        k = age_next - lam_age
        if k >= 1:
            vals = [fac(k, d) if (k <= 6 and age_next < J.AR) else np.exp(-d[3] / 100) for d in D]
            fac_e[i] = 1 - q + q * float(np.dot(w, vals))
    disc = (1 / J.RF) ** np.arange(1, T + 1)
    return (1 - (base * fac_e * disc).sum() / (base * disc).sum()) * 100


def run_multi(gamma, s2p, s2t, lam, D, w):
    pol, W = solve_multi(gamma, s2p, s2t, lam, D, w)
    v = J.value25(W, s2t, gamma)
    sh, inc = simulate_multi(pol, s2p, s2t, lam, D, w)
    return v, sh, inc


def main():
    import json
    hh = json.load(open(os.path.join(J.ROOT, "dataset", "income_process_model.json")))["baseline_1969_2022"]["all"]
    s2p, s2t = hh["s2_perm"], hh["s2_trans"]
    E = pd.concat([pd.read_csv(os.path.join(tr.OUT, f"ai_est_{b}.csv")) for b in ("hh", "dose", "recov")]).set_index("key")["coef"]
    p = E["sw.loss30.band.rise30"] / 100
    hpath = (-E["hh.band.path.2"], -E["hh.band.path.4"], -E["hh.band.path.6"])
    opath = (-E["hh.ord.path.2"], -E["hh.ord.path.4"], -E["hh.ord.path.6"])
    cush = E["hh.band.depth_of_own"] / E["hh.band.own_depth"]
    PATHS = {"rec": hpath + (0.0,), "last": hpath + (hpath[2],), "ord": opath + (opath[2],)}
    z, wz = J.nodes(NODES)
    nW = J.AR - J.A0
    once40 = np.zeros(nW)
    once40[40 - J.A0] = 1.0
    put = A.put
    sc = p + np.sqrt(p * (1 - p)) * z                     # A: path multiplier per node
    put("gauss.p", p * 100)
    put("gauss.nodes", NODES, k=0)
    put("gauss.sd_mult", np.sqrt(p * (1 - p)), k=3)
    for nm, d in PATHS.items():
        put(f"gauss.A.{nm}.mean2", p * d[0], k=1)
        put(f"gauss.A.{nm}.sd2", np.sqrt(p * (1 - p)) * d[0], k=1)
        put(f"gauss.A.{nm}.worst2", sc.max() * d[0], k=0)
        put(f"gauss.A.{nm}.best2", -sc.min() * d[0], k=0)
    # B: quantile-calibrated normal shift for every exposed household
    sd_b, mu_b = [], []
    for h in (2, 4, 6):
        m_, q_ = E[f"rc.band.mean.{h}"], E[f"rc.band.p10.{h}"]
        base = -E[f"rc.p10.{h}.q"] / 1.2816                 # base spread implied by the unconditional 10th percentile
        dsd = max(m_ - q_, 0) / 1.2816
        sd_b.append(np.sqrt((base + dsd) ** 2 - base ** 2) * cush)
        mu_b.append(-m_ * cush)                             # loss in log points (positive = loss)
    for i, h in enumerate((2, 4, 6)):
        put(f"gauss.B.mean{h}", mu_b[i], k=1)
        put(f"gauss.B.sd{h}", sd_b[i], k=1)
    DB = {"rec": [(mu_b[0] + sd_b[0] * zz, mu_b[1] + sd_b[1] * zz, mu_b[2] + sd_b[2] * zz, 0.0) for zz in z],
          "last": [(mu_b[0] + sd_b[0] * zz, mu_b[1] + sd_b[1] * zz, mu_b[2] + sd_b[2] * zz, mu_b[2] + sd_b[2] * zz) for zz in z]}
    # expected income lost, exact (simulated paths differ in their random draws across solvers, which swamps a 0.1% gap)
    LOSS = {}
    for nm, d in PATHS.items():
        LOSS[f"jump.{nm}"] = incloss(40, p, [d], [1.0])
        LOSS[f"A.{nm}"] = incloss(40, 1.0, [tuple(np.array(d) * m) for m in sc], wz)
        LOSS[f"mean.{nm}"] = incloss(40, 1.0, [tuple(np.array(d) * p)], [1.0])
    for nm, D in DB.items():
        LOSS[f"B.{nm}"] = incloss(40, 1.0, D, wz)
    for gamma in (5, 10):
        v0, sh0, inc0 = J.run(gamma, s2p, s2t, np.zeros(nW), (0, 0, 0, 0))
        disc = (1 / J.RF) ** np.arange(1, len(inc0) + 1)
        def rec(key, v, sh, inc):
            put(f"gauss.g{gamma}.{key}.cost", (1 - (v / v0) ** (1 / (1 - gamma))) * 100, k=2)
            put(f"gauss.g{gamma}.{key}.incloss", LOSS[key], k=2)
            for age in (30, 45, 60):
                put(f"gauss.g{gamma}.{key}.dshare{age}", (sh[age - J.A0] - sh0[age - J.A0]) * 100, k=1)
            print("  ", gamma, key, round((1 - (v / v0) ** (1 / (1 - gamma))) * 100, 3), flush=True)
        for nm, d in PATHS.items():
            rec(f"jump.{nm}", *J.run(gamma, s2p, s2t, once40 * p, d))
            rec(f"A.{nm}", *run_multi(gamma, s2p, s2t, once40, [tuple(np.array(d) * m) for m in sc], wz))
            # mean only: the same expected log loss for everyone, no spread
            rec(f"mean.{nm}", *J.run(gamma, s2p, s2t, once40, tuple(np.array(d) * p)))
        for nm, D in DB.items():
            rec(f"B.{nm}", *run_multi(gamma, s2p, s2t, once40, D, wz))
    A.flush("gauss")


if __name__ == "__main__":
    main()
