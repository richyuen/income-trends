"""CGM-equivalent permanent and transitory shocks for the software large-loss jump (Richard, 2026-12-10).

A model that keeps the Cocco-Gomes-Maenhout income process (normal permanent and transitory shocks, no jump state) can
carry the software risk as extra shock variance and a mean drop. Two mappings, each checked in the life-cycle model of
ai_jump.py, and a welfare-equivalent scale factor for each:

1. One large rise at 40 ('once'). The jump's household-income loss L_h (years 1-2, 3-4, 5-6 after the rise) splits
   into a part that lasts (Lp: the six-year loss on lasting paths, 0 if it is regained) and a part that fades (L_h - Lp).
   With probability p the household is hit. The CGM version gives every exposed household
   - a permanent shock at the rise (income from 41) with extra log variance p (1 - p) Lp^2, and
   - extra transitory log variance p (1 - p) (L_h^2 - Lp^2) at ages 41-46 (the jump's whole variance p (1 - p) L_h^2
     less the permanent part: the lasting and fading parts hit the same households, so they covary, and independent
     CGM shocks can only match the total),
   with the jump's expected income (level) and the marginal variance of its log loss at every age (statistical
   match). CGM transitory shocks
   are independent from year to year, while the jump's fading loss stays on the same household for six years, so this
   match understates the jump's risk.
2. Career exposure ('avg', 'high'): annual hazard p/2 times the share of two-year windows spent in an industry with
   a large rise (ai_jump.AVG_SHARE = average exposure, ai_jump.HIGH_SHARE = high-exposure career). The extra variances are what the Carroll-Samwick estimator of the
   baseline (variance of d-year differences regressed on d) reports for the jump process alone, ai_jump.jump_log_moments;
   the mean is the jump's mean log loss by age, split into its lasting (permanent) and fading (transitory) parts.

Welfare-equivalent scale: the factor k on the extra variances (expected income unchanged) at which the CGM model gives the same
welfare cost as the jump, by risk aversion and persistence path. k = 1: the statistical match already prices the jump;
k > 1: the jump's concentration in a few households (and, for mapping 1, its persistence) costs more than normal shocks
of the same size.

Usage: python3 -I tech_risk/scripts/ai_cgm_equiv.py  -> tech_risk/output/ai_est_cgmeq.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ai_changes as A  # noqa: E402
import ai_jump as J  # noqa: E402
import tech_risk as tr  # noqa: E402


def solve_cgm(gamma, s2p, s2t, dvp, dvt, mp, mt):
    """CGM model with age-specific extras. For transition i (income drawn at age A0+i+1): permanent shock log-normal with
    variance s2p + dvp[i] and level mean exp(mp[i]); transitory with variance s2t + dvt[i] and level mean exp(mt[i]).
    So scaling the extra variances keeps expected income unchanged. Retirement: KAPPA x
    permanent income at 64. Returns policies and the transformed value at 25 (as ai_jump.solve with no jump)."""
    G = np.exp(np.diff(J.profile()))
    z5, w5 = J.nodes(5)
    zr, wr = J.nodes(5)
    Rp = J.RF + J.ALPHAS[:, None] * (J.MU + J.SIG * zr[None, :])
    T = J.AD - J.A0 + 1
    W = J.XG.copy()
    pol = [None] * T
    pol[-1] = (J.XG.copy(), np.zeros(len(J.XG)))
    for i in range(T - 2, -1, -1):
        age = J.A0 + i
        if age + 1 >= J.AR:
            gg, gw, inc, iw = np.ones(1), np.ones(1), np.ones(1) * J.KAPPA, np.ones(1)
        else:
            gg = G[i] * np.exp(np.sqrt(s2p + dvp[i]) * z5 - (s2p + dvp[i]) / 2 + mp[i])
            inc = np.exp(np.sqrt(s2t + dvt[i]) * z5 - (s2t + dvt[i]) / 2 + mt[i])
            gw, iw = w5, w5
        C1, AL1, W1 = J.egm_state(gamma, [(1.0, 0, gg, gw, inc, iw)], pol[i + 1][0][None, :], W[None, :], Rp, zr, wr)
        pol[i] = (C1, AL1)
        W = W1
    return pol, W


def value_cgm(gamma, s2p, s2t, dvp, dvt, mp, mt):
    _, W = solve_cgm(gamma, s2p, s2t, dvp, dvt, mp, mt)
    return J.value25(W[None, :], s2t, gamma)


def shares_cgm(pol, s2p, s2t, dvp, dvt, mp, mt, n=20000, seed=1):
    rng = np.random.default_rng(seed)
    G = np.exp(np.diff(J.profile()))
    T = J.AD - J.A0 + 1
    x = np.exp(np.sqrt(s2t) * rng.standard_normal(n) - s2t / 2)
    out = []
    for i in range(T - 1):
        C, AL = pol[i]
        c = np.interp(x, J.XG, C)
        al = np.interp(x, J.XG, AL)
        a = np.maximum(x - c, 0)
        out.append(al[a > 0].mean() if (a > 0).any() else np.nan)
        r = J.RF + al * (J.MU + J.SIG * rng.standard_normal(n))
        if J.A0 + i + 1 < J.AR:
            g = G[i] * np.exp(np.sqrt(s2p + dvp[i]) * rng.standard_normal(n) - (s2p + dvp[i]) / 2 + mp[i])
            e = np.exp(np.sqrt(s2t + dvt[i]) * rng.standard_normal(n) - (s2t + dvt[i]) / 2 + mt[i])
            x = a * r / g + e
        else:
            x = a * r + J.KAPPA
    return np.array(out)


def once_map(p, d, age=40):
    """Mapping 1: extras by transition for one large rise at `age` (income from age+1), path d = (L2, L4, L6, Lp)."""
    T = J.AD - J.A0
    dvp, dvt, mp, mt = (np.zeros(T) for _ in range(4))
    Lp = d[3] / 100
    i0 = age + 1 - J.A0 - 1                                  # transition that draws income for age+1
    Ep = 1 - p * (1 - np.exp(-Lp))                          # level mean of the lasting part
    dvp[i0], mp[i0] = p * (1 - p) * Lp ** 2, np.log(Ep)
    for k in range(1, 7):
        Lh = [d[0], d[0], d[1], d[1], d[2], d[2]][k - 1] / 100
        assert Lh >= Lp, "loss below its lasting part: not representable by independent permanent/transitory shocks"
        Et = 1 - p * (1 - np.exp(-Lh))                       # level mean of the whole loss at that age
        # transitory variance = the jump's whole variance at that horizon minus the permanent one, so the independent
        # CGM shocks match the marginal variance of log income (the jump's lasting and fading parts hit the same
        # households, so their covariance belongs in the total)
        dvt[i0 + k - 1], mt[i0 + k - 1] = p * (1 - p) * (Lh ** 2 - Lp ** 2), np.log(Et / Ep)
    return dvp, dvt, mp, mt


def jump_paths(lam, d):
    """Expected jump factor (working ages), split into the lasting part (accumulated lasting losses plus the lasting
    part of a jump under way) and the rest, computed exactly from the jump chain (state k = years since a jump, 0-6;
    n = completed jumps whose lasting part has set in), with the timing of ai_jump.jump_log_moments. Returns the level
    mean of the lasting factor and of the whole factor relative to it, by age."""
    nW = J.AR - J.A0
    dep = np.array([0.0] + [d[0], d[0], d[1], d[1], d[2], d[2]])
    N = nW // 6 + 2
    P = np.zeros((7, N))
    P[0, 0] = 1.0
    n_ = np.arange(N)[None, :]
    lastk = np.array([0.0] + [d[3]] * 6)[:, None]
    perm, fade = np.zeros(nW), np.zeros(nW)
    for i in range(nW):
        perm[i] = (P * np.exp(-(n_ * d[3] + lastk) / 100)).sum()
        fade[i] = (P * np.exp(-(n_ * d[3] + dep[:, None]) / 100)).sum() / perm[i]
        Q = np.zeros_like(P)
        Q[0] += P[0] * (1 - lam[i])
        Q[1] += P[0] * lam[i]
        Q[2:7] += P[1:6]
        Q[0, 1:] += P[6, :-1]
        P = Q
    return perm, fade


def every_map(lam, d):
    """Mapping 2: Carroll-Samwick extras (same every year) and the jump's mean path for repeated exposure. The mean path
    at working age a applies to the income drawn at a (transition a - A0 - 1); the permanent part enters as the change
    in the mean lasting loss."""
    T = J.AD - J.A0
    dt, dp = J.jump_log_moments(lam, d)
    perm, fade = jump_paths(lam, d)
    nW = J.AR - J.A0
    dvp, dvt, mp, mt = (np.zeros(T) for _ in range(4))
    dvp[:nW - 1], dvt[:nW - 1] = dp, dt
    # income drawn in transition i is for age A0+i+1 = working index i+1
    mp[:nW - 1] = np.log(perm[1:] / perm[:-1])
    mt[:nW - 1] = np.log(fade[1:])
    return dvp, dvt, mp, mt, dt, dp


def scale_factor(gamma, s2p, s2t, ex, target_cost, v0, kmax=40.0):
    """k such that the CGM cost with extras (k dvp, k dvt, mp, mt) equals target_cost (% of consumption)."""
    dvp, dvt, mp, mt = ex
    cost = lambda k: (1 - (value_cgm(gamma, s2p, s2t, k * dvp, k * dvt, mp, mt) / v0) ** (1 / (1 - gamma))) * 100
    lo, hi = 0.0, 1.0
    clo, chi = cost(lo), cost(hi)
    if target_cost <= clo:
        return 0.0, clo
    while chi < target_cost and hi < kmax:
        lo, clo = hi, chi
        hi *= 2
        chi = cost(hi)
    if chi < target_cost:
        return np.inf, chi
    for _ in range(14):
        mid = (lo + hi) / 2
        cm = cost(mid)
        if cm < target_cost:
            lo = mid
        else:
            hi = mid
        if hi - lo < 0.01 * max(1.0, lo):
            break
    return (lo + hi) / 2, None


def career_means(kind, nm, mp, mt):
    """Mean drops for career exposure, in % of income: the transitory mean drop once the hazard has run six years
    (average over ages 31-64; it is flat from then on), the permanent mean drop per year of exposure (average over
    ages 26-64) and the cumulative permanent drop by 64."""
    nW = J.AR - J.A0
    A.put(f"cgmeq.{kind}.{nm}.mt_ss", -mt[5:nW - 1].mean() * 100, k=3)
    A.put(f"cgmeq.{kind}.{nm}.mp_yr", -mp[:nW - 1].mean() * 100, k=4)
    A.put(f"cgmeq.{kind}.{nm}.mp_cum64", -mp[:nW - 1].sum() * 100, k=2)


def means_only():
    """Add the career mean drops to an existing ai_est_cgmeq.csv without re-solving the model."""
    fn = os.path.join(tr.OUT, "ai_est_cgmeq.csv")
    old = pd.read_csv(fn)
    old = old[~old["key"].str.contains(r"\.(?:mt_ss|mp_yr|mp_cum64|s2p_full|s2t_full)$")]
    A.EST.extend(old.to_dict("records"))
    E = pd.concat([pd.read_csv(os.path.join(tr.OUT, f"ai_est_{b}.csv")) for b in ("hh", "dose")]).set_index("key")["coef"]
    p = E["sw.loss30.band.rise30"] / 100
    hpath = (-E["hh.band.path.2"], -E["hh.band.path.4"], -E["hh.band.path.6"])
    opath = (-E["hh.ord.path.2"], -E["hh.ord.path.4"], -E["hh.ord.path.6"])
    PATHS = {"rec": hpath + (0.0,), "last": hpath + (hpath[2],), "ord": opath + (opath[2],)}
    nW = J.AR - J.A0
    for kind, sh in (("avg", J.AVG_SHARE), ("high", J.HIGH_SHARE)):
        for nm, d in PATHS.items():
            dvp, dvt, mp, mt, dt, dp = every_map(np.full(nW, p / 2 * sh), d)
            career_means(kind, nm, mp, mt)
    hh = json.load(open(os.path.join(J.ROOT, "dataset", "income_process_model.json")))["baseline_1969_2022"]["all"]
    A.put("cgmeq.s2p_full", hh["s2_perm"], k=7), A.put("cgmeq.s2t_full", hh["s2_trans"], k=7)
    A.flush("cgmeq")


def main():
    hh = json.load(open(os.path.join(J.ROOT, "dataset", "income_process_model.json")))["baseline_1969_2022"]["all"]
    s2p, s2t = hh["s2_perm"], hh["s2_trans"]
    E = pd.concat([pd.read_csv(os.path.join(tr.OUT, f"ai_est_{b}.csv")) for b in ("hh", "dose")]).set_index("key")["coef"]
    p = E["sw.loss30.band.rise30"] / 100
    hpath = (-E["hh.band.path.2"], -E["hh.band.path.4"], -E["hh.band.path.6"])
    opath = (-E["hh.ord.path.2"], -E["hh.ord.path.4"], -E["hh.ord.path.6"])
    PATHS = {"rec": hpath + (0.0,), "last": hpath + (hpath[2],), "ord": opath + (opath[2],)}
    nW = J.AR - J.A0
    once40 = np.zeros(nW)
    once40[40 - J.A0] = 1.0
    CAREER = {"avg": np.full(nW, p / 2 * J.AVG_SHARE), "high": np.full(nW, p / 2 * J.HIGH_SHARE)}
    T = J.AD - J.A0
    Z = np.zeros(T)
    put = A.put
    put("cgmeq.p", p * 100)
    maps = {}
    for nm, d in PATHS.items():
        ex = once_map(p, d)
        maps[("once", nm)] = ex
        i0 = 40 - J.A0
        put(f"cgmeq.once.{nm}.dvp", ex[0][i0], k=5)
        put(f"cgmeq.once.{nm}.mp", -ex[2][i0] * 100, k=2)
        for h, j in (("12", 0), ("34", 2), ("56", 4)):
            put(f"cgmeq.once.{nm}.dvt{h}", ex[1][i0 + j], k=5)
            put(f"cgmeq.once.{nm}.mt{h}", -ex[3][i0 + j] * 100, k=2)
        for kind, lam in CAREER.items():
            dvp, dvt, mp, mt, dt, dp = every_map(lam, d)
            maps[(kind, nm)] = (dvp, dvt, mp, mt)
            put(f"cgmeq.{kind}.{nm}.dvt", dt, k=6)
            put(f"cgmeq.{kind}.{nm}.dvp", dp, k=6)
            put(f"cgmeq.{kind}.{nm}.dvt_pct", dt / s2t * 100, k=2)
            put(f"cgmeq.{kind}.{nm}.dvp_pct", dp / s2p * 100, k=2)
            put(f"cgmeq.{kind}.{nm}.mloss45", -(mp[:45 - J.A0].sum() + mt[45 - J.A0 - 1]) * 100, k=2)
            career_means(kind, nm, mp, mt)
            # sensitivity of the Carroll-Samwick extras to the lag range used by the estimator
            for tag, lo, hi in (("1_10", 1, 10), ("1_15", 1, 15), ("3_22", 3, 22)):
                lt, lp = J.jump_log_moments(lam, d, max_d=hi, min_d=lo)
                put(f"cgmeq.lag.{kind}.{nm}.{tag}.dvt", lt, k=6)
                put(f"cgmeq.lag.{kind}.{nm}.{tag}.dvp", lp, k=6)
    put("cgmeq.s2p", s2p, k=4), put("cgmeq.s2t", s2t, k=4)
    put("cgmeq.s2p_full", s2p, k=7), put("cgmeq.s2t_full", s2t, k=7)
    for gamma in (5, 10):
        pol0, W0 = solve_cgm(gamma, s2p, s2t, Z, Z, Z, Z)
        v0 = J.value25(W0[None, :], s2t, gamma)
        sh0 = shares_cgm(pol0, s2p, s2t, Z, Z, Z, Z)
        vj0 = J.run(gamma, s2p, s2t, np.zeros(nW), (0, 0, 0, 0))[0]
        put(f"cgmeq.g{gamma}.base_check", (v0 / vj0 - 1) * 100, k=4)
        for (kind, nm), ex in maps.items():
            lam = once40 * p if kind == "once" else CAREER[kind]
            vj = J.run(gamma, s2p, s2t, lam, PATHS[nm])[0]
            cj = (1 - (vj / vj0) ** (1 / (1 - gamma))) * 100
            pol, W = solve_cgm(gamma, s2p, s2t, *ex)
            vc = J.value25(W[None, :], s2t, gamma)
            cc_ = (1 - (vc / v0) ** (1 / (1 - gamma))) * 100
            sh = shares_cgm(pol, s2p, s2t, *ex)
            kf, cap = scale_factor(gamma, s2p, s2t, ex, cj, v0)
            key = f"cgmeq.g{gamma}.{kind}.{nm}"
            put(f"{key}.jump_cost", cj, k=2)
            put(f"{key}.cgm_cost", cc_, k=2)
            put(f"{key}.scale", kf, k=2)
            put(f"{key}.dshare45", (sh[45 - J.A0] - sh0[45 - J.A0]) * 100, k=1)
            put(f"{key}.dshare30", (sh[30 - J.A0] - sh0[30 - J.A0]) * 100, k=1)
            if cap is not None:
                put(f"{key}.cap_cost", cap, k=2)
            print("  ", gamma, kind, nm, round(cj, 3), round(cc_, 3), round(kf, 2), flush=True)
    A.flush("cgmeq")


def age_means(kind, nm):
    """Exact age-specific mean adjustments for career exposure (natural log, income at ages 26-64), as used in the
    welfare calibration."""
    E = pd.concat([pd.read_csv(os.path.join(tr.OUT, f"ai_est_{b}.csv")) for b in ("hh", "dose")]).set_index("key")["coef"]
    p = E["sw.loss30.band.rise30"] / 100
    hpath = (-E["hh.band.path.2"], -E["hh.band.path.4"], -E["hh.band.path.6"])
    opath = (-E["hh.ord.path.2"], -E["hh.ord.path.4"], -E["hh.ord.path.6"])
    d = {"rec": hpath + (0.0,), "last": hpath + (hpath[2],), "ord": opath + (opath[2],)}[nm]
    nW = J.AR - J.A0
    sh = {"avg": J.AVG_SHARE, "high": J.HIGH_SHARE}[kind]
    _, _, mp, mt, _, _ = every_map(np.full(nW, p / 2 * sh), d)
    return {"units": "natural log (add to log income)", "first_income_age": J.A0 + 1, "last_income_age": J.AR - 1,
            "permanent_log_drift": [round(float(x), 8) for x in mp[:nW - 1]],
            "transitory_log_mean": [round(float(x), 8) for x in mt[:nW - 1]]}


def write_json():
    """The single writer of dataset/tech_jump_scenario.json: the jump parameters from output/ai_jump_spec.json
    (ai_jump.py) plus the cgm_equivalent block from output/ai_est_cgmeq.csv, with the CGM run's own provenance."""
    E = pd.read_csv(os.path.join(tr.OUT, "ai_est_cgmeq.csv")).set_index("key")["coef"]
    fn = os.path.join(J.ROOT, "dataset", "tech_jump_scenario.json")
    spec = json.load(open(os.path.join(tr.OUT, "ai_jump_spec.json")))
    prov = json.load(open(os.path.join(tr.OUT, "ai_blocks.json"))).get("cgmeq", {})
    blk = {"what": ("Normal (CGM) stand-in for the jump: extra shock variances (log units) and mean drops for a worker "
                    "whose industry has a large software rise, on top of the baseline s2_perm and s2_trans. Expected "
                    "income equals the jump's. Two uses: (1) incremental future-risk scenario: baseline_1969_2022 "
                    "variances + k x the extras below; (2) historical decomposition: the net_baseline_for_decomposition "
                    "variances (top level) + the extras. The net baseline removes the UNSCALED average-exposure "
                    "PSID-lasting extras; for another persistence path or a welfare-scaled decomposition, recompute it "
                    "(baseline minus that path's average-exposure extras, times k if scaled)."),
           "mean_adjustment_units": ("log points: 100 x minus the log of the level mean multiplier. Apply as "
                                     "exp(-x/100) on income (permanent drift: on permanent income each year; "
                                     "transitory: on current income in that year only)."),
           "variance_scale_applies_to": "extra variances only (never the baseline, never the mean drops)",
           "one_rise": {}, "average_exposure": {}, "high_exposure_career": {},
           "welfare_scale_factor": ("multiply the extra variances (permanent and transitory alike) by this for the CGM "
                                    "model to cost the same as the jump; risk aversion 5 and 10. The mean drops are "
                                    "NEVER scaled: they keep expected income equal to the jump's (centre each extra "
                                    "shock with the -sigma^2/2 adjustment on the scaled variance)."),
           "source": "tech_risk/scripts/ai_cgm_equiv.py, tech_risk/output/ai_est_cgmeq.csv"}
    for nm, lab in (("rec", "regained_after_six_years"), ("last", "psid_path_lasting"), ("ord", "ordinary_loss_path")):
        blk["one_rise"][lab] = {
            "permanent_shock_at_rise": {"extra_variance": round(float(E[f"cgmeq.once.{nm}.dvp"]), 6),
                                        "mean_drop_log_points": round(float(E[f"cgmeq.once.{nm}.mp"]), 4)},
            "transitory_years_1_2": {"extra_variance_per_year": round(float(E[f"cgmeq.once.{nm}.dvt12"]), 6),
                                     "mean_drop_log_points": round(float(E[f"cgmeq.once.{nm}.mt12"]), 4)},
            "transitory_years_3_4": {"extra_variance_per_year": round(float(E[f"cgmeq.once.{nm}.dvt34"]), 6),
                                     "mean_drop_log_points": round(float(E[f"cgmeq.once.{nm}.mt34"]), 4)},
            "transitory_years_5_6": {"extra_variance_per_year": round(float(E[f"cgmeq.once.{nm}.dvt56"]), 6),
                                     "mean_drop_log_points": round(float(E[f"cgmeq.once.{nm}.mt56"]), 4)},
            "welfare_scale_factor": {f"risk_aversion_{g}": round(float(E[f"cgmeq.g{g}.once.{nm}.scale"]), 2) for g in (5, 10)}}
        for kind, bk, sh in (("avg", "average_exposure", "share_of_worker_years_with_large_rise_1990_2022"),
                             ("high", "high_exposure_career", "high_exposure_share_of_windows")):
            blk[bk][lab] = {
                "extra_transitory_variance_per_year": round(float(E[f"cgmeq.{kind}.{nm}.dvt"]), 7),
                "extra_permanent_variance_per_year": round(float(E[f"cgmeq.{kind}.{nm}.dvp"]), 7),
                "transitory_mean_drop_log_points_ages_31_64": round(float(E[f"cgmeq.{kind}.{nm}.mt_ss"]), 4),
                "permanent_drift_log_points_per_year": round(float(E[f"cgmeq.{kind}.{nm}.mp_yr"]), 5),
                "cumulative_permanent_drop_by_64_log_points": round(float(E[f"cgmeq.{kind}.{nm}.mp_cum64"]), 3),
                "age_specific_means": age_means(kind, nm),
                "welfare_scale_factor": {f"risk_aversion_{g}": round(float(E[f"cgmeq.g{g}.{kind}.{nm}.scale"]), 2)
                                         for g in (5, 10)},
                "note": (f"annual hazard = half the per-rise probability x {sh} (top-level key) in each year from 25 to "
                         "63 with no jump under way. Mean drops are those of the jump (exact, from the jump chain): a transitory "
                         "mean drop each year (flat from about age 31; it builds up over the first six years from 25) "
                         "and a permanent drift that accumulates; age_specific_means gives the exact path used in the "
                         "welfare calibration")}
    blk["source_commit"] = prov.get("commit", "")
    blk["estimated_at"] = prov.get("at", "")
    blk["reading_the_means"] = ("Summary values are positive log points: permanent log drift per year = "
                                "-permanent_drift_log_points_per_year / 100. age_specific_means arrays are already "
                                "signed natural logs: use permanent_log_drift[i] as is, do not divide by 100 again.")
    spec["cgm_equivalent"] = blk
    json.dump(spec, open(fn, "w"), indent=1)


if __name__ == "__main__":
    if "--means" in sys.argv:
        means_only()
    elif "--json" not in sys.argv:
        main()
    if "--nojson" not in sys.argv:
        write_json()
