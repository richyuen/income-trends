"""Checks added after the quantitative-analyst review of the report (2026-12-04).

1. Which industries carry the within-industry results? For spec C (R&D/sales level within BEA industry), the
   four-year rise in R&D/sales and the software/sales change from 1990: each industry's share of the identifying
   variation of the regressor (after the dummies), the effective number of industries (1 / sum of squared shares),
   leave-one-industry-out estimates, the estimate without the top one and top three industries, standard errors
   clustered by person and two-way, and a wild cluster bootstrap p-value (Rademacher weights by origin industry,
   null imposed; Cameron, Gelbach and Miller 2008). The cross-industry spec A is included for comparison.
   Also: a test that rises and falls have the same slope, and the software result with other split years.
   -> review_leverage.csv, review_loo.csv
2. Is there a gradient among industries that do R&D? Share of windows by R&D/sales level and the tercile cut-offs;
   outcomes for a "little or no R&D" group (under 0.1% of sales) and thirds of the rest; rank and log slopes among
   R&D-doing industries.  -> review_cuts.csv, review_doers.csv
3. The gap between the high and low third with its own bootstrap interval (the charts show an interval per third),
   and bootstrap standard errors for the decile shares.  -> review_gaps.csv, review_deciles.csv
4. Hours or pay? Two-year changes in log annual earnings split into log annual hours and log hourly earnings, by
   third: variances, covariance and the share with a 30+ log point fall in each part.  -> review_hours.csv

Usage: python3 -I tech_risk/scripts/review_checks.py [PANEL_CSV]   (about 6 minutes)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extensions as ex  # noqa: E402
import intensity_changes as ic  # noqa: E402
import tech_risk as tr  # noqa: E402

rng = np.random.default_rng(20261204)
N_WILD = 999
NEAR_ZERO = 0.001          # R&D under 0.1% of sales = "little or no R&D"


def out(rows, name):
    pd.DataFrame(rows).to_csv(os.path.join(tr.OUT, name), index=False, float_format="%.6g")
    print("wrote", name, flush=True)


# ------------------------------------------------------------------ 1. leverage, leave-one-out, wild bootstrap
def basis(Z):
    """Orthonormal basis of the column space of Z (drops collinear dummies)."""
    w, V = np.linalg.eigh(Z.T @ Z)
    keep = w > w.max() * 1e-10
    return Z @ (V[:, keep] / np.sqrt(w[keep]))


def fwl(y, x, Z):
    Q = basis(Z)
    M = lambda v: v - Q @ (Q.T @ v)
    return M(y), M(x), M


def one_coef(y, x, others, D, fe):
    """Coefficient of x with the other regressors and the dummies partialled out; SEs clustered by person, by
    industry, two-way; wild cluster bootstrap p-value by industry."""
    Z = np.column_stack([np.ones(len(D))] + others + [ex.controls(D, fe)])
    yt, xt, M = fwl(y, x, Z)
    sxx = xt @ xt
    b = xt @ yt / sxx
    e = yt - b * xt
    pid = pd.factorize(D["person_id"])[0]
    ind = pd.factorize(tr.ind_key(D))[0]
    both = pd.factorize(pd.Series(pid).astype(str) + "|" + pd.Series(ind).astype(str))[0]
    cv = lambda g, r: (np.bincount(g, xt * r) ** 2).sum() / sxx ** 2
    v_p, v_i, v_pi = cv(pid, e), cv(ind, e), cv(both, e)
    v_2 = v_p + v_i - v_pi
    if v_2 <= 0:
        v_2 = max(v_p, v_i)
    t_i = b / np.sqrt(v_i)
    # wild cluster bootstrap-t with the null imposed
    ur = yt                                    # y after Z only = restricted residual
    G = ind.max() + 1
    hits = 0
    for _ in range(N_WILD):
        w = rng.choice([-1.0, 1.0], G)[ind]
        ys = M(ur * w)
        bs = xt @ ys / sxx
        es = ys - bs * xt
        ts = bs / np.sqrt(cv(ind, es))
        hits += abs(ts) >= abs(t_i)
    share = pd.Series(xt ** 2).groupby(tr.ind_key(D)).sum() / sxx
    return dict(coef=b, se_person=np.sqrt(v_p), se_industry=np.sqrt(v_i), se_twoway=np.sqrt(v_2),
                p_wild=(hits + 1) / (N_WILD + 1), n_obs=len(D), n_industry=G), share.sort_values(ascending=False)


def quick(y, x, others, D, fe):
    Z = np.column_stack([np.ones(len(D))] + others + [ex.controls(D, fe)])
    X = np.column_stack([x, Z])
    b, V, n, _ = ex.ols_v(y, X, tr.clusters(D))
    b1, V1, _, _ = ex.ols_v(y, X, D["person_id"].to_numpy())
    return b[0], np.sqrt(V[0, 0]), np.sqrt(V1[0, 0]), n


def leverage_block(H, titles):
    S, P = ic.series()
    H = ic.attach_parts(ic.attach(H, S), P)
    defs = {}
    D = H[H["z_rdgo_m2"].notna()].reset_index(drop=True)
    defs["C: R&D/sales level within industry, per SD"] = (D, D["z_rdgo_m2"].to_numpy(float), [], "bea")
    D = H[H["rank_rdgo_m2"].notna()].reset_index(drop=True)
    defs["A: R&D/sales rank across industries"] = (D, D["rank_rdgo_m2"].to_numpy(float), [], None)
    D = H[H["rank_swgo_m2"].notna()].reset_index(drop=True)
    defs["A: software/sales rank across industries"] = (D, D["rank_swgo_m2"].to_numpy(float), [], None)
    D = H[H["rdgo_c4"].notna()].reset_index(drop=True)
    c4 = D["rdgo_c4"].to_numpy(float)
    defs["Four-year rise in R&D/sales, per point"] = (D, np.maximum(c4, 0), [np.minimum(c4, 0)], "bea")
    D = H[H["sw_c4"].notna()].reset_index(drop=True)
    c4, early = D["sw_c4"].to_numpy(float), (D["t"] < 1990).to_numpy(float)
    defs["Software/sales change from 1990, per point"] = (D, c4 * (1 - early), [c4 * early], "bea")
    lev, loo = [], []
    for name, (D, x, others, fe) in defs.items():
        y = D["loss30"].to_numpy(float) * 100
        full, share = one_coef(y, x, others, D, fe)
        eff = 1 / (share ** 2).sum()
        for rk, (code, sh) in enumerate(share.head(8).items(), 1):
            lev.append(dict(analysis=name, rank=rk, bea_code=code, bea_title=titles.get(code, code), share=sh, eff_n=eff))
        loo.append(dict(analysis=name, variant="all industries", **full, eff_n=eff))
        key = tr.ind_key(D)
        codes = list(share.index)

        def drop(cs, label):
            keep = ~np.isin(key, cs)
            Dk = D[keep].reset_index(drop=True)
            b, s2, sp, n = quick(y[keep], x[keep], [o[keep] for o in others], Dk, fe)
            loo.append(dict(analysis=name, variant=label, coef=b, se_twoway=s2, se_person=sp, n_obs=n))
            return b
        drop(codes[:1], "without the top industry")
        drop(codes[:3], "without the top three")
        bs = [drop([c], f"loo:{c}") for c in codes]
        loo.append(dict(analysis=name, variant="leave-one-out range", coef=min(bs), se_twoway=max(bs)))
        print(" ", name, round(full["coef"], 3), "eff n", round(eff, 1), "p wild", round(full["p_wild"], 3), flush=True)
    # rises vs falls: same slope?
    D = H[H["rdgo_c4"].notna()].reset_index(drop=True)
    c4 = D["rdgo_c4"].to_numpy(float)
    X = np.column_stack([np.maximum(c4, 0), np.minimum(c4, 0), np.ones(len(D)), ex.controls(D, "bea")])
    b, V, n, _ = ex.ols_v(D["loss30"].to_numpy(float) * 100, X, tr.clusters(D))
    d, sd = b[0] - b[1], np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1])
    loo.append(dict(analysis="Four-year rise in R&D/sales, per point", variant="rise minus fall slope", coef=d, se_twoway=sd, n_obs=n))
    # software: other split years
    D = H[H["sw_c4"].notna()].reset_index(drop=True)
    c4 = D["sw_c4"].to_numpy(float)
    for yr in (1980, 1985, 1990, 1995, 2000):
        early = (D["t"] < yr).to_numpy(float)
        X = np.column_stack([c4 * early, c4 * (1 - early), np.ones(len(D)), ex.controls(D, "bea")])
        b, V, n, _ = ex.ols_v(D["loss30"].to_numpy(float) * 100, X, tr.clusters(D))
        loo.append(dict(analysis="Software/sales change, split year", variant=f"before {yr}", coef=b[0], se_twoway=np.sqrt(V[0, 0]), n_obs=n))
        loo.append(dict(analysis="Software/sales change, split year", variant=f"from {yr}", coef=b[1], se_twoway=np.sqrt(V[1, 1]), n_obs=n))
    out(lev, "review_leverage.csv")
    out(loo, "review_loo.csv")


# ------------------------------------------------------------------ 2. R&D doers
def share_stats(cols):
    def fn(D, w=None):
        w = np.ones(len(D)) if w is None else w
        o = {}
        for c in cols:
            x = D[c].to_numpy(float)
            ok = np.isfinite(x)
            o[c] = (w[ok] * x[ok]).sum() / w[ok].sum()
        return o
    return fn


def doers_block(B):
    """B: base windows (intensive margin or with exits), men."""
    x = B["rd_go_m2"]
    cuts = []
    for pk, (a, b) in tr.PERIODS.items():
        P = B[B["t"].between(a, b) & B["g"].notna()]
        v = P["rd_go_m2"] * 100
        lo_hi = P.groupby("bin_rdgo_m2")["rd_go_m2"].agg(["min", "max", "median"]) * 100
        cuts.append(dict(period=pk, n_obs=len(P), share_zero=(v == 0).mean(), share_under_01=(v < 0.1).mean(),
                         share_under_05=(v < 0.5).mean(), share_1_plus=(v >= 1).mean(), median=v.median(),
                         low_max=lo_hi.loc["low", "max"], mid_min=lo_hi.loc["mid", "min"], mid_max=lo_hi.loc["mid", "max"],
                         high_min=lo_hi.loc["high", "min"], low_median=lo_hi.loc["low", "median"],
                         mid_median=lo_hi.loc["mid", "median"], high_median=lo_hi.loc["high", "median"]))
    out(cuts, "review_cuts.csv")
    # groups: little or no R&D, then thirds of the rest by within-year rank among doers
    B = B.copy()
    do = x >= NEAR_ZERO
    r = pd.Series(np.nan, index=B.index)
    r[do] = ex.ranks_within_year(B.loc[do, "t"].to_numpy(), B.loc[do, "bea_code_m2"].to_numpy(), B.loc[do, "rd_go_m2"].to_numpy())
    B["doer_rank"] = r
    B["grp"] = np.where(~do, "none", np.where(r <= 1 / 3, "d1", np.where(r <= 2 / 3, "d2", "d3")))
    rows = []
    fn = share_stats(["loss30", "gain30", "drop_half", "sq"])
    for pk, (a, b) in tr.PERIODS.items():
        for gname in ["none", "d1", "d2", "d3"]:
            D = B[(B["grp"] == gname) & B["t"].between(a, b)]
            st = tr.boot(D, fn)
            rows.append(dict(kind="group", period=pk, group=gname, n_obs=int(D["g"].notna().sum()),
                             mean_rdgo=D["rd_go_m2"].mean() * 100, **st))
    # slopes among doers (spec A controls)
    Dd = B[do & B["g"].notna()].reset_index(drop=True)
    for oc in ["loss30", "gain30", "sq"]:
        y = Dd[oc].to_numpy(float) * (1 if oc == "sq" else 100)
        for nm, v in [("rank among R&D-doing industries (0-1)", Dd["doer_rank"].to_numpy(float)),
                      ("log R&D/sales", np.log(Dd["rd_go_m2"].to_numpy(float)))]:
            for spec, fe in [("A", None), ("B", "group")]:
                b, s2, sp, n = quick(y, v, [], Dd, fe)
                rows.append(dict(kind="slope", period="all", group=nm, outcome=oc, spec=spec, coef=b, se=s2, n_obs=n))
    Da = B[B["g"].notna()].reset_index(drop=True)
    y = Da["loss30"].to_numpy(float) * 100
    b, s2, sp, n = quick(y, (Da["rd_go_m2"] >= NEAR_ZERO).to_numpy(float), [], Da, None)
    rows.append(dict(kind="slope", period="all", group="does R&D (0.1%+ of sales) vs little or none", outcome="loss30", spec="A", coef=b, se=s2, n_obs=n))
    out(rows, "review_doers.csv")


# ------------------------------------------------------------------ 3. gaps and decile SEs
def boot2(D, fn, n=tr.N_BOOT):
    est = fn(D, None)
    pid, pu = pd.factorize(D["person_id"])
    iid, iu = pd.factorize(tr.ind_key(D))
    draws = []
    for _ in range(n):
        w = rng.poisson(1.0, len(pu))[pid] * rng.poisson(1.0, len(iu))[iid].astype(float)
        draws.append(fn(D, w))
    dd = pd.DataFrame(draws)
    return est, dd.std(ddof=1), dd.quantile(0.025), dd.quantile(0.975)


def gaps_block(B):
    rows = []
    for m in ["rdgo", "rd", "ict", "swgo"]:
        for pk, (a, b) in tr.PERIODS.items():
            D = B[B["t"].between(a, b) & B[f"bin_{m}_m2"].isin(["low", "high"])].reset_index(drop=True)
            hi = (D[f"bin_{m}_m2"] == "high").to_numpy()
            cols = {c: D[c].to_numpy(float) for c in ["loss30", "gain30", "drop_half", "g", "d1"]}

            def fn(_, w=None):
                w = np.ones(len(D)) if w is None else w
                o = {}
                for c in ["loss30", "gain30", "drop_half"]:
                    v, ok = cols[c], np.isfinite(cols[c])
                    mean = lambda k: (w[ok & k] * v[ok & k]).sum() / w[ok & k].sum()
                    o[c] = (mean(hi) - mean(~hi)) * 100

                def shocks(k):
                    ok = k & np.isfinite(cols["g"]) & np.isfinite(cols["d1"])
                    ww, d1, d2 = w[ok], cols["d1"][ok], cols["g"][ok]
                    sw = ww.sum()
                    m1, m2 = (ww * d1).sum() / sw, (ww * d2).sum() / sw
                    v = 0.5 * ((ww * (d1 - m1) ** 2).sum() + (ww * (d2 - m2) ** 2).sum()) / sw
                    c = (ww * (d1 - m1) * (d2 - m2)).sum() / sw
                    return -c, (v + 2 * c) / 2
                th, ph = shocks(hi)
                tl, pl = shocks(~hi)
                o["s2_trans"], o["s2_perm"] = th - tl, ph - pl
                return o
            est, se, lo, up = boot2(D, fn)
            for k in est:
                rows.append(dict(measure=m, period=pk, outcome=k, gap=est[k], se=se[k], lo=lo[k], hi=up[k]))
        print("  gaps", m, flush=True)
    out(rows, "review_gaps.csv")
    rows = []
    fn = share_stats(["loss30", "gain30", "drop_half"])
    for m in ["rdgo", "rd", "ict", "swgo"]:
        dec = np.clip(np.ceil(B[f"rank_{m}_m2"] * 10), 1, 10)
        for d in range(1, 11):
            D = B[dec == d]
            st = tr.boot(D, fn)
            rows.append(dict(measure=m, decile=d, n_obs=int(D["g"].notna().sum()),
                             mean_intensity=D[f"{tr.MEASURES[m]}_m2"].mean() * 100, **st))
    out(rows, "review_deciles.csv")


# ------------------------------------------------------------------ 4. hours and hourly earnings
def hours_block(H):
    hrs = pd.read_csv(tr.PANEL, usecols=["person_id", "year", "annual_hours"])
    hrs = hrs.set_index(["person_id", "year"])["annual_hours"]
    h0 = pd.Series(list(zip(H["person_id"], H["t"])), index=H.index).map(hrs)
    h2 = pd.Series(list(zip(H["person_id"], H["t"] + 2)), index=H.index).map(hrs)
    ok = (h0 >= 100) & (h2 >= 100) & H["g_raw"].notna()
    D = H[ok].copy()
    D["dh"] = np.log(h2[ok]) - np.log(h0[ok])
    D["dw"] = D["g_raw"] - D["dh"]
    for c in ["dh", "dw", "g_raw"]:
        D[c + "_r"] = D[c] - D.groupby("t")[c].transform("mean")
    D["hloss"] = (D["dh_r"] <= -0.3).astype(float)
    D["wloss"] = (D["dw_r"] <= -0.3).astype(float)
    D["eloss"] = (D["g_raw_r"] <= -0.3).astype(float)

    def fn(X, w=None):
        w = np.ones(len(X)) if w is None else w
        sw = w.sum()
        a, b = X["dh_r"].to_numpy(), X["dw_r"].to_numpy()
        ma, mb = (w * a).sum() / sw, (w * b).sum() / sw
        return dict(var_hours=(w * (a - ma) ** 2).sum() / sw, var_wage=(w * (b - mb) ** 2).sum() / sw,
                    cov=(w * (a - ma) * (b - mb)).sum() / sw, hours_loss30=(w * X["hloss"].to_numpy()).sum() / sw,
                    wage_loss30=(w * X["wloss"].to_numpy()).sum() / sw, earn_loss30=(w * X["eloss"].to_numpy()).sum() / sw)
    rows = []
    for m in ["rdgo", "rd", "ict", "swgo"]:
        for bn in tr.BINS:
            X = D[D[f"bin_{m}_m2"] == bn]
            rows.append(dict(kind="third", measure=m, bin=bn, n_obs=len(X), share_of_windows=len(X) / (H[f"bin_{m}_m2"] == bn).sum(),
                             **tr.boot(X, fn)))
        Dm = D[D[f"rank_{m}_m2"].notna()].reset_index(drop=True)
        for oc in ["hloss", "wloss", "eloss"]:
            b, s2, sp, n = quick(Dm[oc].to_numpy(float) * 100, Dm[f"rank_{m}_m2"].to_numpy(float), [], Dm, None)
            rows.append(dict(kind="rankA", measure=m, bin=oc, coef=b, se=s2, n_obs=n, mean_y=Dm[oc].mean() * 100))
    out(rows, "review_hours.csv")


def main():
    W, Gx, H = ex.prepare()
    for D in (H, Gx):
        D["rd_go_m2"] = D["rd_go_m2"].astype(float)
    titles = pd.read_csv(os.path.join(os.path.dirname(tr.TECH), "bea_tech_intensity.csv"),
                         usecols=["bea_code", "bea_title"]).drop_duplicates("bea_code").set_index("bea_code")["bea_title"].to_dict()
    B = pd.concat([H, Gx[~Gx.set_index(["person_id", "t"]).index.isin(H.set_index(["person_id", "t"]).index)]],
                  ignore_index=True)
    only = os.environ.get("ONLY", "")
    if not only or "lev" in only:
        leverage_block(H, titles)
    if not only or "doers" in only:
        doers_block(B)
    if not only or "gaps" in only:
        gaps_block(B)
    if not only or "hours" in only:
        hours_block(H)


if __name__ == "__main__":
    main()
