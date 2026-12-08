"""Extensions to tech_risk.py (Richard, 2026-12-03):

1. Upside risk: shares with large relative gains (+30 and +50 log points over two years) and upper percentiles.
2. Persistent worker characteristics: spec D adds person fixed effects (with year, age-band and education dummies),
   so the rank effect is identified from the same man's windows in industries of different intensity (mostly men
   who change industry, plus changes in their industry's rank); Ds is D among industry stayers only (same BEA
   industry at the interviews before and inside the window); E keeps A's controls and adds the man's own earnings
   history before the window (relative earnings at t-2, squared, and growth from t-2 to t); Dr is D plus the man's
   relative earnings at the start of the window (t) and its square, which shows that D's sign flip comes from
   within-person mean reversion of earnings levels.
3. The whole growth distribution: percentiles P5-P95 of two-year residual growth by tercile, and unconditional
   quantile (RIF) regressions (Firpo, Fortin and Lemieux 2009) of growth on the rank at the 5th, 10th, 25th, 50th,
   75th, 90th and 95th percentiles. A RIF coefficient is the effect of moving every worker's industry from the bottom
   to the top of the ranking on that percentile of the growth distribution, in log points.
4. Heterogeneity: spec A with the rank interacted with (a) the man's relative earnings tercile at t-2 (before the
   window), (b) whether he changed BEA industry between the interviews before (t-1) and inside (t+1) the window,
   (c) college degree, (d) age 25-39 vs 40-58.
5. Intensity changes: the change in the origin industry's intensity over the 10 years to t-2 (level(t-2) -
   level(t-12)), ranked within each year like the levels, used in place of the level for the tercile moments, shock
   variances, regressions and quantile regressions.

Usage: python3 -I tech_risk/scripts/extensions.py [PANEL_CSV]   (about 3 minutes)
Writes tech_risk/output/ext_*.csv (aggregate tables only).
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tech_risk as tr  # noqa: E402

QS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
GAIN = [0.2, 0.3, 0.5]
CHG_YEARS = 10
rng = np.random.default_rng(7)


def ols_v(y, X, cl):
    """OLS with cluster-robust covariance (two-way when cl = tr.clusters(D)); returns b, V, n, n_persons."""
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X, cl = y[ok], X[ok], cl[ok]
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    V, G = tr.cluster_vcov(X, e, XtX_inv, cl)
    return b, V, len(y), G


def demean(M, g):
    """Within-person transform of the columns of M (2-D array) by group codes g."""
    cnt = np.bincount(g)
    out = np.empty_like(M)
    for j in range(M.shape[1]):
        s = np.bincount(g, M[:, j])
        out[:, j] = M[:, j] - (s / cnt)[g]
    return out


def ranks_within_year(t, key, x):
    """Mid-point within-year rank of x (constant within key) over rows; ties share a rank."""
    D = pd.DataFrame({"t": t, "k": key, "x": x}).dropna()
    g = D.groupby(["t", "x"]).size().rename("n").reset_index().sort_values(["t", "x"])
    g["tot"] = g.groupby("t")["n"].transform("sum")
    g["below"] = g.groupby("t")["n"].cumsum() - g["n"]
    g["rank"] = (g["below"] + g["n"] / 2) / g["tot"]
    m = g.set_index(["t", "x"])["rank"]
    r = pd.Series(list(zip(t, x)), index=range(len(t))).map(m)
    return r.to_numpy(float)


def prepare():
    W, _ = tr.load(1)
    W = tr.residualize(W)
    W = tr.add_bins(W)
    G = tr.growth_panel(W)
    # one base for both margins: intensive (g known) and with exits (drop_half known); groups and change ranks are
    # computed on it so the two samples share them
    H = G[G["bin_rd_m2"].isin(tr.BINS) & (G["g"].notna() | G["drop_half"].notna())].copy().reset_index(drop=True)
    H["g_ann"] = H["g"] / 2 * 100
    for c in GAIN:
        H[f"gain{int(c * 100)}"] = (H["g"] >= c).astype(float).where(H["g"].notna())
    T = pd.read_csv(os.path.join(os.path.dirname(tr.TECH), "bea_tech_intensity.csv"),
                    usecols=["bea_code", "year", "rd_stock_share", "ict_stock_share"])
    T = tr.add_mix(T, ["rd_stock_share", "ict_stock_share"]).set_index(["bea_code", "year"])
    for m in ["rd", "ict"]:
        lv = T[tr.MEASURES[m]]
        a = pd.Series(list(zip(H["bea_code_m2"], H["t"] - 2)), index=H.index).map(lv)
        b = pd.Series(list(zip(H["bea_code_m2"], H["t"] - 2 - CHG_YEARS)), index=H.index).map(lv)
        H[f"chg_{m}"] = a - b
        H[f"rank_{m}chg_m2"] = ranks_within_year(H["t"].to_numpy(), H["bea_code_m2"].to_numpy(), H[f"chg_{m}"].to_numpy())
        H[f"bin_{m}chg_m2"] = pd.cut(H[f"rank_{m}chg_m2"], [-0.01, 1 / 3, 2 / 3, 1.01], labels=tr.BINS).astype(object)
        sd = H[f"chg_{m}"].std()
        H[f"z_{m}chg_m2"] = H[f"chg_{m}"] / sd
    # heterogeneity groups (all fixed before or at the start of the window, except switching)
    H["earn_grp"] = H.groupby("t")["r_m2"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=["bottom", "middle", "top"]).astype(object) if s.notna().sum() >= 3 else s)
    H["switch"] = np.where(H["bea_code_0"].isna() | H["bea_code_m2"].isna(), None,
                           np.where(H["bea_code_0"] == H["bea_code_m2"], "stayer", "switcher"))
    H["college"] = np.where(H["educ4_m2"].isna(), None, np.where(H["educ4_m2"] == "col", "college", "no college"))
    H["age_grp"] = np.where(H["age_0"] < 40, "25-39", "40-58")
    Gx = H[H["drop_half"].notna()].reset_index(drop=True)
    H = H[H["g"].notna()].reset_index(drop=True)
    return W, Gx, H


def controls(H, fe=None):
    parts = [tr.dummies(H["t"], "yr"), tr.dummies(H["age_band"], "age"), tr.dummies(H["educ4_m2"], "ed")]
    if fe == "group":
        parts.append(tr.dummies(H["industry_code_m2"], "ind"))
    if fe == "bea":
        parts.append(tr.dummies(H["bea_code_m2"], "bea"))
    return pd.concat(parts, axis=1).to_numpy()


def fit(y, x, H, spec):
    """Coefficient of x under spec A (controls), B (+16 groups), C (+BEA industry), D (person FE), Ds (person FE,
    industry stayers only), E (A + the man's earnings history before the window: relative earnings at t-2, its
    square, and his growth from t-2 to t)."""
    if spec == "Ds":
        keep = (H["switch"] == "stayer").to_numpy()
        return fit(y[keep], x[keep], H[keep].reset_index(drop=True), "D")
    cl = tr.clusters(H)
    if spec == "E":
        hist = np.column_stack([H["r_m2"].to_numpy(float), H["r_m2"].to_numpy(float) ** 2, H["d1"].to_numpy(float)])
        X = np.column_stack([np.ones(len(H)), x, hist, controls(H)])
        b, V, n, ng = ols_v(y, X, cl)
        return b[1], np.sqrt(V[1, 1]), n, ng
    if spec in ("D", "Dr"):
        extra = [] if spec == "D" else [H["r_0"].to_numpy(float), H["r_0"].to_numpy(float) ** 2]
        C = np.column_stack([x] + extra + [controls(H)])
        ok = np.isfinite(y) & np.isfinite(C).all(axis=1)
        pid = pd.factorize(cl[ok][:, 0])[0]
        multi = np.bincount(pid)[pid] > 1                     # singletons carry no within-person information
        yy, CC, cc = y[ok][multi], C[ok][multi], cl[ok][multi]
        g = pd.factorize(cc[:, 0])[0]
        Yd = demean(yy[:, None], g)[:, 0]
        Cd = demean(CC, g)
        b, V, n, ng = ols_v(Yd, Cd, cc)
        return b[0], np.sqrt(V[0, 0]), n, ng
    X = np.column_stack([np.ones(len(H)), x, controls(H, {"A": None, "B": "group", "C": "bea"}[spec])])
    b, V, n, ng = ols_v(y, X, cl)
    return b[1], np.sqrt(V[1, 1]), n, ng


def rif(g, q):
    """Recentered influence function of the q-quantile (Gaussian kernel density, Silverman bandwidth)."""
    qv = np.quantile(g, q)
    h = 1.06 * min(np.std(g), (np.quantile(g, .75) - np.quantile(g, .25)) / 1.34) * len(g) ** -0.2
    f = np.mean(np.exp(-0.5 * ((g - qv) / h) ** 2)) / (h * np.sqrt(2 * np.pi))
    return qv + (q - (g <= qv)) / f, qv, f


OUTCOMES = {"loss20": 100, "gain20": 100, "loss30": 100, "loss50": 100, "gain30": 100, "gain50": 100, "drop_half": 100, "sq": 1, "g_ann": 1}
XVARS = {"rd": ("rank_rd_m2", "z_rd_m2"), "ict": ("rank_ict_m2", "z_ict_m2"), "rdgo": ("rank_rdgo_m2", "z_rdgo_m2"),
         "swgo": ("rank_swgo_m2", "z_swgo_m2"),
         "rdchg": ("rank_rdchg_m2", "z_rdchg_m2"), "ictchg": ("rank_ictchg_m2", "z_ictchg_m2")}


def regressions(H, G):
    rows = []
    # drop_half lives on the sample with exits (Gx); the others on the intensive sample H
    Gx = G
    for oc, sc in OUTCOMES.items():
        D = Gx if oc == "drop_half" else H
        y = D[oc].to_numpy(float) * sc
        for m, (rk, z) in XVARS.items():
            for spec in ["A", "B", "C", "D", "Ds", "Dr", "E"]:
                x = D[z if spec == "C" else rk].to_numpy(float)
                b, se, n, ng = fit(y, x, D, spec)
                rows.append(dict(outcome=oc, measure=m, spec=spec, coef=b, se=se, n_obs=n, n_persons=ng,
                                 mean_y=np.nanmean(y)))
        print(f"  regressions {oc}", flush=True)
    return pd.DataFrame(rows)


def quantile_regs(H):
    rows = []
    g = H["g"].to_numpy(float)
    for q in QS:
        R, qv, f = rif(g, q)
        R = R * 100
        for m, (rk, _) in XVARS.items():
            for spec in ["A", "B", "D", "E"]:
                b, se, n, ng = fit(R, H[rk].to_numpy(float), H, spec)
                rows.append(dict(q=q, quantile_value=qv * 100, density=f, measure=m, spec=spec, coef=b, se=se, n_obs=n))
        print(f"  RIF q={q}", flush=True)
    # OLS mean for reference
    for m, (rk, _) in XVARS.items():
        b, se, n, ng = fit(g * 100, H[rk].to_numpy(float), H, "A")
        rows.append(dict(q="mean", measure=m, spec="A", coef=b, se=se, n_obs=n))
    return pd.DataFrame(rows)


def percentiles(H):
    def fn(D, w=None):
        x = D["g"].to_numpy()
        w = np.ones(len(x)) if w is None else w
        out = {f"p{int(q * 100)}": tr.wq(x, w, q) * 100 for q in QS}
        for k in ["loss20", "loss30", "loss50", "gain20", "gain30", "gain50"]:
            out[k] = (w * D[k].to_numpy()).sum() / w.sum() * 100
        out["mean"] = (w * x).sum() / w.sum() * 100
        return out
    rows = []
    for m in ["rd", "ict", "rdgo", "swgo", "rdchg", "ictchg"]:
        for pk, (a, b) in tr.PERIODS.items():
            P = H[H["t"].between(a, b)]
            for bn in tr.BINS:
                D = P[P[f"bin_{m}_m2"] == bn]
                if len(D) < 200:
                    continue
                rows.append(dict(measure=m, period=pk, bin=bn, n_obs=len(D), **tr.boot(D, fn, n=100)))
    return pd.DataFrame(rows)


def change_shocks(H, G):
    """Two-year moment shock variances and growth moments by intensity-change tercile."""
    S = H[H["d1"].notna()]
    rows = []
    for m in ["rdchg", "ictchg"]:
        for pk, (a, b) in tr.PERIODS.items():
            P = S[S["t"].between(a, b)]
            for bn in tr.BINS:
                D = P[P[f"bin_{m}_m2"] == bn]
                if len(D) < 200:
                    continue
                rows.append(dict(measure=m, period=pk, bin=bn, n_obs=len(D), **tr.boot(D, tr.shock_stats, n=100)))
    return pd.DataFrame(rows)


def heterogeneity(H, G):
    rows = []
    Gx = G
    for dim in ["earn_grp", "switch", "college", "age_grp"]:
        for oc, sc in OUTCOMES.items():
            if oc in ("loss50", "gain50"):
                continue
            D = Gx if oc == "drop_half" else H
            D = D[D[dim].notna()]
            levels = sorted(D[dim].unique(), key=lambda v: ["bottom", "middle", "top"].index(v) if v in ("bottom", "middle", "top") else 0)
            y = D[oc].to_numpy(float) * sc
            for m in ["rd", "ict", "rdgo", "swgo"]:
                rk = D[f"rank_{m}_m2"].to_numpy(float)
                inter = [rk * (D[dim] == lv).to_numpy(float) for lv in levels]
                mains = [(D[dim] == lv).to_numpy(float) for lv in levels[1:]]
                X = np.column_stack([np.ones(len(D))] + inter + mains + [controls(D)])
                b, V, n, ng = ols_v(y, X, tr.clusters(D))
                for i, lv in enumerate(levels):
                    grp = D[dim] == lv
                    diff = b[1 + i] - b[1]
                    dse = np.sqrt(V[1 + i, 1 + i] + V[1, 1] - 2 * V[1, 1 + i]) if i else np.nan
                    rows.append(dict(dim=dim, group=lv, outcome=oc, measure=m, coef=b[1 + i], se=np.sqrt(V[1 + i, 1 + i]),
                                     diff_vs_first=diff if i else np.nan, diff_se=dse, n_obs=int(grp.sum()),
                                     mean_y=np.nanmean(y[grp.to_numpy()])))
        print(f"  heterogeneity {dim}", flush=True)
    return pd.DataFrame(rows)


def main():
    W, G, H = prepare()          # G here = sample with exits (for drop_half)
    out = {"ext_percentiles": percentiles(H), "ext_quantile_regs": quantile_regs(H), "ext_regressions": regressions(H, G),
           "ext_change_shocks": change_shocks(H, G), "ext_heterogeneity": heterogeneity(H, G)}
    # what the change measure looks like: mean 10-year change by change tercile, and share switching
    s = []
    for m in ["rd", "ict"]:
        for bn in tr.BINS:
            D = H[H[f"bin_{m}chg_m2"] == bn]
            s.append(dict(measure=m, bin=bn, n_obs=len(D), mean_chg=D[f"chg_{m}"].mean() * 100,
                          p10_chg=D[f"chg_{m}"].quantile(.1) * 100, p90_chg=D[f"chg_{m}"].quantile(.9) * 100,
                          mean_level=D[tr.MEASURES[m] + "_m2"].mean() * 100))
    out["ext_change_summary"] = pd.DataFrame(s)
    out["ext_groups"] = pd.DataFrame([dict(dim=d, group=k, n_obs=v) for d in ["earn_grp", "switch", "college", "age_grp"]
                                      for k, v in H.groupby(d).size().items()])
    for k, v in out.items():
        v.to_csv(os.path.join(tr.OUT, f"{k}.csv"), index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
