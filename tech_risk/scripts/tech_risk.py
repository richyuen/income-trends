"""Technology intensity of the industry and labor earnings risk, PSID worker panel 1967-2022.

Question (Richard, 2026-12-03): do workers in more technology-intensive industries see different average earnings
growth, earnings dispersion, downside risk and permanent/transitory shock variances?

Data: /mnt/project-files/psid/worker_panel.csv (heads and spouses, earnings years 1967-1996 annual, 1998-2022
biennial, 2025 CPI-U dollars) merged on (bea_code, year) with psid/tech/tech_intensity_bea.csv.

Sample (main): SRC men aged 25-60, earnings at or above $2,000 in 1992 dollars (the project's floor, about $4,600 in
2025 dollars), unweighted as in CGM and the rest of this repo. Women are a robustness run.

Technology intensity: R&D share of the industry's fixed-asset net stock (rd_stock_share; R&D, mostly manufacturing,
pharma, software, professional services) and ICT share (ict_stock_share; computers, communications equipment,
software; information, finance, business services). rd_go (R&D / gross output) is the main measure in the report; the stock share is the robustness check; sw_go
(software investment / gross output) is a comparison measure. Because
intensity rises over time, industries are ranked within each year: each BEA industry gets the mid-point percentile of
its sample workers in that year's intensity distribution (0 = least intensive, 1 = most), and terciles of that rank
(low / mid / high, about a third of private-sector workers each). Government and private households have no
intensity and are kept as a separate reference group.

Timing: industry describes the main job at the interview of survey year t+1 (earnings year t). For earnings growth
from t to t+2 the origin industry is the row of earnings year t-2 (job at the interview of t-1), so it is measured
before the growth window and the same way in the annual (to 1996) and biennial (from 1998) eras. Two-year growth
is used throughout so the two eras are comparable.

Residual log earnings r = log y minus a year-specific cubic in age (OLS of log y on year dummies x (1, a, a^2, a^3)).

Outputs (aggregate tables only, tech_risk/output/):
  intensity_by_year.csv   mean intensity of sample workers and tercile cut-offs by year
  bin_industries.csv      the BEA industries in each tercile, by period (worker-year counts)
  growth_moments.csv      2-year growth moments by tercile x period x measure x sex: mean raw and residual growth,
                          SD, P10/P50/P90, Kelley skewness, kurtosis, large-loss shares (intensive margin), and the
                          share whose earnings at t+2 fall below half of t incl. zero (with exits), bootstrap SEs
  growth_by_decile.csv    the same moments by decile of the within-year intensity rank (pooled years)
  growth_by_year.csv      the same headline moments by tercile and year (R&D and ICT, men)
  dispersion.csv          cross-sectional SD and P90-P10 of residual log earnings by tercile x period, and by year
  shocks_moments.csv      permanent / transitory variances from the 2-year moment estimator by tercile x period:
                          s2_trans = -Cov(d1, d2), s2_perm (annual) = (Var(d) + 2 Cov(d1, d2)) / 2, with
                          d1 = r_t - r_{t-2}, d2 = r_{t+2} - r_t and tercile from the industry of t-2
  shocks_cs.csv           CGM / Carroll-Samwick variances (extend/scripts/incproc.cs_variances) by the person's
                          modal tercile in the period
  regressions.csv         person-level OLS (clustered by person) of growth, squared growth and large-loss
                          indicators on the within-year intensity rank, with year, age and education controls,
                          plus 16-group industry fixed effects, and BEA-industry fixed effects (within-industry
                          change of the intensity level over time)

Usage: python3 -I tech_risk/scripts/tech_risk.py [PANEL_CSV]   (about 2 minutes)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "extend", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "psid", "scripts"))
import incproc as ip  # noqa: E402
from bea_mix import add_mix, add_mix_series, mix_table  # noqa: E402,F401

# Workers whose PSID code spans several BEA industries carry a mixed pseudo-industry (psid/scripts/bea_mix.py, e.g.
# M70-717) whose intensity is the weighted mean of its members'. Any BEA-level series matched to workers goes through
# add_mix / add_mix_series first. For industry groupings (clusters, sectors, leave-one-out) a mix counts as its
# largest member (ties: first code), MAIN below.
MIX = mix_table()
MAIN = MIX.drop_duplicates("mix_code").set_index("mix_code")["bea_code"].to_dict()

OUT = os.path.join(ROOT, "tech_risk", "output")
PANEL = sys.argv[1] if len(sys.argv) > 1 else "/mnt/project-files/psid/worker_panel.csv"
TECH = os.path.join(ROOT, "psid", "tech", "tech_intensity_bea.csv")
CPI = os.path.join(ROOT, "cpi", "data", "price_indexes_annual.csv")

MEASURES = {"rd": "rd_stock_share", "ict": "ict_stock_share", "rdgo": "rd_go", "swgo": "sw_go"}
PERIODS = {"1967-1985": (1967, 1985), "1986-1999": (1986, 1999), "2000-2022": (2000, 2022), "all": (1967, 2022)}
BINS = ["low", "mid", "high"]
AGE = (25, 60)
N_BOOT = 200
LOSS = [-0.2, -0.3, -0.5]               # residual 2-year log changes counted as large losses
rng = np.random.default_rng(20261203)


def period_of(year):
    for k, (a, b) in PERIODS.items():
        if k != "all" and a <= year <= b:
            return k
    return None


# ------------------------------------------------------------------ data
def load(sex):
    cols = ["person_id", "year", "sex", "sample", "age", "labor_earnings", "education_years", "industry_code",
            "bea_code", "bea_split", "role"]
    W = pd.read_csv(PANEL, usecols=cols, low_memory=False)
    cpi = pd.read_csv(CPI).set_index("year")["cpi_u_2025"]
    floor = 2000.0 / cpi.loc[1992]               # $2,000 of 1992 in 2025 dollars
    W = W[(W["sample"] == "SRC") & (W["sex"] == sex)].copy()
    T = pd.read_csv(TECH, usecols=["bea_code", "year"] + list(MEASURES.values()))
    W = W.merge(T, on=["bea_code", "year"], how="left", validate="m:1")
    W["educ4"] = pd.cut(W["education_years"], [-1, 11, 12, 15, 99], labels=["lt_hs", "hs", "some_col", "col"])
    W["gov"] = W["bea_code"].isin(["GOV", "HH"])
    W["ok"] = W["age"].between(*AGE) & (W["labor_earnings"] >= floor)
    W["logy"] = np.log(W["labor_earnings"].where(W["ok"]))
    return W, floor


def residualize(W):
    """r = log y - year-specific cubic in age, fitted on the analysis sample."""
    S = W[W["ok"]]
    a = (S["age"].to_numpy(float) - 40) / 10
    yrs = np.sort(S["year"].unique())
    yi = np.searchsorted(yrs, S["year"].to_numpy())
    X = np.zeros((len(S), 4 * len(yrs)))
    for p in range(4):
        X[np.arange(len(S)), yi * 4 + p] = a ** p
    b, *_ = np.linalg.lstsq(X, S["logy"].to_numpy(), rcond=None)
    W["r"] = np.nan
    W.loc[S.index, "r"] = S["logy"].to_numpy() - X @ b
    return W


def ranks(W, var):
    """Within-year mid-point percentile rank of each BEA industry's intensity among sample workers (private)."""
    S = W[W["ok"] & W[var].notna() & ~W["gov"]]
    g = S.groupby(["year", "bea_code"]).agg(n=("person_id", "size"), x=(var, "first")).reset_index()
    g = g.sort_values(["year", "x", "bea_code"])
    g["tot"] = g.groupby("year")["n"].transform("sum")
    # ties in intensity (e.g. zero R&D industries) share one rank
    t = g.groupby(["year", "x"])["n"].sum().rename("nt").reset_index()
    t["below"] = t.groupby("year")["nt"].cumsum() - t["nt"]
    g = g.merge(t, on=["year", "x"])
    g["rank"] = (g["below"] + g["nt"] / 2) / g["tot"]
    return g.set_index(["year", "bea_code"])["rank"]


def add_bins(W):
    for m, var in MEASURES.items():
        rk = ranks(W, var)
        W[f"rank_{m}"] = pd.Series(list(zip(W["year"], W["bea_code"])), index=W.index).map(rk)
        W[f"bin_{m}"] = pd.cut(W[f"rank_{m}"], [-0.01, 1 / 3, 2 / 3, 1.01], labels=BINS).astype(object)
        W.loc[W["gov"], f"bin_{m}"] = "gov"
        # intensity level standardized over all private worker-years (for the within-industry regressions)
        S = W[W["ok"] & ~W["gov"]][var]
        W[f"z_{m}"] = (W[var] - S.mean()) / S.std()
    return W


def growth_panel(W):
    """One row per person and middle year t with earnings rows at t-2, t, t+2. Origin = row t-2."""
    K = ["person_id", "year"]
    keep = ["r", "logy", "labor_earnings", "ok", "age", "educ4", "industry_code", "bea_code", "gov"] + \
           [f"{p}_{m}" for m in MEASURES for p in ("rank", "bin", "z")] + list(MEASURES.values())
    base = W[K + keep]
    G = base.rename(columns={c: f"{c}_0" for c in keep})
    for k, s in [(-2, "m2"), (2, "p2")]:
        B = base.copy()
        B["year"] = B["year"] - k
        G = G.merge(B.rename(columns={c: f"{c}_{s}" for c in keep}), on=K, how="left")
    G["t"] = G["year"]
    G["period"] = G["t"].map(period_of)
    # intensive margin: in sample (age, floor) at t and t+2
    G["g"] = G["r_p2"] - G["r_0"]                     # residual 2-year growth
    G["g_raw"] = G["logy_p2"] - G["logy_0"]
    G["d1"] = G["r_0"] - G["r_m2"]
    G["sq"] = G["g"] ** 2
    for c in LOSS:
        G[f"loss{int(-c * 100)}"] = (G["g"] <= c).astype(float).where(G["g"].notna())
    # with exits: earned >= floor at t, aged <= 58, earnings known at t+2 (any value, incl. 0)
    ext = G["ok_0"].fillna(False).astype(bool) & (G["age_0"] <= AGE[1] - 2) & G["labor_earnings_p2"].notna()
    G["drop_half"] = (G["labor_earnings_p2"] < 0.5 * G["labor_earnings_0"]).astype(float).where(ext)
    G["age_band"] = (G["age_0"] // 5 * 5).astype("Int64")
    return G


# ------------------------------------------------------------------ moments with person-bootstrap SEs
def wq(x, w, q):
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w) - 0.5 * w
    return np.interp(q * w.sum(), c, x)


def growth_stats(D, w=None):
    g, raw = D["g"].to_numpy(), D["g_raw"].to_numpy()
    w = np.ones(len(g)) if w is None else w
    sw = w.sum()
    m = (w * g).sum() / sw
    v = (w * (g - m) ** 2).sum() / sw
    p10, p50, p90 = (wq(g, w, q) for q in (0.1, 0.5, 0.9))
    out = dict(mean_raw=(w * raw).sum() / sw / 2, mean_resid=m / 2, sd=np.sqrt(v), p10=p10, p50=p50, p90=p90,
               p90_p50=p90 - p50, p50_p10=p50 - p10,
               kelley=((p90 - p50) - (p50 - p10)) / (p90 - p10),
               skew=(w * (g - m) ** 3).sum() / sw / v ** 1.5, kurt=(w * (g - m) ** 4).sum() / sw / v ** 2)
    for c in LOSS:
        k = f"loss{int(-c * 100)}"
        out[k] = (w * D[k].to_numpy()).sum() / sw
    return out


def boot(D, fn, n=N_BOOT):
    """Point estimate and SEs from a two-way Poisson(1) bootstrap: each draw weights a row by the product of an
    independent Poisson(1) weight for its man and one for its origin industry (pigeonhole bootstrap, Owen 2007;
    Menzel 2021), so the SEs allow for both repeated windows of a man and shocks shared within an industry. Cells
    with fewer than 10 industries (government, private households) resample men only."""
    est = fn(D, None)
    pid, pu = pd.factorize(D["person_id"])
    iid, iu = pd.factorize(ind_key(D))
    two = len(iu) >= 10      # government/households: too few industry codes to resample, persons only
    draws = []
    for _ in range(n):
        w = rng.poisson(1.0, len(pu))[pid].astype(float)
        if two:
            w = w * rng.poisson(1.0, len(iu))[iid]
        if w.sum() == 0:
            continue
        draws.append(fn(D, w))
    se = pd.DataFrame(draws).std(ddof=1)
    return {**est, **{f"{k}_se": se[k] for k in est}}


def drop_stats(D, w=None):
    x = D["drop_half"].to_numpy()
    w = np.ones(len(x)) if w is None else w
    return dict(drop_half=(w * x).sum() / w.sum())


def shock_stats(D, w=None):
    d1, d2 = D["d1"].to_numpy(), D["g"].to_numpy()
    w = np.ones(len(d1)) if w is None else w
    sw = w.sum()
    m1, m2 = (w * d1).sum() / sw, (w * d2).sum() / sw
    v = 0.5 * ((w * (d1 - m1) ** 2).sum() + (w * (d2 - m2) ** 2).sum()) / sw
    c = (w * (d1 - m1) * (d2 - m2)).sum() / sw
    return dict(var_d2yr=v, cov_d1d2=c, s2_trans=-c, s2_perm=(v + 2 * c) / 2)


def by_bins(G, m, sex, cond, fn, per_periods=PERIODS):
    rows = []
    for pk, (a, b) in per_periods.items():
        P = G[G["t"].between(a, b) & cond]
        for bn in BINS + ["gov"]:
            D = P[P[f"bin_{m}_m2"] == bn]
            if D["person_id"].nunique() < 50:
                continue
            rows.append(dict(sex=sex, measure=m, period=pk, bin=bn, n_obs=len(D), n_persons=D["person_id"].nunique(),
                             **boot(D, fn)))
    return rows


# ------------------------------------------------------------------ OLS with person-clustered SEs
def ind_key(D):
    """Industry cluster key for a window: origin BEA industry, else the origin PSID industry code (government and
    private households have no BEA code)."""
    b = D["bea_code_m2"].astype(object).where(D["bea_code_m2"].notna())
    b = b.map(lambda c: MAIN.get(c, c))
    return b.astype(str).where(b.notna(), "i" + D["industry_code_m2"].astype(str)).to_numpy()


def clusters(D):
    """Two-way cluster ids (person, origin industry), as an n x 2 object array."""
    return np.column_stack([D["person_id"].to_numpy().astype(object), ind_key(D)])


def _meat(Xe, cl):
    codes = pd.factorize(cl)[0]
    S = np.zeros((codes.max() + 1, Xe.shape[1]))
    np.add.at(S, codes, Xe)
    return S.T @ S, codes.max() + 1


def cluster_vcov(X, e, XtX_inv, cl):
    """Cluster-robust covariance. cl 1-D: one-way. cl n x 2: two-way (Cameron, Gelbach and Miller 2011),
    V = V1 + V2 - V12, each with its own small-sample factor; if the result is not positive on the diagonal the
    larger one-way variance is used for that element. Returns V and the number of first-dimension clusters."""
    n, k = X.shape
    Xe = X * e[:, None]
    adj = lambda G: G / (G - 1) * (n - 1) / (n - k)
    if cl.ndim == 1:
        M, G = _meat(Xe, cl)
        return XtX_inv @ M @ XtX_inv * adj(G), G
    M1, G1 = _meat(Xe, cl[:, 0])
    M2, G2 = _meat(Xe, cl[:, 1])
    M12, G12 = _meat(Xe, np.char.add(cl[:, 0].astype(str), "|" + cl[:, 1].astype(str)))
    V1 = XtX_inv @ M1 @ XtX_inv * adj(G1)
    V2 = XtX_inv @ M2 @ XtX_inv * adj(G2)
    V = V1 + V2 - XtX_inv @ M12 @ XtX_inv * adj(G12)
    d = np.diag(V).copy()
    bad = d <= 0
    if bad.any():
        idx = np.where(bad)[0]
        V[idx, idx] = np.maximum(np.diag(V1), np.diag(V2))[idx]
    return V, G1


def ols_cluster(y, X, cl):
    """OLS with cluster-robust SEs; cl is person ids (one-way) or clusters(D) (two-way person and industry)."""
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X, cl = y[ok], X[ok], cl[ok]
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    V, G = cluster_vcov(X, e, XtX_inv, cl)
    return b, np.sqrt(np.diag(V)), len(y), G


def dummies(s, prefix):
    d = pd.get_dummies(s.astype(str), prefix=prefix, dtype=float)
    return d.iloc[:, 1:]


def regressions(G, sex):
    """Outcomes on the origin industry's intensity. Specs:
      A  within-year rank (0-1), controls: year, 5-year age band, education (4) dummies
      B  A + 16-group industry dummies (identification from BEA industries within groups)
      C  intensity level (z-score), BEA-industry dummies + controls (within-industry change over time)
      P  A by period (rank x period interactions with period dummies)
      J  A with R&D and ICT ranks together
    """
    outcomes = {"g_ann": "Residual growth, % a year", "g_raw_ann": "Raw growth, % a year", "sq": "Squared growth",
                "loss30": "Loss of 30+ log pts", "drop_half": "Earnings halve (incl. exits)"}
    H = G[(G["bin_rd_m2"].isin(BINS))].copy()
    H["g_ann"] = H["g"] / 2 * 100
    H["g_raw_ann"] = H["g_raw"] / 2 * 100
    base_c = pd.concat([dummies(H["t"], "yr"), dummies(H["age_band"], "age"), dummies(H["educ4_m2"], "ed")], axis=1)
    rows = []
    for oc, olab in outcomes.items():
        y = H[oc].to_numpy(float)
        if oc == "drop_half":
            y = y * 100
        if oc == "loss30":
            y = y * 100
        cl = clusters(H)
        for m in ["rd", "ict", "rdgo", "swgo"]:
            rk = H[f"rank_{m}_m2"].to_numpy(float)[:, None]
            specs = {"A": np.column_stack([np.ones(len(H)), rk, base_c.to_numpy()]),
                     "B": np.column_stack([np.ones(len(H)), rk, base_c.to_numpy(),
                                           dummies(H["industry_code_m2"], "ind").to_numpy()])}
            z = H[f"z_{m}_m2"].to_numpy(float)[:, None]
            specs["C"] = np.column_stack([np.ones(len(H)), z, base_c.to_numpy(), dummies(H["bea_code_m2"], "bea").to_numpy()])
            for sp, X in specs.items():
                b, se, n, ng = ols_cluster(y, X, cl)
                rows.append(dict(sex=sex, outcome=oc, outcome_label=olab, measure=m, spec=sp, term="rank" if sp != "C" else "z",
                                 coef=b[1], se=se[1], n_obs=n, n_persons=ng, mean_y=np.nanmean(y)))
            # by period
            per = H["period"].to_numpy()
            pks = [k for k in PERIODS if k != "all"]
            cols = [(per == k).astype(float) * rk[:, 0] for k in pks]
            X = np.column_stack(cols + [dummies(H["period"], "per").to_numpy(), np.ones(len(H)), base_c.to_numpy()])
            b, se, n, ng = ols_cluster(y, X, cl)
            for i, k in enumerate(pks):
                rows.append(dict(sex=sex, outcome=oc, outcome_label=olab, measure=m, spec="P", term=f"rank_{k}",
                                 coef=b[i], se=se[i], n_obs=n, n_persons=ng, mean_y=np.nanmean(y)))
        X = np.column_stack([np.ones(len(H)), H["rank_rd_m2"].to_numpy(float), H["rank_ict_m2"].to_numpy(float),
                             base_c.to_numpy()])
        b, se, n, ng = ols_cluster(y, X, cl)
        for i, m in [(1, "rd"), (2, "ict")]:
            rows.append(dict(sex=sex, outcome=oc, outcome_label=olab, measure=m, spec="J", term="rank", coef=b[i],
                             se=se[i], n_obs=n, n_persons=ng, mean_y=np.nanmean(y)))
        # J with R&D / sales instead of the stock share (term "rank_with_rdgo" for the ICT coefficient)
        X = np.column_stack([np.ones(len(H)), H["rank_rdgo_m2"].to_numpy(float), H["rank_ict_m2"].to_numpy(float),
                             base_c.to_numpy()])
        b, se, n, ng = ols_cluster(y, X, cl)
        for i, m, tm in [(1, "rdgo", "rank"), (2, "ict", "rank_with_rdgo")]:
            rows.append(dict(sex=sex, outcome=oc, outcome_label=olab, measure=m, spec="J", term=tm, coef=b[i],
                             se=se[i], n_obs=n, n_persons=ng, mean_y=np.nanmean(y)))
        # J with R&D / sales and software / sales together (terms "rank_with_swgo" for R&D/sales, "rank_with_rdgo"
        # for software/sales): is the R&D/sales gradient specific to R&D?
        X = np.column_stack([np.ones(len(H)), H["rank_rdgo_m2"].to_numpy(float), H["rank_swgo_m2"].to_numpy(float),
                             base_c.to_numpy()])
        b, se, n, ng = ols_cluster(y, X, cl)
        for i, m, tm in [(1, "rdgo", "rank_with_swgo"), (2, "swgo", "rank_with_rdgo")]:
            rows.append(dict(sex=sex, outcome=oc, outcome_label=olab, measure=m, spec="J", term=tm, coef=b[i],
                             se=se[i], n_obs=n, n_persons=ng, mean_y=np.nanmean(y)))
    return rows


# ------------------------------------------------------------------ main
def run_sex(sex, full=True):
    W, floor = load(sex)
    W = residualize(W)
    W = add_bins(W)
    G = growth_panel(W)
    tag = {1: "men", 2: "women"}[sex]
    out = {}
    intensive = G["g"].notna()
    ext = G["drop_half"].notna()
    shock = G["g"].notna() & G["d1"].notna()
    meas = ["rd", "ict", "rdgo", "swgo"]
    gm, sm = [], []
    for m in meas:
        rows = by_bins(G, m, tag, intensive, growth_stats)
        drows = {(r["period"], r["bin"]): r for r in by_bins(G, m, tag, ext, drop_stats)}
        for r in rows:
            d = drows.get((r["period"], r["bin"]), {})
            r.update(drop_half=d.get("drop_half"), drop_half_se=d.get("drop_half_se"), n_obs_ext=d.get("n_obs"))
        gm += rows
        sm += by_bins(G, m, tag, shock, shock_stats)
        print(f"  {tag} {m} moments done", flush=True)
    out["growth_moments"] = pd.DataFrame(gm)
    out["shocks_moments"] = pd.DataFrame(sm)

    # cross-sectional dispersion of residual log earnings (industry of the same row)
    disp = []
    S = W[W["ok"]]
    for m in meas:
        for pk, (a, b) in PERIODS.items():
            P = S[S["year"].between(a, b)]
            for bn, D in P.groupby(f"bin_{m}"):
                # remove year means within bin so the period SD is a within-year dispersion
                rr = D["r"] - D.groupby("year")["r"].transform("mean")
                disp.append(dict(sex=tag, measure=m, period=pk, bin=bn, n_obs=len(D), sd=rr.std(),
                                 p90_p10=np.quantile(rr, 0.9) - np.quantile(rr, 0.1),
                                 p50_p10=np.quantile(rr, 0.5) - np.quantile(rr, 0.1),
                                 p90_p50=np.quantile(rr, 0.9) - np.quantile(rr, 0.5),
                                 rel_level=D["r"].mean()))
        if m in ("rd", "ict", "rdgo", "swgo"):
            for (yr, bn), D in S.groupby(["year", f"bin_{m}"]):
                disp.append(dict(sex=tag, measure=m, period=f"y{yr}", bin=bn, n_obs=len(D), sd=D["r"].std(),
                                 p90_p10=np.quantile(D["r"], 0.9) - np.quantile(D["r"], 0.1), rel_level=D["r"].mean()))
    out["dispersion"] = pd.DataFrame(disp)

    if not full:
        return out, W, G

    # headline growth moments by year (no bootstrap)
    gy = []
    for m in ["rd", "ict", "rdgo", "swgo"]:
        for (t, bn), D in G[intensive].groupby(["t", f"bin_{m}_m2"]):
            if len(D) >= 40:
                gy.append(dict(sex=tag, measure=m, t=t, bin=bn, n_obs=len(D), **growth_stats(D)))
    out["growth_by_year"] = pd.DataFrame(gy)

    # binned by within-year rank decile (pooled 1967-2022), private sector
    dec = []
    for m in ["rd", "ict", "rdgo", "swgo"]:
        H = G[intensive & G[f"rank_{m}_m2"].notna()]
        Hx = G[ext & G[f"rank_{m}_m2"].notna()]
        for d in range(10):
            D = H[(H[f"rank_{m}_m2"] * 10).clip(upper=9.999).astype(int) == d]
            Dx = Hx[(Hx[f"rank_{m}_m2"] * 10).clip(upper=9.999).astype(int) == d]
            dec.append(dict(sex=tag, measure=m, decile=d + 1, n_obs=len(D), mean_rank=D[f"rank_{m}_m2"].mean(),
                            drop_half=Dx["drop_half"].mean(), gain30=(D["g"] >= 0.3).mean(),
                            gain50=(D["g"] >= 0.5).mean(), **growth_stats(D)))
    out["growth_by_decile"] = pd.DataFrame(dec)

    # CGM / Carroll-Samwick by modal tercile
    cs = []
    for m in ["rd", "ict", "rdgo", "swgo"]:
        for pk, (a, b) in PERIODS.items():
            P = S[S["year"].between(a, b) & S[f"bin_{m}"].notna()]
            mode = P.groupby(["person_id", f"bin_{m}"]).size().rename("n").reset_index() \
                    .sort_values(["person_id", "n"]).groupby("person_id").tail(1).set_index("person_id")[f"bin_{m}"]
            P = P.assign(mbin=P["person_id"].map(mode))
            for bn, D in P.groupby("mbin"):
                res, V = ip.cs_variances(D, D["r"], unit="person_id", time="year", max_d=10 if pk != "all" else 20,
                                         n_boot=100)
                if res:
                    cs.append(dict(sex=tag, measure=m, period=pk, bin=bn, n_persons=D["person_id"].nunique(),
                                   **{k: v for k, v in res.items()}))
    out["shocks_cs"] = pd.DataFrame(cs)
    print(f"  {tag} CS done", flush=True)

    # intensity by year and tercile members
    iy = []
    for yr, D in S[~S["gov"]].groupby("year"):
        row = dict(sex=tag, year=yr, n_private=len(D), share_gov=S[S["year"] == yr]["gov"].mean())
        for m, var in MEASURES.items():
            x = D[var].dropna()
            row[f"mean_{m}"] = x.mean()
            row[f"p50_{m}"] = x.median()
            for bn in BINS:
                row[f"mean_{m}_{bn}"] = D.loc[D[f"bin_{m}"] == bn, var].mean()
                row[f"share_{m}_{bn}"] = (D[f"bin_{m}"] == bn).mean()
        iy.append(row)
    out["intensity_by_year"] = pd.DataFrame(iy)
    T = pd.read_csv(TECH, usecols=["bea_code", "bea_title"]).drop_duplicates("bea_code").set_index("bea_code")["bea_title"]
    bi = []
    for m in ["rd", "ict", "rdgo", "swgo"]:
        for pk, (a, b) in PERIODS.items():
            P = S[S["year"].between(a, b) & ~S["gov"]]
            c = P.groupby(["bea_code", f"bin_{m}"]).size().rename("n").reset_index()
            c["share_of_bin"] = c["n"] / c.groupby(f"bin_{m}")["n"].transform("sum")
            c = c.rename(columns={f"bin_{m}": "bin"}).assign(measure=m, period=pk)
            c["bea_title"] = c["bea_code"].map(T)
            c["mean_intensity"] = c["bea_code"].map(P.groupby("bea_code")[MEASURES[m]].mean())
            bi.append(c)
    out["bin_industries"] = pd.concat(bi)
    out["regressions"] = pd.DataFrame(regressions(G, tag))
    print(f"  {tag} regressions done", flush=True)
    return out, W, G


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {}
    men, W, G = run_sex(1, full=True)
    women, _, _ = run_sex(2, full=False)
    for k, v in men.items():
        if k in women:
            v = pd.concat([v, women[k]], ignore_index=True)
        v.to_csv(os.path.join(OUT, f"{k}.csv"), index=False, float_format="%.6g")
    # sample summary
    S = W[W["ok"]]
    pd.DataFrame([dict(sex="men", rows=len(S), persons=S["person_id"].nunique(),
                       growth_obs=int(G["g"].notna().sum()), shock_obs=int((G["g"].notna() & G["d1"].notna()).sum()),
                       with_rd_bin=int(G["bin_rd_m2"].isin(BINS).sum()))]).to_csv(
        os.path.join(OUT, "sample.csv"), index=False)


if __name__ == "__main__":
    main()
