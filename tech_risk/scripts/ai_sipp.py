"""Replication of the large-loss result for software rises in the SIPP (follow-up to the PSID-CPS reconciliation,
2026-12-09). Unlike the matched March CPS, SIPP panels follow people who move, and industry is recorded every wave, so
the industry held BEFORE the earnings window is known.

Data: sipp/data/sipp_py_*.parquet (person-year annual earnings within panel; panels 1996, 2001, 2004, 2008, 2014,
2018-2022). Men 25-60 at the start of the window, full-year records (12 months) in every year used, annual earnings
(TPEARN summed, all jobs and business) of at least $2,000 of 1992 in both window years, CPI-U.
Relative earnings: log real earnings minus a year-specific cubic in age (all panels pooled by calendar year).
Origin industry: main job (largest annual earnings) in the year before the window (t-1); private wage and salary
(new design class of worker 5-6, old design 1-2), not self-employed. Census 1990 IND (1996, 2001 panels) and 2002 IND
(2004, 2008) go through the Census crosswalk to Census 2000 codes; 2012 and 2017 IND use the PSID crosswalk's 2012
codes directly (2017 codes that changed are left unmatched); then the PSID's BEA crosswalk (largest-weight industry).
Exposure: software/sales rise over t-2 to t in the origin industry (as in the PSID and the CPS tests).
Window: two-year change t -> t+2 (main; needs four years of a panel: t-1 .. t+2), one-year t -> t+1 (needs three).
Variants: origin = main job in year t (needs t .. t+2), imputed earnings dropped, women.
Regression: rise and fall slopes (windows from 1990), industry, year, panel, age-band and education dummies; SEs
clustered by person and industry; wild bootstrap by industry for the main estimate.

Usage: python3 -I tech_risk/scripts/ai_sipp.py  -> tech_risk/output/ai_est_sipp.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ai_changes as A  # noqa: E402
import ai_cps as CP  # noqa: E402
import ai_review as RV  # noqa: E402
import intensity_changes as ic  # noqa: E402
import tech_risk as tr  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
SIPPD = os.path.join(ROOT, "sipp", "data")
put = A.put
COLS = ["panel", "design", "pid", "year", "full_year", "earn_tot", "imp_share", "age", "sex", "educ4", "main_ind",
        "main_cls", "main_se", "ind_vintage", "state", "months_obs", "months_emp"]


def load():
    fs = sorted(glob.glob(os.path.join(SIPPD, "sipp_py_*.parquet")))
    P = pd.concat([pd.read_parquet(f, columns=COLS) for f in fs], ignore_index=True)
    P["panel"] = P["panel"].astype(int)
    P["year"] = P["year"].astype(int)
    cpi = pd.read_csv(tr.CPI).set_index("year")["cpi_u_2025"]
    floor = 2000.0 / cpi.loc[1992]
    P["e"] = P["earn_tot"] / P["year"].map(cpi)
    P["ok"] = (P["full_year"] == True) & (P["e"] >= floor) & P["age"].between(23, 64)  # noqa: E712
    # industry -> BEA
    m90, m02, m07 = CP.code_maps()
    bm = CP.bea_maps()
    ind = pd.to_numeric(P["main_ind"], errors="coerce")
    v = P["ind_vintage"].astype(str)
    c00 = np.where(v.str.contains("1990"), ind.map(m90), np.where(v.str.contains("2002"), ind.map(m02), np.nan))
    b00 = pd.Series(c00, index=P.index).map(lambda x: bm["census2000"].get(int(x)) if np.isfinite(x) else None)
    b12 = ind.map(lambda x: bm["census2012"].get(int(x)) if np.isfinite(x) else None)
    P["bea"] = np.where(v.str.contains("1990|2002"), b00, b12)
    P["private_ws"] = np.where(P["design"] == "new", P["main_cls"].isin([5, 6]), P["main_cls"].isin([1, 2])) \
        & ~P["main_se"].fillna(False).astype(bool)
    put("sipp.ind_mapped", float(pd.Series(P["bea"]).notna()[ind.notna()].mean() * 100), k=1)
    # relative log earnings by calendar year
    P["r"] = np.nan
    S = P[P["ok"]]
    for y, idx in S.groupby("year").groups.items():
        Q = P.loc[idx]
        a = (Q["age"].to_numpy(float) - 40) / 10
        X = np.column_stack([a ** p for p in range(4)])
        ly = np.log(Q["e"].to_numpy(float))
        b, *_ = np.linalg.lstsq(X, ly, rcond=None)
        P.loc[idx, "r"] = ly - X @ b
    return P


def windows(P, h, origin_lag):
    K = ["panel", "pid"]
    cols = ["r", "ok", "age", "educ4", "bea", "private_ws", "imp_share", "sex", "state", "main_ind"]
    base = P[K + ["year"] + cols]
    G = base.rename(columns={c: f"{c}_0" for c in cols})
    for k, s in [(h, "e"), (-origin_lag, "o")]:
        if s == "o" and origin_lag == 0:
            continue
        B = base.copy()
        B["year"] -= k
        G = G.merge(B.rename(columns={c: f"{c}_{s}" for c in cols}), on=K + ["year"], how="inner")
    if origin_lag == 0:
        for c in cols:
            G[f"{c}_o"] = G[f"{c}_0"]
    G["t"] = G["year"]
    ok = G["ok_0"] & G["ok_e"] & G["age_0"].between(25, 60) & G["private_ws_o"].astype(bool) & G["bea_o"].notna()
    G = G[ok].copy()
    Sx, _ = ic.series()
    at = lambda k: pd.Series(list(zip(G["bea_o"], G["t"] + k)), index=G.index).map(Sx["sw"])
    G["dx"] = at(0) - at(-2)
    G = G[G["dx"].notna() & ~G["bea_o"].isin(["GOV", "HH"]) & (G["t"] >= 1990)].copy()
    G["g"] = G["r_e"] - G["r_0"]
    G["loss30"] = (G["g"] <= -0.3).astype(float) * 100
    G["gain30"] = (G["g"] >= 0.3).astype(float) * 100
    G["g_ann"] = G["g"] * 100 / h
    G["imputed"] = (G["imp_share_0"].fillna(0) > 0) | (G["imp_share_e"].fillna(0) > 0)
    G["moved"] = G["state_0"].notna() & G["state_e"].notna() & (G["state_0"] != G["state_e"])
    G["switch"] = G["bea_e"].astype(str) != G["bea_o"].astype(str)
    # helpers' column names
    G["person_id"] = G["panel"].astype(str) + "_" + G["pid"].astype(str)
    G["bea_code_m2"], G["industry_code_m2"], G["educ4_m2"] = G["bea_o"], G["main_ind_o"], G["educ4_0"]
    G["age_band"] = (G["age_0"] // 5 * 5).astype(int)
    return G.reset_index(drop=True)


def run(key, D, boot=False, outcomes=("loss30", "gain30", "g_ann")):
    D = D.reset_index(drop=True)
    x = D["dx"].to_numpy(float)
    pan = pd.get_dummies(D["panel"], prefix="pn", drop_first=True).to_numpy(float)
    extra = [pan[:, j] for j in range(pan.shape[1])]
    for oc in outcomes:
        y = D[oc].to_numpy(float)
        A.est(f"{key}.{oc}", D, y, [np.maximum(x, 0), np.minimum(x, 0)], boot=(boot and oc == "loss30"), extra=extra)
        big = (x >= A.BIG).astype(float)
        b, V, n = A.reg(D, y, [big, np.minimum(x, 0)] + extra)
        put(f"{key}.{oc}.big", b[0], np.sqrt(V[0, 0]), n=int(big.sum()))
    put(f"{key}.n_ind", D["bea_o"].nunique(), k=0)
    put(f"{key}.share_big", float((x >= A.BIG).mean() * 100), k=1)


# panels whose design keeps (nearly) the full sample through t+2, and their usable window start years
ATTR_T = {1996: [1997], 2008: [2010], 2014: [2014], 2018: [2018], 2020: [2020], 2021: [2021], 2022: [2022]}


def attrition(P):
    """Who leaves before t+2, and did they show signs of a loss first? Universe: men 25-60 with a full-year record
    and earnings above the floor in year t, origin industry (main job in t-1) private wage and salary with a BEA code,
    in panels whose design runs through t+2 (ATTR_T). Outcomes (x 100): left = no full-year record at t+2 (gone
    entirely, or a part-year record: left the survey during t+2); low = full-year record at t+2 below the floor;
    signal = in year t+1, annualised real earnings 30+ log points below year t, or a month without a job; left with
    signal; and 'loss or left after a loss signal' = large loss among the men in a window, or left with a signal."""
    men = P[P["sex"] == 1].copy()
    men["ann"] = men["e"] * 12 / men["months_obs"].where(men["months_obs"] > 0)
    K = ["panel", "pid"]
    cols = ["r", "ok", "age", "educ4", "bea", "private_ws", "main_ind", "full_year", "ann", "months_obs", "months_emp", "e"]
    base = men[K + ["year"] + cols]
    G = base.rename(columns={c: f"{c}_0" for c in cols})
    for k, sfx in [(-1, "o"), (1, "1"), (2, "2")]:
        B = base.copy()
        B["year"] -= k
        G = G.merge(B.rename(columns={c: f"{c}_{sfx}" for c in cols}), on=K + ["year"], how="left")
    G["t"] = G["year"]
    sel = G.apply(lambda r: r["t"] in ATTR_T.get(int(r["panel"]), []), axis=1)
    G = G[sel & G["ok_0"].astype(bool) & G["age_0"].between(25, 60) & G["private_ws_o"].fillna(False).astype(bool)
          & G["bea_o"].notna()].copy()
    Sx, _ = ic.series()
    at = lambda k: pd.Series(list(zip(G["bea_o"], G["t"] + k)), index=G.index).map(Sx["sw"])
    G["dx"] = at(0) - at(-2)
    G = G[G["dx"].notna() & ~G["bea_o"].isin(["GOV", "HH"])].copy()
    full2 = G["full_year_2"].fillna(False).astype(bool)
    G["in_window"] = full2 & G["ok_2"].fillna(False).astype(bool)
    G["left"] = ~full2
    G["low"] = full2 & ~G["ok_2"].fillna(False).astype(bool)
    has1 = G["months_obs_1"].fillna(0) > 0
    drop1 = np.log((G["ann_1"] / G["ann_0"]).where(G["ann_1"] > 0)) <= -0.3
    nojob1 = G["months_emp_1"].fillna(0) < G["months_obs_1"].fillna(0)
    G["signal"] = has1 & (drop1.fillna(False) | nojob1)
    G["left_signal"] = G["left"] & G["signal"]
    G["no_t1"] = G["left"] & ~has1
    G["g"] = G["r_2"] - G["r_0"]
    G["loss30w"] = G["in_window"] & (G["g"] <= -0.3)
    G["loss_or_left"] = G["loss30w"] | G["left_signal"]
    G["worst"] = G["loss30w"] | G["left_signal"] | G["no_t1"]          # bound: every man who vanished counted as a loss
    G["person_id"] = G["panel"].astype(str) + "_" + G["pid"].astype(str)
    G["bea_code_m2"], G["industry_code_m2"], G["educ4_m2"] = G["bea_o"], G["main_ind_o"], G["educ4_0"]
    G["age_band"] = (G["age_0"] // 5 * 5).astype(int)
    D = G.reset_index(drop=True)
    x = D["dx"].to_numpy(float)
    pan = pd.get_dummies(D["panel"], drop_first=True).to_numpy(float)
    ex = [pan[:, j] for j in range(pan.shape[1])]
    put("sipp.attr.n", len(D), k=0)
    for oc in ["left", "low", "signal", "left_signal", "no_t1", "loss30w", "loss_or_left", "worst"]:
        y = D[oc].to_numpy(float) * 100
        b, V, n = A.reg(D, y, [np.maximum(x, 0), np.minimum(x, 0)] + ex)
        put(f"sipp.attr.{oc}", b[0], np.sqrt(V[0, 0]), n=n, mean=float(y.mean()))
        big = (x >= A.BIG).astype(float)
        b, V, _ = A.reg(D, y, [big, np.minimum(x, 0)] + ex)
        put(f"sipp.attr.{oc}.big", b[0], np.sqrt(V[0, 0]), n=int(big.sum()))
    # among leavers: how often a loss signal, and among stayers
    put("sipp.attr.signal_if_left", float(D.loc[D["left"] & (D["months_obs_1"].fillna(0) > 0), "signal"].mean() * 100), k=1)
    put("sipp.attr.signal_if_stay", float(D.loc[~D["left"], "signal"].mean() * 100), k=1)
    put("sipp.attr.loss_if_stay", float(D.loc[D["in_window"], "loss30w"].mean() * 100), k=1)
    # does a loss signal in t+1 predict leaving? (unconditional share difference)
    hs = D["months_obs_1"].fillna(0) > 0
    put("sipp.attr.left_if_signal", float(D.loc[hs & D["signal"], "left"].mean() * 100), k=1)
    put("sipp.attr.left_if_nosignal", float(D.loc[hs & ~D["signal"], "left"].mean() * 100), k=1)


def main():
    os.makedirs(A.DL, exist_ok=True)
    P = load()
    men = P[P["sex"] == 1]
    W2 = windows(men, 2, 1)
    run("sipp.main", W2, boot=True)
    put("sipp.main.moved_share", float(W2["moved"].mean() * 100), k=1)
    put("sipp.main.switch_share", float(W2["switch"].mean() * 100), k=1)
    for pn, g in W2.groupby("panel"):
        put(f"sipp.main.n_panel{pn}", len(g), k=0)
    run("sipp.noimp", W2[~W2["imputed"]], outcomes=("loss30",))
    run("sipp.movers_kept_only_stayers", W2[~W2["moved"]], outcomes=("loss30",))
    run("sipp.h1", W2[W2["t"] <= 2005], outcomes=("loss30",))
    run("sipp.h2", W2[W2["t"] >= 2006], outcomes=("loss30",))
    run("sipp.orig_t", windows(men, 2, 0), outcomes=("loss30",))
    run("sipp.one_year", windows(men, 1, 1), outcomes=("loss30",))
    run("sipp.one_year_orig_t", windows(men, 1, 0), outcomes=("loss30",))
    run("sipp.women", windows(P[P["sex"] == 2], 2, 1), outcomes=("loss30",))
    attrition(P)
    A.flush("sipp")
    RV.stamp("ai_sipp.py")


if __name__ == "__main__":
    main()
