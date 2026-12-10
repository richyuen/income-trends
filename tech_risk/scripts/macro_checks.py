"""Checks asked for in the macro practitioner review.

1. Cyclicality: does the R&D gap widen when unemployment rises? Spec A (and E) plus rank x (change in the national
   unemployment rate over the window, t to t+2, demeaned); the main effect of the cycle is absorbed by the year
   dummies. Also loss shares and Kelley skewness by third in windows with rising unemployment (+0.5 points or more)
   and the rest, with two-way bootstrap SEs.
3. Confounders: spec A with controls for manufacturing, industry union density (Hirsch-Macpherson-Even, by BEA
   industry and year; 1983 values before 1983), and the industry's wage premium (leave-one-out mean relative
   earnings of other sample men in the origin industry and year); all at the origin (t-2). Plus A within and outside
   manufacturing.
4. Model-ready moments by third: one-year growth moments 1968-1995 (annual PSID) for skewness and kurtosis.

Usage: UNRATE_CSV=path python3 -I tech_risk/scripts/macro_checks.py [PANEL_CSV]
  UNRATE_CSV = FRED UNRATE monthly csv (observation_date, UNRATE).
Outputs tech_risk/output/cyc_*.csv, conf_*.csv, oneyear_moments.csv, unrate_annual.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extensions as ex  # noqa: E402
import tech_risk as tr  # noqa: E402

OUTC = {"loss30": 100, "gain30": 100, "drop_half": 100, "sq": 1, "g_ann": 1}
MEAS = ["rdgo", "rd", "ict", "swgo"]
rng = np.random.default_rng(20261205)


def wq(x, w, q):
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = (np.cumsum(w) - w / 2) / w.sum()
    return np.interp(q, c, x)


def tail_stats(D, w=None):
    g = D["g"].to_numpy()
    w = np.ones(len(g)) if w is None else w.astype(float)
    p10, p50, p90 = (wq(g, w, q) for q in (0.1, 0.5, 0.9))
    return dict(loss30=(w * (g <= -0.3)).sum() / w.sum() * 100, gain30=(w * (g >= 0.3)).sum() / w.sum() * 100,
                kelley=(p90 - 2 * p50 + p10) / (p90 - p10), p10=p10, p90=p90)


# ------------------------------------------------------------------ data
def attach(D, W, U, ur):
    D = D.copy()
    D["dU"] = D["t"].map(lambda t: ur.get(t + 2, np.nan) - ur.get(t, np.nan))
    D["manuf"] = pd.Series(tr.ind_key(D), index=D.index).str.startswith("3").astype(float)
    yr = D["t"].sub(2).clip(1983, U["year"].max())
    U = tr.add_mix(U, ["union_mem"])
    um = U.set_index(["bea_code", "year"])["union_mem"]
    D["union"] = pd.Series(list(zip(D["bea_code_m2"], yr)), index=D.index).map(um)
    D["union"] = D["union"].fillna(D["bea_code_m2"].map(U.groupby("bea_code")["union_mem"].mean()))
    # leave-one-out industry-year mean relative earnings (other sample men), at t-2
    S = W[W["ok"] & W["bea_code"].notna() & W["r"].notna()][["person_id", "year", "bea_code", "r"]]
    agg = S.groupby(["bea_code", "year"])["r"].agg(["sum", "count"])
    S = S.join(agg, on=["bea_code", "year"])
    S["prem"] = ((S["sum"] - S["r"]) / (S["count"] - 1)).where(S["count"] >= 5)
    pm = S.set_index(["person_id", "year"])["prem"]
    D["prem"] = pd.Series(list(zip(D["person_id"], D["t"] - 2)), index=D.index).map(pm)
    return D


def reg(y, cols, D, extra=None, fe=None):
    X = np.column_stack([np.ones(len(D))] + cols + ([] if extra is None else extra) + [ex.controls(D, fe)])
    b, se, n, _ = tr.ols_cluster(y, X, tr.clusters(D))
    return b, se, n


def hist(D):
    return [D["r_m2"].to_numpy(float), D["r_m2"].to_numpy(float) ** 2, D["d1"].to_numpy(float)]


# ------------------------------------------------------------------ 1. cyclicality
def cyclicality(H, Gx):
    rows = []
    for oc, sc in OUTC.items():
        D0 = Gx if oc == "drop_half" else H
        for samp, keep in [("all windows", D0["dU"].notna()), ("excl. 2018-20", D0["dU"].notna() & (D0["t"] != 2018))]:
            D = D0[keep].reset_index(drop=True)
            y = D[oc].to_numpy(float) * sc
            du = D["dU"].to_numpy(float) - D["dU"].mean()
            for m in MEAS:
                x = D[f"rank_{m}_m2"].to_numpy(float)
                for spec in ["A", "E"]:
                    b, se, n = reg(y, [x, x * du], D, hist(D) if spec == "E" else None)
                    rows.append(dict(sample=samp, outcome=oc, measure=m, spec=spec, rank=b[1], rank_se=se[1],
                                     rank_x_dU=b[2], rank_x_dU_se=se[2], n_obs=n, mean_dU=D["dU"].mean(),
                                     sd_dU=D["dU"].std(), mean_y=np.nanmean(y)))
        print(f"  cyc {oc}", flush=True)
    R = pd.DataFrame(rows)
    # tercile tails in rising-unemployment windows and the rest
    T = []
    for m in MEAS:
        for state, cond in [("rising unemployment", H["dU"] >= 0.5), ("other windows", H["dU"] < 0.5)]:
            for bn in tr.BINS:
                D = H[cond & (H[f"bin_{m}_m2"] == bn)].reset_index(drop=True)
                T.append(dict(measure=m, state=state, bin=bn, n_obs=len(D), **tr.boot(D, tail_stats)))
    return R, pd.DataFrame(T)


# ------------------------------------------------------------------ 3. confounders
def confounders(H, Gx):
    rows = []
    for oc, sc in OUTC.items():
        D0 = Gx if oc == "drop_half" else H
        D = D0[D0[["union", "prem"]].notna().all(axis=1)].reset_index(drop=True)
        y = D[oc].to_numpy(float) * sc
        man, un, pr = D["manuf"].to_numpy(float), D["union"].to_numpy(float) * 10, D["prem"].to_numpy(float) * 10
        for m in MEAS:
            x = D[f"rank_{m}_m2"].to_numpy(float)
            specs = [("A", [], None, None), ("A + manufacturing", [man], None, None), ("A + union", [un], None, None),
                     ("A + wage premium", [pr], None, None), ("A + all three", [man, un, pr], None, None),
                     ("B + all three", [un, pr], None, "group"), ("E + all three", [man, un, pr], hist(D), None)]
            for name, ctl, h, fe in specs:
                b, se, n = reg(y, [x] + ctl, D, h, fe)
                r = dict(outcome=oc, measure=m, spec=name, coef=b[1], se=se[1], n_obs=n, mean_y=np.nanmean(y))
                if name == "A + all three":
                    r.update(manuf=b[2], manuf_se=se[2], union10=b[3], union10_se=se[3], prem10=b[4], prem10_se=se[4])
                rows.append(r)
            for name, keep in [("A, manufacturing only", man == 1), ("A, outside manufacturing", man == 0)]:
                Dk = D[keep].reset_index(drop=True)
                b, se, n = reg(y[keep], [x[keep]], Dk)
                rows.append(dict(outcome=oc, measure=m, spec=name, coef=b[1], se=se[1], n_obs=n,
                                 mean_y=np.nanmean(y[keep])))
        print(f"  conf {oc}", flush=True)
    C = pd.DataFrame(rows)
    # how the three confounders line up with R&D/sales: means by third
    S = H[H[["union", "prem"]].notna().all(axis=1)]
    M = pd.concat([S.groupby(f"bin_{m}_m2")[["manuf", "union", "prem"]].mean().reset_index()
                   .rename(columns={f"bin_{m}_m2": "bin"}).assign(measure=m) for m in ("rdgo", "swgo")])
    corr = S[["rank_swgo_m2", "rank_rdgo_m2", "rank_rd_m2", "manuf", "union", "prem"]].corr().round(3)
    return C, M, corr


# ------------------------------------------------------------------ 4. one-year moments, annual PSID
def oneyear(W):
    K = ["person_id", "year"]
    A = W[W["year"] <= 1996][K + ["r", "ok"] + [f"bin_{m}" for m in MEAS]]
    B = A[K + ["r", "ok"]].copy()
    B["year"] -= 1
    O = A[K + [f"bin_{m}" for m in MEAS]].copy()
    O["year"] += 1                                     # origin: row t-1 (the job at the interview in year t)
    D = A[K + ["r", "ok"]].merge(B, on=K, suffixes=("", "_p1")).merge(O, on=K, how="left")
    D = D[D["ok"] & D["ok_p1"].fillna(False).astype(bool) & D["year"].between(1968, 1995)].copy()
    D["g"] = D["r_p1"] - D["r"]
    rows = []
    for m in MEAS:
        for bn in tr.BINS + ["gov"]:
            g = D.loc[D[f"bin_{m}"] == bn, "g"].dropna()
            if len(g) < 200:
                continue
            p10, p50, p90 = g.quantile([0.1, 0.5, 0.9])
            z = (g - g.mean()) / g.std()
            rows.append(dict(measure=m, bin=bn, n_obs=len(g), sd1=g.std(), skew1=(z ** 3).mean(),
                             kurt1=(z ** 4).mean(), kelley1=(p90 - 2 * p50 + p10) / (p90 - p10),
                             loss30_1=(g <= -0.3).mean() * 100, gain30_1=(g >= 0.3).mean() * 100))
    return pd.DataFrame(rows)


def main(unrate_csv):
    u = pd.read_csv(unrate_csv)
    u["year"] = pd.to_datetime(u["observation_date"]).dt.year
    ur = u.groupby("year")["UNRATE"].mean()
    ur[ur.index <= 2025].round(3).rename("unrate").to_csv(os.path.join(tr.OUT, "unrate_annual.csv"))
    ur = ur.to_dict()
    U = pd.read_csv(os.path.join(tr.OUT, "union_density_bea.csv"))
    W, Gx, H = ex.prepare()
    H, Gx = attach(H, W, U, ur), attach(Gx, W, U, ur)
    R, T = cyclicality(H, Gx)
    R.to_csv(os.path.join(tr.OUT, "cyc_regressions.csv"), index=False, float_format="%.6g")
    T.to_csv(os.path.join(tr.OUT, "cyc_terciles.csv"), index=False, float_format="%.6g")
    C, M, corr = confounders(H, Gx)
    C.to_csv(os.path.join(tr.OUT, "conf_regressions.csv"), index=False, float_format="%.6g")
    M.to_csv(os.path.join(tr.OUT, "conf_by_third.csv"), index=False, float_format="%.6g")
    corr.to_csv(os.path.join(tr.OUT, "conf_correlations.csv"), float_format="%.4g")
    oneyear(W).to_csv(os.path.join(tr.OUT, "oneyear_moments.csv"), index=False, float_format="%.6g")


if __name__ == "__main__":
    main(os.environ["UNRATE_CSV"])
