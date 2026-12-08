"""What happens to workers' earnings risk when their industry's technology intensity rises?

All regressions compare the same BEA industry with itself over time: dummies for each origin BEA industry and each
year, plus age-band and education dummies (as spec C), two-way clustered by person and origin industry. The origin
industry is fixed before the window (row t-2), so the intensity path is that of the industry the man was in.

Measures (BEA, origin industry):
  rdgo   R&D investment / gross output (the report's main measure)
  sw     software investment / gross output (the closest BEA series to AI adoption spending)
  ict    ICT share of the net capital stock
  rd     R&D share of the net capital stock
Changes are in percentage points (of sales, or of capital).

1. Timing: four consecutive two-year changes in one regression, x(t-2)-x(t-4) [lag], x(t)-x(t-2) [just before],
   x(t+2)-x(t) [during the window], x(t+4)-x(t+2) [after: placebo].
2. Rises vs falls: the four-year change x(t+2)-x(t-2) split into its positive and negative parts.
3. Surges (event study): each industry's largest four-year rise (end year J, 1971-2016); industries whose largest rise
   is in the top quarter are "surge" industries. Windows of surge industries get dummies for event time k = t - J in
   bins; the bin k in [-6,-4] is the reference. Other industries are controls.
4. Who is affected: the positive part of the four-year change interacted with groups (education, age, earnings
   third two years before, industry stayers vs switchers).
5. By period: the four-year change before and from 1990.
6. Sales check: is a rise in R&D/sales (software/sales) a rise in spending or a fall in sales?

Usage: python3 -I tech_risk/scripts/intensity_changes.py [PANEL_CSV] -> tech_risk/output/ic_*.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extensions as ex  # noqa: E402
import tech_risk as tr  # noqa: E402

OUTC = {"loss30": 100, "gain30": 100, "drop_half": 100, "sq": 1, "g_ann": 1, "loss20": 100}
MEAS = ["rdgo", "sw", "ict", "rd"]
EBINS = [(-99, -11, "k<=-11"), (-10, -7, "-10..-7"), (-6, -4, "ref"), (-3, -1, "-3..-1"), (0, 2, "0..2"),
         (3, 5, "3..5"), (6, 8, "6..8"), (9, 12, "9..12"), (13, 99, "k>=13")]


def series():
    d = pd.read_csv(os.path.join(os.path.dirname(tr.TECH), "bea_tech_intensity.csv"))
    d["grp"] = d["go_group"].fillna(d["bea_code"]).astype(str)
    swg = d.groupby(["grp", "year"])["sw_inv"].transform("sum")
    d["sw"] = np.where(d["go"].notna(), d["sw_inv"] / d["go"], swg / d["go_den"])
    d["rdgo"], d["ict"], d["rd"] = d["rd_go"], d["ict_stock_share"], d["rd_stock_share"]
    S = d.set_index(["bea_code", "year"])[MEAS] * 100          # percentage points
    # parts of the ratios, for the sales-growth check: log gross output (the denominator line) and log spending
    swn = np.where(d["go"].notna(), d["sw_inv"], swg)
    P = pd.DataFrame(dict(lgo=np.log(d["go_den"].where(d["go_den"] > 0)),
                          lrd=np.log(d["rd_go_num"].where(d["rd_go_num"] > 0)),
                          lsw=np.log(pd.Series(swn, index=d.index).where(lambda x: x > 0))))
    P.index = pd.MultiIndex.from_frame(d[["bea_code", "year"]])
    return tr.add_mix_series(S), tr.add_mix_series(P)      # + mixed pseudo-industries (weighted means)


def attach(D, S):
    D = D.copy()
    ind = D["bea_code_m2"]
    for m in MEAS:
        lv = S[m]
        at = {k: pd.Series(list(zip(ind, D["t"] + k)), index=D.index).map(lv) for k in (-4, -2, 0, 2, 4)}
        D[f"{m}_L2"] = at[-2] - at[-4]
        D[f"{m}_L0"] = at[0] - at[-2]
        D[f"{m}_D"] = at[2] - at[0]
        D[f"{m}_F"] = at[4] - at[2]
        D[f"{m}_c4"] = at[2] - at[-2]
    return D


def attach_parts(D, P):
    D = D.copy()
    ind = D["bea_code_m2"]
    for c in ["lgo", "lrd", "lsw"]:
        a = pd.Series(list(zip(ind, D["t"] + 2)), index=D.index).map(P[c])
        b = pd.Series(list(zip(ind, D["t"] - 2)), index=D.index).map(P[c])
        D[f"d{c}"] = (a - b) * 100                                   # log points over t-2 to t+2
    return D


def sales_check(H, Gx):
    """Is the rise in R&D/sales (software/sales) really a rise in spending, or a fall in sales? (a) rises and falls
    with the industry's sales growth held fixed; (b) spending growth and sales growth as separate regressors; (c) the
    group split of (a)."""
    rows = []
    for m, num in [("rdgo", "dlrd"), ("sw", "dlsw")]:
        for oc, sc in OUTC.items():
            D0 = Gx if oc == "drop_half" else H
            D = D0[D0[[f"{m}_c4", "dlgo"]].notna().all(axis=1)].reset_index(drop=True)
            y = D[oc].to_numpy(float) * sc
            c4, go = D[f"{m}_c4"].to_numpy(float), D["dlgo"].to_numpy(float)
            b, se, n = fe_reg(y, [np.maximum(c4, 0), np.minimum(c4, 0), go], D)
            rows.append(dict(measure=m, outcome=oc, check="rise/fall + sales growth", term="rise", coef=b[0], se=se[0], n_obs=n))
            rows.append(dict(measure=m, outcome=oc, check="rise/fall + sales growth", term="fall", coef=b[1], se=se[1], n_obs=n))
            rows.append(dict(measure=m, outcome=oc, check="rise/fall + sales growth", term="sales growth (10 log pts)", coef=b[2] * 10, se=se[2] * 10, n_obs=n))
            Dn = D[D[num].notna()].reset_index(drop=True)
            yn = Dn[oc].to_numpy(float) * sc
            b, se, n = fe_reg(yn, [Dn[num].to_numpy(float), Dn["dlgo"].to_numpy(float)], Dn)
            rows.append(dict(measure=m, outcome=oc, check="spending growth + sales growth", term="spending growth (10 log pts)", coef=b[0] * 10, se=se[0] * 10, n_obs=n))
            rows.append(dict(measure=m, outcome=oc, check="spending growth + sales growth", term="sales growth (10 log pts)", coef=b[1] * 10, se=se[1] * 10, n_obs=n))
            early = (D["t"] < 1990).to_numpy(float)
            b, se, n = fe_reg(y, [c4 * early, c4 * (1 - early), go], D)
            for k, bb, ss in zip(["change, before 1990", "change, from 1990"], b, se):
                rows.append(dict(measure=m, outcome=oc, check="period + sales growth", term=k, coef=bb, se=ss, n_obs=n))
            rise = np.maximum(c4, 0)
            for dim in ["college", "earn_grp", "switch"]:
                g = D[dim].astype(object)
                keep = g.notna().to_numpy()
                lv = sorted(pd.unique(g.dropna()), key=str)
                Dk = D[keep].reset_index(drop=True)
                b, se, n = fe_reg(y[keep], [(rise * (g == v).to_numpy(float))[keep] for v in lv] + [go[keep]], Dk)
                for v, bb, ss in zip(lv, b, se):
                    rows.append(dict(measure=m, outcome=oc, check="rise by group + sales growth", term=f"{dim}:{v}", coef=bb, se=ss, n_obs=n))
        print(f"  sales check {m}", flush=True)
    return pd.DataFrame(rows)


def fe_reg(y, cols, D):
    X = np.column_stack([np.ones(len(D))] + cols + [ex.controls(D, "bea")])
    b, se, n, _ = tr.ols_cluster(y, X, tr.clusters(D))
    return b[1:1 + len(cols)], se[1:1 + len(cols)], n


def surges(S, m):
    x = S[m].unstack(0)
    x = x[[c for c in x.columns if c not in tr.MAIN]]      # surges are events of real BEA industries
    c4 = x - x.shift(4)
    c4 = c4.loc[1971:2016]
    J, size = c4.idxmax(), c4.max()
    cut = size.quantile(0.75)
    return pd.DataFrame(dict(J=J, size=size, surge=size >= cut)), cut


def main():
    S, P = series()
    _, Gx, H = ex.prepare()
    H, Gx = attach_parts(attach(H, S), P), attach_parts(attach(Gx, S), P)
    sales_check(H, Gx).to_csv(os.path.join(tr.OUT, "ic_sales_check.csv"), index=False, float_format="%.6g")
    if os.environ.get("SALES_ONLY"):
        return
    timing, asym, event, het, per, scale = [], [], [], [], [], []
    ev_info = []
    for m in MEAS:
        ok = H[[f"{m}_L2", f"{m}_L0", f"{m}_D", f"{m}_F"]].notna().all(axis=1)
        scale.append(dict(measure=m, sd_2yr_change=H.loc[ok, f"{m}_D"].std(), sd_4yr_change=H.loc[ok, f"{m}_c4"].std(),
                          p90_4yr_change=H.loc[ok, f"{m}_c4"].quantile(0.9), mean_level=None))
        sv, cut = surges(S, m)
        sv = sv.reset_index().rename(columns={"index": "bea_code"})
        ev_info += [dict(measure=m, bea_code=r.bea_code, J=int(r.J), size=r.size, surge=bool(r.surge), cut=cut)
                    for r in sv.itertuples() if pd.notna(r.J)]
        Jm = sv.set_index("bea_code")["J"].where(sv.set_index("bea_code")["surge"])
        for oc, sc in OUTC.items():
            D0 = Gx if oc == "drop_half" else H
            # 1. timing
            D = D0[D0[[f"{m}_L2", f"{m}_L0", f"{m}_D", f"{m}_F"]].notna().all(axis=1)].reset_index(drop=True)
            y = D[oc].to_numpy(float) * sc
            b, se, n = fe_reg(y, [D[f"{m}_{k}"].to_numpy(float) for k in ["L2", "L0", "D", "F"]], D)
            for k, bb, ss in zip(["t-4 to t-2", "t-2 to t", "t to t+2 (window)", "t+2 to t+4 (after)"], b, se):
                timing.append(dict(measure=m, outcome=oc, change=k, coef=bb, se=ss, n_obs=n, mean_y=np.nanmean(y)))
            # 2. rises vs falls, and 5. by period
            D = D0[D0[f"{m}_c4"].notna()].reset_index(drop=True)
            y = D[oc].to_numpy(float) * sc
            c4 = D[f"{m}_c4"].to_numpy(float)
            b, se, n = fe_reg(y, [np.maximum(c4, 0), np.minimum(c4, 0)], D)
            asym.append(dict(measure=m, outcome=oc, rise=b[0], rise_se=se[0], fall=b[1], fall_se=se[1], n_obs=n,
                             share_rising=(c4 > 0).mean(), mean_y=np.nanmean(y)))
            b, se, n = fe_reg(y, [c4], D)
            early = (D["t"] < 1990).to_numpy(float)
            b2, se2, _ = fe_reg(y, [c4 * early, c4 * (1 - early)], D)
            per.append(dict(measure=m, outcome=oc, all=b[0], all_se=se[0], before_1990=b2[0], before_1990_se=se2[0],
                            from_1990=b2[1], from_1990_se=se2[1], n_obs=n))
            # 4. who is affected (rises only)
            rise = np.maximum(c4, 0)
            for dim in ["college", "age_grp", "earn_grp", "switch"]:
                g = D[dim].astype(object)
                lv = [v for v in pd.unique(g.dropna())]
                lv = sorted(lv, key=str)
                cols = [rise * (g == v).to_numpy(float) for v in lv]
                keep = g.notna().to_numpy()
                Dk = D[keep].reset_index(drop=True)
                b, se, n = fe_reg(y[keep], [c[keep] for c in cols], Dk)
                for v, bb, ss in zip(lv, b, se):
                    het.append(dict(measure=m, outcome=oc, dim=dim, group=v, coef=bb, se=ss, n_obs=n))
            # 3. surge event study
            D = D0.copy().reset_index(drop=True)
            y = D[oc].to_numpy(float) * sc
            k = D["t"] - D["bea_code_m2"].map(Jm)
            cols, names = [], []
            for lo, hi, nm in EBINS:
                if nm == "ref":
                    continue
                cols.append(k.between(lo, hi).to_numpy(float))
                names.append(nm)
            b, se, n = fe_reg(y, cols, D)
            for nm, bb, ss in zip(names, b, se):
                event.append(dict(measure=m, outcome=oc, bin=nm, coef=bb, se=ss, n_obs=n,
                                  n_bin=int(k.between(*[e[:2] for e in EBINS if e[2] == nm][0]).sum())))
            print(f"  {m} {oc}", flush=True)
    out = lambda df, f: pd.DataFrame(df).to_csv(os.path.join(tr.OUT, f), index=False, float_format="%.6g")
    out(timing, "ic_timing.csv")
    out(asym, "ic_rise_fall.csv")
    out(per, "ic_period.csv")
    out(het, "ic_heterogeneity.csv")
    out(event, "ic_event.csv")
    out(ev_info, "ic_surges.csv")
    out(scale, "ic_scale.csv")


if __name__ == "__main__":
    main()
