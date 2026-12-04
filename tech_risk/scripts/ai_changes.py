"""Rising technology intensity and earnings risk: the analyses behind the change-framed (AI) report.

Question (Richard, 2026-12-04): AI adoption will raise industries' technology intensity. What happened to workers'
earnings risk in the past when their industry's technology intensity rose? This script extends intensity_changes.py
(which it reuses) with the pieces the change-framed report needs. Everything compares an industry with itself over
time: BEA-industry, year, age-band and education dummies (as spec C), SEs clustered two ways by person and origin
industry (Richard's choice for the whole project).

Main measure: software investment / gross output ("software/sales", BEA, % of sales), the BEA series closest to the
adoption of a general-purpose digital technology. Second measure: R&D investment / gross output (R&D/sales). The
change is the origin industry's four-year change, x(t+2) - x(t-2), in percentage points of sales, for the two-year
earnings window t to t+2 (origin industry = job at the interview before the window). Every model lets the slope
differ before and from 1990 (the change is interacted with t < 1990 and t >= 1990), as in the existing report.

Stages of Richard's research plan: (1) average growth, (2) dispersion, (3) large losses and gains (30 log points),
(4) quantiles, (5) permanent vs transitory, (6) heterogeneity (high earners, industry switchers).

Outputs (aggregate tables only, tech_risk/output/ai_*.csv):
  ai_bea_trend.csv     economy-wide software/sales and R&D/sales by year 1963-2025 (sum of spending / sum of gross
                       output over the 74 private BEA industries) and the PSID men's average (origin industries)
  ai_bea_changes.csv   distribution of four-year changes across industries by end year (gross-output weighted share
                       of the economy in industries with rises of 0.25 / 0.5 / 1 point, mean and P90 of the change)
  ai_bea_recent.csv    each industry: level 2017, 2021, 2025, change 2021-2025 and 2017-2021, PSID men's share
                       (origin industries 2016-2020), and the change's percentile among 1990-2022 changes
  ai_main.csv          per 1-point change from 1990 (and before): linear, rises vs falls, with sales growth held
                       fixed; outcomes large losses (30+, 20+ log points), halving incl. exits, exits, industry
                       switching, large gains, volatility (squared growth), growth
  ai_dose.csv          dose-response from 1990: dummies for bands of the four-year change (reference -0.05 to 0.05)
  ai_persist.csv       does the loss last? residual change r(t+4)-r(t), r(t+6)-r(t), 30+ point losses over 4 and 6
                       years; and a placebo: the change before the industry's rise, r(t-2)-r(t-4)
  ai_who.csv           a rise from 1990 by group: education, earnings third before the window, age, industry
                       switcher, the industry's R&D/sales third
  ai_hours.csv         a rise from 1990 and 30+ point falls in hours vs hourly earnings
  ai_timing.csv        two-year changes before, during and after the window, from 1990
  ai_robust.csv        wild cluster bootstrap p-values (by industry, null imposed), each outcome; the estimate
                       without the three industries that carry most of the variation; women
  ai_rif.csv           stage 4: unconditional quantile (RIF) effects P5-P95 and the P75-P25 / P90-P10 spreads
  ai_pt.csv            stage 5: transitory and permanent variances as conditional moments, two-year steps
                       (1967-2022) and one-year steps (annual era, 1968-1996)
  ai_alt.csv           lagged exposure x(t-2)-x(t-6), person fixed effects, earnings history, and the R&D / ICT
                       capital-share changes
  ai_scenario.csv      the 1990-2022 slope applied to each industry's actual software/sales change 2021-2025

Usage: python3 -I tech_risk/scripts/ai_changes.py [PANEL_CSV]   (about 3 minutes; ONLY=bea,main,dose,persist,who,hours,timing,robust,rif,pt,alt,scenario)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extensions as ex  # noqa: E402
import intensity_changes as ic  # noqa: E402
import review_checks as rc  # noqa: E402
import tech_risk as tr  # noqa: E402

SPLIT = 1990
MEAS = ["sw", "rdgo"]
OUTC = {"loss30": 100, "drop_half": 100, "exit": 100, "switched": 100, "gain30": 100, "sq": 1,
        "g_ann": 1}
BANDS = [(-99, -0.2, "fall 0.2+"), (-0.2, -0.05, "fall 0.05-0.2"), (-0.05, 0.05, "ref"), (0.05, 0.2, "rise 0.05-0.2"),
         (0.2, 0.5, "rise 0.2-0.5"), (0.5, 99, "rise 0.5+")]
BEA = os.path.join(os.path.dirname(tr.TECH), "bea_tech_intensity.csv")


def out(rows, name):
    pd.DataFrame(rows).to_csv(os.path.join(tr.OUT, name), index=False, float_format="%.6g")
    print("wrote", name, flush=True)


def reg(D, y, cols):
    """OLS of y on cols + BEA-industry, year, age and education dummies; two-way clustered. Returns b, V (cols)."""
    k = len(cols)
    X = np.column_stack(cols + [np.ones(len(D)), ex.controls(D, "bea")])
    b, V, n, _ = ex.ols_v(y, X, tr.clusters(D))
    return b[:k], V[:k, :k], n


def base(D0, m, extra=()):
    D = D0[D0[[f"{m}_c4", *extra]].notna().all(axis=1)].reset_index(drop=True)
    c4 = D[f"{m}_c4"].to_numpy(float)
    post = (D["t"] >= SPLIT).to_numpy(float)
    return D, c4, post


# ------------------------------------------------------------------ data
def prepare_all(sex=1):
    if sex == 1:
        W, Gx, H = ex.prepare()
    else:                                  # women: ex.prepare with tr.load(2)
        orig = tr.load
        tr.load = lambda s: orig(2)
        try:
            W, Gx, H = ex.prepare()
        finally:
            tr.load = orig
    S, P = ic.series()
    H, Gx = ic.attach_parts(ic.attach(H, S), P), ic.attach_parts(ic.attach(Gx, S), P)
    # exits: earnings at t+2 known but below the floor (incl. zero); on the drop_half sample
    Gx["exit"] = (~Gx["ok_p2"].fillna(False).astype(bool)).astype(float).where(Gx["drop_half"].notna())
    # lagged exposure: the four-year change ending when the window's origin industry is observed, x(t-2) - x(t-6)
    S, _ = ic.series()
    for m in ["sw", "rdgo", "rd", "ict"]:
        a = pd.Series(list(zip(H["bea_code_m2"], H["t"] - 2)), index=H.index).map(S[m])
        b = pd.Series(list(zip(H["bea_code_m2"], H["t"] - 6)), index=H.index).map(S[m])
        H[f"{m}_lag4"] = a - b
    # one-year changes for the annual era (to 1996): d1a = r(t) - r(t-1), d2a = r(t+1) - r(t)
    r = W.set_index(["person_id", "year"])["r"]
    at1 = lambda k: pd.Series(list(zip(H["person_id"], H["t"] + k)), index=H.index).map(r)
    H["d1a"], H["d2a"] = H["r_0"] - at1(-1), at1(1) - H["r_0"]
    H["switched"] = (H["switch"] == "switcher").astype(float).where(H["switch"].notna())
    # persistence: residual earnings at t+4, t+6 and t-4 for the same man
    r = W.set_index(["person_id", "year"])["r"]
    at = lambda k: pd.Series(list(zip(H["person_id"], H["t"] + k)), index=H.index).map(r)
    H["g4"], H["g6"] = at(4) - H["r_0"], at(6) - H["r_0"]
    H["pre"] = H["r_m2"] - at(-4)
    for c, s in [("g4", "loss30_4"), ("g6", "loss30_6"), ("pre", "pre_loss30")]:
        H[s] = (H[c] <= -0.3).astype(float).where(H[c].notna())
    for c in ["g", "g4", "g6", "pre"]:
        H[c + "_ann"] = H[c] / {"g": 2, "g4": 4, "g6": 6, "pre": 2}[c] * 100
    return W, Gx, H


def data_for(oc, H, Gx):
    return Gx if oc in ("drop_half", "exit") else H


# ------------------------------------------------------------------ BEA descriptives
def bea_block(W, H):
    d = pd.read_csv(BEA)
    d = d[~d["bea_code"].str.endswith("X")].copy()
    S, _ = ic.series()
    rows = []
    for y, D in d[d["year"] >= 1963].groupby("year"):
        gd = D.drop_duplicates("go_group")["go_den"].sum()
        rows.append(dict(year=int(y), sw_go=D["sw_inv"].sum() / gd * 100,
                         rd_go=D.drop_duplicates("go_group")["rd_go_num"].sum() / gd * 100))
    T = pd.DataFrame(rows)
    # PSID men's average (origin industry at t-2 of each window, by t-2 year)
    Hm = H[H["bea_code_m2"].notna()]
    for m in ["sw", "rdgo"]:
        lv = S[m]
        v = pd.Series(list(zip(Hm["bea_code_m2"], Hm["t"] - 2)), index=Hm.index).map(lv)
        T = T.merge((v.groupby(Hm["t"] - 2).mean()).rename(f"psid_{m}").rename_axis("year").reset_index(), on="year", how="left")
    out(T, "ai_bea_trend.csv")

    # four-year change distribution by end year, gross-output weighted
    x = S.reset_index()
    x = x[~x["bea_code"].str.endswith("X")]
    g = d.set_index(["bea_code", "year"])["go_den"]
    x["go"] = pd.Series(list(zip(x["bea_code"], x["year"])), index=x.index).map(g)
    x = x.sort_values(["bea_code", "year"])
    rows = []
    for m in ["sw", "rdgo"]:
        x[f"{m}_c4"] = x[m] - x.groupby("bea_code")[m].shift(4)
        for y, D in x[x["year"] >= 1967].groupby("year"):
            D = D[D[f"{m}_c4"].notna() & D["go"].notna()]
            if len(D) < 20:
                continue
            w, c = D["go"] / D["go"].sum(), D[f"{m}_c4"]
            rows.append(dict(measure=m, end_year=int(y), n_ind=len(D), mean_change=(w * c).sum(),
                             p90=float(np.percentile(c, 90)), share_rise025=(w * (c >= 0.25)).sum(),
                             share_rise05=(w * (c >= 0.5)).sum(), share_rise1=(w * (c >= 1)).sum(),
                             share_fall=(w * (c < 0)).sum()))
    out(rows, "ai_bea_changes.csv")

    # each industry, recent changes; men's shares from origin industries 2016-2020
    men = H[(H["t"] - 2).between(2016, 2020) & H["bea_code_m2"].notna()]["bea_code_m2"].value_counts(normalize=True)
    hist = H[(H["t"] >= SPLIT) & H["sw_c4"].notna()]["sw_c4"].to_numpy()
    histr = H[(H["t"] >= SPLIT) & H["rdgo_c4"].notna()]["rdgo_c4"].to_numpy()
    titles = pd.read_csv(BEA, usecols=["bea_code", "bea_title"]).drop_duplicates("bea_code").set_index("bea_code")["bea_title"]
    rows = []
    for code in sorted(set(S.index.get_level_values(0))):
        if code.endswith("X") and code not in men.index:
            continue
        v = lambda m, y: S[m].get((code, y), np.nan)
        rows.append(dict(bea_code=code, bea_title=titles.get(code, code), men_share=men.get(code, 0.0),
                         sw_2017=v("sw", 2017), sw_2021=v("sw", 2021), sw_2025=v("sw", 2025),
                         sw_c_2017_21=v("sw", 2021) - v("sw", 2017), sw_c_2021_25=v("sw", 2025) - v("sw", 2021),
                         rdgo_2021=v("rdgo", 2021), rdgo_2025=v("rdgo", 2025), rdgo_c_2021_25=v("rdgo", 2025) - v("rdgo", 2021),
                         sw_c_2021_25_pct=(hist < v("sw", 2025) - v("sw", 2021)).mean() * 100,
                         rdgo_c_2021_25_pct=(histr < v("rdgo", 2025) - v("rdgo", 2021)).mean() * 100))
    out(rows, "ai_bea_recent.csv")


# ------------------------------------------------------------------ main estimates
def main_block(H, Gx):
    rows = []
    for m in MEAS:
        for oc, sc in OUTC.items():
            D, c4, post = base(data_for(oc, H, Gx), m, ["dlgo"])
            y = D[oc].to_numpy(float) * sc
            my = np.nanmean(y[post == 1])
            rise, fall = np.maximum(c4, 0), np.minimum(c4, 0)

            def put(model, names, b, V, n):
                for i, nm in enumerate(names):
                    rows.append(dict(measure=m, outcome=oc, model=model, term=nm, coef=b[i], se=np.sqrt(V[i, i]),
                                     n_obs=n, mean_y_post=my))
            b, V, n = reg(D, y, [c4 * post, c4 * (1 - post)])
            put("linear", ["from 1990", "before 1990"], b, V, n)
            b, V, n = reg(D, y, [rise * post, fall * post, c4 * (1 - post)])
            put("rise/fall", ["rise from 1990", "fall from 1990", "before 1990"], b, V, n)
            rows.append(dict(measure=m, outcome=oc, model="rise/fall", term="rise minus fall", coef=b[0] - b[1],
                             se=np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]), n_obs=n, mean_y_post=my))
            go = D["dlgo"].to_numpy(float)
            b, V, n = reg(D, y, [c4 * post, c4 * (1 - post), go * post / 10, go * (1 - post) / 10])
            put("linear + sales growth", ["from 1990", "before 1990", "sales growth from 1990 (per 10 log pts)",
                                          "sales growth before 1990 (per 10 log pts)"], b, V, n)
            b, V, n = reg(D, y, [rise * post, fall * post, c4 * (1 - post), go * post / 10, go * (1 - post) / 10])
            put("rise/fall + sales growth", ["rise from 1990", "fall from 1990"], b[:2], V[:2, :2], n)
            # SD of the change from 1990, for scaling
            rows.append(dict(measure=m, outcome=oc, model="scale", term="sd of change from 1990",
                             coef=np.std(c4[post == 1]), se=np.nan, n_obs=int(post.sum()), mean_y_post=my))
        print("  main", m, flush=True)
    out(rows, "ai_main.csv")


def dose_block(H, Gx):
    rows = []
    for m in MEAS:
        for oc in ["loss30", "drop_half", "g_ann", "sq", "gain30"]:
            D, c4, post = base(data_for(oc, H, Gx), m)
            y = D[oc].to_numpy(float) * OUTC[oc]
            cols, names = [], []
            for lo, hi, nm in BANDS:
                if nm == "ref":
                    continue
                cols.append(((c4 > lo) & (c4 <= hi)).astype(float) * post)
                names.append(nm)
            b, V, n = reg(D, y, cols + [c4 * (1 - post)])
            for i, nm in enumerate(names):
                lo, hi = [(a, z) for a, z, k in BANDS if k == nm][0]
                sel = (post == 1) & (c4 > lo) & (c4 <= hi)
                rows.append(dict(measure=m, outcome=oc, band=nm, coef=b[i], se=np.sqrt(V[i, i]), n_band=int(sel.sum()),
                                 mean_change=float(c4[sel].mean()), n_obs=n))
            sel = (post == 1) & (np.abs(c4) <= 0.05)
            rows.append(dict(measure=m, outcome=oc, band="ref", coef=0.0, se=0.0, n_band=int(sel.sum()),
                             mean_change=float(c4[sel].mean()), n_obs=n, mean_y_ref=float(np.nanmean(y[sel]))))
    out(rows, "ai_dose.csv")


def persist_block(H):
    rows = []
    outs = {"g_ann": "growth t to t+2 (% a year)", "g4_ann": "growth t to t+4 (% a year)",
            "g6_ann": "growth t to t+6 (% a year)", "loss30": "30+ loss t to t+2", "loss30_4": "30+ loss t to t+4",
            "loss30_6": "30+ loss t to t+6", "pre_ann": "placebo: growth t-4 to t-2 (% a year)",
            "pre_loss30": "placebo: 30+ loss t-4 to t-2"}
    for m in MEAS:
        for oc, lab in outs.items():
            D, c4, post = base(H, m, [oc])
            sc = 100 if "loss" in oc else 1
            y = D[oc].to_numpy(float) * sc
            b, V, n = reg(D, y, [np.maximum(c4, 0) * post, np.minimum(c4, 0) * post, c4 * (1 - post)])
            b2, V2, _ = reg(D, y, [c4 * post, c4 * (1 - post)])
            rows.append(dict(measure=m, outcome=oc, label=lab, rise=b[0], rise_se=np.sqrt(V[0, 0]), fall=b[1],
                             fall_se=np.sqrt(V[1, 1]), linear=b2[0], linear_se=np.sqrt(V2[0, 0]), n_obs=n,
                             mean_y_post=float(np.nanmean(y[post == 1]))))
    out(rows, "ai_persist.csv")


def who_block(H, Gx):
    rows = []
    H = H.assign(level=H["bin_rdgo_m2"].where(H["bin_rdgo_m2"].isin(tr.BINS)))
    Gx = Gx.assign(level=Gx["bin_rdgo_m2"].where(Gx["bin_rdgo_m2"].isin(tr.BINS)))
    for m in MEAS:
        for oc in ["loss30", "drop_half", "g_ann", "gain30", "exit", "sq"]:
            for dim in ["college", "earn_grp", "age_grp", "switch", "level"]:
                if dim == "switch" and oc in ("drop_half", "exit"):
                    continue
                D0 = data_for(oc, H, Gx)
                D, c4, post = base(D0[D0[dim].notna()], m)
                y = D[oc].to_numpy(float) * OUTC[oc]
                g = D[dim].astype(str)
                lv = sorted(g.unique())
                rise = np.maximum(c4, 0) * post
                cols = [rise * (g == v).to_numpy(float) for v in lv]
                b, V, n = reg(D, y, cols + [np.minimum(c4, 0) * post, c4 * (1 - post)])
                for i, v in enumerate(lv):
                    sel = (g == v).to_numpy() & (post == 1)
                    rows.append(dict(measure=m, outcome=oc, dim=dim, group=v, coef=b[i], se=np.sqrt(V[i, i]), n_obs=n,
                                     n_group_post=int(sel.sum()), mean_y=float(np.nanmean(y[sel])),
                                     diff_vs_first=b[i] - b[0], diff_se=np.sqrt(max(V[i, i] + V[0, 0] - 2 * V[0, i], 0))))
        print("  who", m, flush=True)
    out(rows, "ai_who.csv")


def hours_block(H):
    hrs = pd.read_csv(tr.PANEL, usecols=["person_id", "year", "annual_hours"]).set_index(["person_id", "year"])["annual_hours"]
    h0 = pd.Series(list(zip(H["person_id"], H["t"])), index=H.index).map(hrs)
    h2 = pd.Series(list(zip(H["person_id"], H["t"] + 2)), index=H.index).map(hrs)
    ok = (h0 >= 100) & (h2 >= 100) & H["g_raw"].notna()
    D0 = H[ok].copy()
    D0["dh"] = np.log(h2[ok]) - np.log(h0[ok])
    D0["dw"] = D0["g_raw"] - D0["dh"]
    for c in ["dh", "dw", "g_raw"]:
        D0[c + "_r"] = D0[c] - D0.groupby("t")[c].transform("mean")
    D0["hloss"], D0["wloss"], D0["eloss"] = [(D0[c] <= -0.3).astype(float) for c in ["dh_r", "dw_r", "g_raw_r"]]
    D0["dh_ann"], D0["dw_ann"] = D0["dh_r"] / 2 * 100, D0["dw_r"] / 2 * 100
    rows = []
    for m in MEAS:
        for oc in ["eloss", "hloss", "wloss", "dh_ann", "dw_ann"]:
            D, c4, post = base(D0, m)
            sc = 100 if "loss" in oc else 1
            y = D[oc].to_numpy(float) * sc
            b, V, n = reg(D, y, [np.maximum(c4, 0) * post, np.minimum(c4, 0) * post, c4 * (1 - post)])
            rows.append(dict(measure=m, outcome=oc, rise=b[0], rise_se=np.sqrt(V[0, 0]), fall=b[1], fall_se=np.sqrt(V[1, 1]),
                             n_obs=n, mean_y_post=float(np.nanmean(y[post == 1]))))
    out(rows, "ai_hours.csv")


def timing_block(H, Gx):
    rows = []
    names = ["t-4 to t-2", "t-2 to t", "t to t+2 (window)", "t+2 to t+4 (after)"]
    for m in MEAS:
        for oc in ["loss30", "drop_half", "g_ann", "gain30"]:
            D0 = data_for(oc, H, Gx)
            ks = [f"{m}_{k}" for k in ["L2", "L0", "D", "F"]]
            D = D0[D0[ks].notna().all(axis=1)].reset_index(drop=True)
            post = (D["t"] >= SPLIT).to_numpy(float)
            y = D[oc].to_numpy(float) * OUTC[oc]
            X = [D[k].to_numpy(float) * post for k in ks] + [D[k].to_numpy(float) * (1 - post) for k in ks]
            b, V, n = reg(D, y, X)
            for i, nm in enumerate(names):
                rows.append(dict(measure=m, outcome=oc, change=nm, coef=b[i], se=np.sqrt(V[i, i]), n_obs=n))
    out(rows, "ai_timing.csv")


def robust_block(H, Gx, Hf, Gxf):
    rows = []
    for m in MEAS:
        top3 = None
        for oc in ["loss30", "drop_half", "exit", "sq", "g_ann", "gain30"]:
            D, c4, post = base(data_for(oc, H, Gx), m)
            y = D[oc].to_numpy(float) * OUTC[oc]
            full, share = rc.one_coef(y, c4 * post, [c4 * (1 - post)], D, "bea")
            if top3 is None:
                top3 = list(share.index[:3])
                eff = 1 / (share ** 2).sum()
            keep = ~np.isin(tr.ind_key(D), top3)
            Dk = D[keep].reset_index(drop=True)
            b, V, n = reg(Dk, y[keep], [(c4 * post)[keep], (c4 * (1 - post))[keep]])
            rows.append(dict(measure=m, outcome=oc, coef=full["coef"], se_twoway=full["se_twoway"], p_wild=full["p_wild"],
                             eff_n=eff, top3=";".join(top3), top3_share=float(share.head(3).sum()),
                             coef_wo_top3=b[0], se_wo_top3=np.sqrt(V[0, 0]), n_obs=full["n_obs"]))
            print("  robust", m, oc, round(full["coef"], 2), round(full["p_wild"], 3), flush=True)
        # women
        for oc in ["loss30", "drop_half", "g_ann", "gain30", "sq"]:
            D, c4, post = base(data_for(oc, Hf, Gxf), m)
            y = D[oc].to_numpy(float) * OUTC[oc]
            b, V, n = reg(D, y, [c4 * post, c4 * (1 - post)])
            rows.append(dict(measure=m, outcome=oc, sample="women", coef=b[0], se_twoway=np.sqrt(V[0, 0]), n_obs=n,
                             mean_y_post=float(np.nanmean(y[post == 1]))))
    out(rows, "ai_robust.csv")


QS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def rif_block(H):
    """Stage 4: unconditional quantile (RIF) regressions of two-year residual growth on the four-year change, from
    1990 and before, plus the P90-P10 and P75-P25 spreads (RIF of the difference). Log points per 1-point change."""
    rows = []
    for m in MEAS:
        D, c4, post = base(H, m)
        g = D["g"].to_numpy(float)
        R = {q: ex.rif(g, q) for q in QS}
        Y = {f"p{int(q * 100)}": R[q][0] for q in QS}
        Y["p90-p10"], Y["p75-p25"] = R[0.9][0] - R[0.1][0], R[0.75][0] - R[0.25][0]
        Y["mean"] = g
        for k, y in Y.items():
            b, V, n = reg(D, y * 100, [c4 * post, c4 * (1 - post)])
            qv = {f"p{int(q * 100)}": R[q][1] for q in QS}.get(k, np.nan)
            rows.append(dict(measure=m, stat=k, coef=b[0], se=np.sqrt(V[0, 0]), coef_pre=b[1], se_pre=np.sqrt(V[1, 1]),
                             quantile_value=qv * 100 if np.isfinite(qv) else np.nan, n_obs=n))
        print("  rif", m, flush=True)
    out(rows, "ai_rif.csv")


def pt_block(H):
    """Stage 5: permanent and transitory variances as conditional moments. With r = p + e (p random walk, e iid),
    for consecutive changes d1 = r(t) - r(t-k), d2 = r(t+k) - r(t): E[-d1 d2] = transitory variance and
    E[d2^2 + 2 d1 d2] = k x annual permanent variance. Regressing -d1 d2 and (d2^2 + 2 d1 d2) / k on the industry's
    intensity change (with the usual dummies) gives the change in each variance per 1-point change.
    Two-year steps (k = 2) over all years with the before/from-1990 split; one-year steps (k = 1) for the annual
    era, windows starting 1968-1996 (t+1 <= 1997)."""
    rows = []
    for m in MEAS:
        for era, k in [("two-year, 1967-2022", 2), ("one-year, 1968-1996", 1)]:
            a, b = ("d1", "g") if k == 2 else ("d1a", "d2a")
            D0 = H if k == 2 else H[H["t"] <= 1996]
            D, c4, post = base(D0, m, [a, b])
            d1, d2 = D[a].to_numpy(float), D[b].to_numpy(float)
            # centre each change on its year mean so products are covariances
            d1 = d1 - pd.Series(d1).groupby(D["t"].to_numpy()).transform("mean").to_numpy()
            d2 = d2 - pd.Series(d2).groupby(D["t"].to_numpy()).transform("mean").to_numpy()
            ys = {"transitory": -d1 * d2, "permanent (annual)": (d2 ** 2 + 2 * d1 * d2) / k}
            for nm, y in ys.items():
                cols = [c4 * post, c4 * (1 - post)] if k == 2 else [c4]
                bb, V, n = reg(D, y, cols)
                rows.append(dict(measure=m, era=era, component=nm, coef=bb[0], se=np.sqrt(V[0, 0]),
                                 coef_pre=bb[1] if k == 2 else np.nan, se_pre=np.sqrt(V[1, 1]) if k == 2 else np.nan,
                                 mean_post=float(np.mean(y[post == 1])) if k == 2 else float(np.mean(y)),
                                 mean_all=float(np.mean(y)), n_obs=n))
                # rises only (falls entered separately), from 1990 / all annual years
                cols = ([np.maximum(c4, 0) * post, np.minimum(c4, 0) * post, c4 * (1 - post)] if k == 2
                        else [np.maximum(c4, 0), np.minimum(c4, 0)])
                bb, V, n = reg(D, y, cols)
                rows.append(dict(measure=m, era=era, component=nm + ", rise", coef=bb[0], se=np.sqrt(V[0, 0]), n_obs=n))
        print("  pt", m, flush=True)
    out(rows, "ai_pt.csv")


def alt_block(H, Gx):
    """Robustness of the from-1990 slope: lagged exposure x(t-2) - x(t-6) (fully before the window); person fixed
    effects added to the industry, year, age and education dummies; earnings history before the window (relative
    earnings at t-2, its square, growth t-2 to t); and the two capital-share measures (R&D and ICT share of the net
    stock, per point of capital)."""
    rows = []
    outs = ["loss30", "gain30", "sq", "g_ann", "drop_half"]
    for m in ["sw", "rdgo", "rd", "ict"]:
        for oc in outs:
            D0 = data_for(oc, H, Gx)
            y_of = lambda D: D[oc].to_numpy(float) * OUTC[oc]
            # baseline
            D, c4, post = base(D0, m)
            b, V, n = reg(D, y_of(D), [c4 * post, c4 * (1 - post)])
            rows.append(dict(measure=m, outcome=oc, variant="four-year change t-2 to t+2", coef=b[0], se=np.sqrt(V[0, 0]), n_obs=n))
            if m not in MEAS:
                continue
            if oc != "drop_half":
                # lagged exposure
                D = D0[D0[f"{m}_lag4"].notna()].reset_index(drop=True)
                x, post = D[f"{m}_lag4"].to_numpy(float), (D["t"] >= SPLIT).to_numpy(float)
                b, V, n = reg(D, y_of(D), [x * post, x * (1 - post)])
                rows.append(dict(measure=m, outcome=oc, variant="lagged change t-6 to t-2", coef=b[0], se=np.sqrt(V[0, 0]), n_obs=n))
                # earnings history
                D, c4, post = base(D0, m, ["r_m2", "d1"])
                hist = [D["r_m2"].to_numpy(float), D["r_m2"].to_numpy(float) ** 2, D["d1"].to_numpy(float)]
                b, V, n = reg(D, y_of(D), [c4 * post, c4 * (1 - post)] + hist)
                rows.append(dict(measure=m, outcome=oc, variant="plus earnings history", coef=b[0], se=np.sqrt(V[0, 0]), n_obs=n))
            # person fixed effects
            D, c4, post = base(D0, m)
            y = y_of(D)
            C = np.column_stack([c4 * post, c4 * (1 - post), ex.controls(D, "bea")])
            ok = np.isfinite(y) & np.isfinite(C).all(axis=1)
            pid = pd.factorize(D["person_id"].to_numpy()[ok])[0]
            multi = np.bincount(pid)[pid] > 1
            Dk = D[ok].reset_index(drop=True)[multi].reset_index(drop=True)
            g = pd.factorize(Dk["person_id"])[0]
            Yd = ex.demean(y[ok][multi][:, None], g)[:, 0]
            Cd = ex.demean(C[ok][multi], g)
            bb, V, n, _ = ex.ols_v(Yd, Cd, tr.clusters(Dk))
            rows.append(dict(measure=m, outcome=oc, variant="plus person fixed effects", coef=bb[0], se=np.sqrt(V[0, 0]), n_obs=n))
        print("  alt", m, flush=True)
    out(rows, "ai_alt.csv")


def scenario_block():
    """Apply the 1990-2022 rise slope (loss30, drop_half) to each industry's actual 2021-2025 software/sales change."""
    M = pd.read_csv(os.path.join(tr.OUT, "ai_main.csv"))
    R = pd.read_csv(os.path.join(tr.OUT, "ai_bea_recent.csv"))
    R = R[R["men_share"] > 0].copy()
    R["men_share"] /= R["men_share"].sum()
    rows = []
    for m in MEAS:
        for oc in ["loss30", "drop_half"]:
            k = M[(M["measure"] == m) & (M["outcome"] == oc) & (M["model"] == "rise/fall") & (M["term"] == "rise from 1990")].iloc[0]
            for per in ["2017_21", "2021_25"]:
                if f"{m}_c_{per}" not in R:
                    continue
                c = R[f"{m}_c_{per}"]
                rise = c.clip(lower=0).fillna(0)
                w = R["men_share"]
                rows.append(dict(measure=m, outcome=oc, period=per.replace("_", "-"), slope=k["coef"], slope_se=k["se"],
                                 base_rate=k["mean_y_post"], mean_rise=(w * rise).sum(),
                                 implied=(w * rise).sum() * k["coef"], implied_se=(w * rise).sum() * k["se"],
                                 share_men_rise05=(w * (c >= 0.5)).sum(), share_men_rise1=(w * (c >= 1)).sum()))
    out(rows, "ai_scenario.csv")


def main():
    only = os.environ.get("ONLY", "")
    run = lambda k: not only or k in only.split(",")
    W, Gx, H = prepare_all(1)
    if run("bea"):
        bea_block(W, H)
    if run("main"):
        main_block(H, Gx)
    if run("dose"):
        dose_block(H, Gx)
    if run("persist"):
        persist_block(H)
    if run("who"):
        who_block(H, Gx)
    if run("hours"):
        hours_block(H)
    if run("timing"):
        timing_block(H, Gx)
    if run("robust"):
        _, Gxf, Hf = prepare_all(2)
        robust_block(H, Gx, Hf, Gxf)
    if run("rif"):
        rif_block(H)
    if run("pt"):
        pt_block(H)
    if run("alt"):
        alt_block(H, Gx)
    if run("scenario"):
        scenario_block()


if __name__ == "__main__":
    main()
