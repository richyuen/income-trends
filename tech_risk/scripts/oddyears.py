"""Tech intensity and earnings risk with the PSID odd years 2001-2021 (Richard, 2026-12-04).

Since 2003 every PSID survey asks head and spouse about earnings two years before the interview, which fills the odd
earnings years 2001-2021 (psid/WORKER_PANEL.md, "Odd years"; file /mnt/project-files/psid/worker_panel_oddyears.csv).
1997 and 1999 are not available. The odd years come from a single "earned altogether" question with don't-knows
left missing (the even years come from the detailed income section, with PSID's imputations), so:
  - two-year changes within one source (odd to odd, even to even) are clean;
  - one-year changes after 2000 always mix the two sources.
Odd years have no industry. The origin industry of a window starting in an odd year t is the job at the interview in
year t (the row of earnings year t-1); for even years and all years to 1996 it stays the job at the interview in
t-1 (the row of t-2), as in tech_risk.py. Residual earnings use a separate age cubic for each year, so level
differences between the two sources are absorbed by the year effects.

What the odd years add:
  1. Odd-to-odd two-year windows (2001-03, ..., 2019-21) double the post-2000 windows. Moments, shock variances and
     regressions are run on even windows (as in the report), odd windows, and both, for 2000-2022.
  2. One-year changes after 2000 (mixed source), compared with one-year changes in the annual era 1968-1996
     (single source): SD, large one-year losses and gains, and annual shock variances from the one-year moment
     estimator (transitory = -Cov(d_t, d_t+1), permanent = Var(d) + 2 Cov).
  3. The pooled 1967-2022 regressions with the odd windows added.

Usage: python3 -I tech_risk/scripts/oddyears.py [EVEN_CSV] [ODD_CSV]   -> tech_risk/output/odd_*.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EVEN = sys.argv[1] if len(sys.argv) > 1 else "/mnt/project-files/psid/worker_panel.csv"
ODD = sys.argv[2] if len(sys.argv) > 2 else "/mnt/project-files/psid/worker_panel_oddyears.csv"
sys.argv = sys.argv[:1] + [EVEN]
import tech_risk as tr  # noqa: E402
import extensions as ex  # noqa: E402

ORIGIN_COLS = ["educ4", "industry_code", "bea_code", "gov"] + [f"{p}_{m}" for m in tr.MEASURES for p in ("rank", "bin", "z")] \
    + list(tr.MEASURES.values())


def load_all():
    W, floor = tr.load(1)
    cols = ["person_id", "year", "sex", "sample", "age", "labor_earnings", "education_years", "industry_code",
            "bea_code", "bea_split", "role"]
    O = pd.read_csv(ODD, usecols=cols, low_memory=False)
    O = O[(O["sample"] == "SRC") & (O["sex"] == 1)].copy()
    for v in tr.MEASURES.values():
        O[v] = np.nan
    O["educ4"] = pd.cut(O["education_years"], [-1, 11, 12, 15, 99], labels=["lt_hs", "hs", "some_col", "col"])
    O["gov"] = False
    O["ok"] = O["age"].between(*tr.AGE) & (O["labor_earnings"] >= floor)
    O["logy"] = np.log(O["labor_earnings"].where(O["ok"]))
    W["odd_source"] = False
    O["odd_source"] = True
    A = pd.concat([W, O[W.columns]], ignore_index=True)
    assert not A.duplicated(["person_id", "year"]).any()
    A = tr.residualize(A)
    A = tr.add_bins(A)
    return A


def panel(A):
    K = ["person_id", "year"]
    keep = ["r", "logy", "labor_earnings", "ok", "age", "odd_source"] + ORIGIN_COLS
    base = A[K + keep]
    G = base.rename(columns={c: f"{c}_0" for c in keep})
    for k, s in [(-2, "m2"), (-1, "m1"), (1, "p1"), (2, "p2")]:
        B = base.copy()
        B["year"] = B["year"] - k
        G = G.merge(B.rename(columns={c: f"{c}_{s}" for c in keep}), on=K, how="left")
    G["t"] = G["year"]
    # origin industry: row t-1 for odd t from 2001 (job at the interview in t), else row t-2 (interview in t-1)
    oddt = (G["t"] % 2 == 1) & (G["t"] >= 2001)
    for c in ORIGIN_COLS:
        G[f"o_{c}"] = G[f"{c}_m2"].where(~oddt, G[f"{c}_m1"])
    G["window"] = np.where(oddt, "odd", "even")
    G["period"] = G["t"].map(tr.period_of)
    # two-year
    G["g"] = G["r_p2"] - G["r_0"]
    G["g_raw"] = G["logy_p2"] - G["logy_0"]
    G["d1"] = G["r_0"] - G["r_m2"]
    G["sq"] = G["g"] ** 2
    G["g_ann"] = G["g"] / 2 * 100
    for c in tr.LOSS:
        G[f"loss{int(-c * 100)}"] = (G["g"] <= c).astype(float).where(G["g"].notna())
    for c in ex.GAIN:
        G[f"gain{int(c * 100)}"] = (G["g"] >= c).astype(float).where(G["g"].notna())
    ext = G["ok_0"].fillna(False).astype(bool) & (G["age_0"] <= tr.AGE[1] - 2) & G["labor_earnings_p2"].notna()
    G["drop_half"] = (G["labor_earnings_p2"] < 0.5 * G["labor_earnings_0"]).astype(float).where(ext)
    # one-year
    G["g1"] = G["r_p1"] - G["r_0"]
    G["a1"] = G["r_0"] - G["r_m1"]
    G["sq1"] = G["g1"] ** 2
    G["loss30_1"] = (G["g1"] <= -0.3).astype(float).where(G["g1"].notna())
    G["gain30_1"] = (G["g1"] >= 0.3).astype(float).where(G["g1"].notna())
    G["age_band"] = (G["age_0"] // 5 * 5).astype("Int64")
    # names the shared functions expect: origin values under the *_m2 names, real t-2 residual kept as r_m2
    for c in ORIGIN_COLS:
        G[f"{c}_m2"] = G[f"o_{c}"]
    return G


def annual_stats(D, w=None):
    g = D["g1"].to_numpy()
    w = np.ones(len(g)) if w is None else w
    sw = w.sum()
    m = (w * g).sum() / sw
    return dict(sd1=np.sqrt((w * (g - m) ** 2).sum() / sw), loss30_1=(w * D["loss30_1"].to_numpy()).sum() / sw,
                gain30_1=(w * D["gain30_1"].to_numpy()).sum() / sw)


def annual_shocks(D, w=None):
    d1, d2 = D["a1"].to_numpy(), D["g1"].to_numpy()
    w = np.ones(len(d1)) if w is None else w
    sw = w.sum()
    m1, m2 = (w * d1).sum() / sw, (w * d2).sum() / sw
    v = 0.5 * ((w * (d1 - m1) ** 2).sum() + (w * (d2 - m2) ** 2).sum()) / sw
    c = (w * (d1 - m1) * (d2 - m2)).sum() / sw
    return dict(var_d1yr=v, cov_1yr=c, s2_trans=-c, s2_perm=v + 2 * c)


def growth_all(D, w=None):
    out = tr.growth_stats(D, w)
    for c in ex.GAIN:
        k = f"gain{int(c * 100)}"
        ww = np.ones(len(D)) if w is None else w
        out[k] = (ww * D[k].to_numpy()).sum() / ww.sum()
    return out


def cells(G, sets, cond, fn, measures=("rd", "ict", "rdgo", "swgo")):
    rows = []
    for label, mask in sets.items():
        P = G[mask & cond]
        for m in measures:
            for bn in tr.BINS + ["gov"]:
                D = P[P[f"bin_{m}_m2"] == bn]
                if D["person_id"].nunique() < 50:
                    continue
                rows.append(dict(set=label, measure=m, bin=bn, n_obs=len(D), n_persons=D["person_id"].nunique(),
                                 **tr.boot(D, fn, n=200)))
    return rows


def main():
    A = load_all()
    G = panel(A)
    post = G["t"].between(2000, 2020)
    sets2 = {"2000-2022 even windows": post & (G["window"] == "even"),
             "2000-2022 odd windows": post & (G["window"] == "odd"),
             "2000-2022 both": post,
             "1967-2022 even windows": G["window"] == "even",
             "1967-2022 both": G["t"] >= 0}
    intensive, ext = G["g"].notna(), G["drop_half"].notna()
    gm = pd.DataFrame(cells(G, sets2, intensive, growth_all))
    dh = pd.DataFrame(cells(G, sets2, ext, tr.drop_stats))
    gm = gm.merge(dh[["set", "measure", "bin", "drop_half", "drop_half_se"]], on=["set", "measure", "bin"], how="left")
    gm.to_csv(os.path.join(tr.OUT, "odd_growth_moments.csv"), index=False, float_format="%.6g")
    print("  two-year moments", flush=True)
    sh = pd.DataFrame(cells(G, sets2, G["g"].notna() & G["d1"].notna(), tr.shock_stats))
    sh.to_csv(os.path.join(tr.OUT, "odd_shocks2.csv"), index=False, float_format="%.6g")
    print("  two-year shocks", flush=True)
    # one-year: annual era (single source) vs 2001-2021 (mixed)
    sets1 = {"1968-1995 (annual PSID)": G["t"].between(1968, 1995), "2001-2021 (with odd years)": G["t"].between(2001, 2021)}
    a1 = pd.DataFrame(cells(G, sets1, G["g1"].notna(), annual_stats))
    as1 = pd.DataFrame(cells(G, sets1, G["g1"].notna() & G["a1"].notna(), annual_shocks))
    a1.merge(as1[["set", "measure", "bin", "s2_perm", "s2_perm_se", "s2_trans", "s2_trans_se", "var_d1yr"]],
             on=["set", "measure", "bin"], how="left").to_csv(os.path.join(tr.OUT, "odd_annual.csv"), index=False,
                                                                float_format="%.6g")
    print("  one-year", flush=True)
    # regressions
    rows = []
    H0 = G[G["bin_rd_m2"].isin(tr.BINS)].reset_index(drop=True)
    regsets = {"2000-2022 even windows": lambda H: H["t"].between(2000, 2020) & (H["window"] == "even"),
               "2000-2022 odd windows": lambda H: H["t"].between(2000, 2020) & (H["window"] == "odd"),
               "2000-2022 both": lambda H: H["t"].between(2000, 2020),
               "1967-2022 even windows": lambda H: H["window"] == "even",
               "1967-2022 both": lambda H: H["t"] >= 0}
    outs = {"loss30": 100, "gain30": 100, "drop_half": 100, "sq": 1, "g_ann": 1}
    for sname, f in regsets.items():
        for oc, sc in outs.items():
            H = H0[f(H0) & H0[oc].notna()].reset_index(drop=True)
            y = H[oc].to_numpy(float) * sc
            for m in ["rd", "ict", "rdgo", "swgo"]:
                for spec in ["A", "B", "C", "E"]:
                    x = H[f"z_{m}_m2" if spec == "C" else f"rank_{m}_m2"].to_numpy(float)
                    b, se, n, ng = ex.fit(y, x, H, spec)
                    rows.append(dict(set=sname, outcome=oc, measure=m, spec=spec, coef=b, se=se, n_obs=n, n_persons=ng,
                                     mean_y=np.nanmean(y)))
        print(f"  regressions {sname}", flush=True)
    for sname, f in {"1968-1995 one-year": lambda H: H["t"].between(1968, 1995),
                     "2001-2021 one-year": lambda H: H["t"].between(2001, 2021)}.items():
        for oc, sc in {"loss30_1": 100, "gain30_1": 100, "sq1": 1}.items():
            H = H0[f(H0) & H0[oc].notna()].reset_index(drop=True)
            y = H[oc].to_numpy(float) * sc
            for m in ["rd", "ict", "rdgo", "swgo"]:
                for spec in ["A", "B"]:
                    b, se, n, ng = ex.fit(y, H[f"rank_{m}_m2"].to_numpy(float), H, spec)
                    rows.append(dict(set=sname, outcome=oc, measure=m, spec=spec, coef=b, se=se, n_obs=n, n_persons=ng,
                                     mean_y=np.nanmean(y)))
    pd.DataFrame(rows).to_csv(os.path.join(tr.OUT, "odd_regressions.csv"), index=False, float_format="%.6g")
    # sample counts
    S = A[A["ok"]]
    pd.DataFrame([dict(rows_even=int((~S["odd_source"]).sum()), rows_odd=int(S["odd_source"].sum()),
                       persons=S["person_id"].nunique(),
                       windows_even_2000=int((intensive & post & (G["window"] == "even") & G["bin_rd_m2"].notna()).sum()),
                       windows_odd_2000=int((intensive & post & (G["window"] == "odd") & G["bin_rd_m2"].notna()).sum()),
                       windows_all=int((intensive & G["bin_rd_m2"].notna()).sum()))]).to_csv(
        os.path.join(tr.OUT, "odd_sample.csv"), index=False)


if __name__ == "__main__":
    main()
