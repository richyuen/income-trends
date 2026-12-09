"""Why do the PSID and the matched March CPS disagree? (follow-up to the 2026-12-09 review, Section 'A holdout and a
second survey').

PSID block: make the PSID look like the matched CPS one step at a time and re-estimate the large-loss slope per 1-pt
software/sales rise (rises and falls separately, windows from 1990, industry, year, age-band and education dummies,
SEs clustered by man and industry). Each step is applied on top of the previous one, and also alone on the main
design:
  S0  main design rebuilt from the worker panel: two-year change t -> t+2, origin industry = row t-2 (interview
      before the window), earnings above the floor at t-2, t and t+2, t 1990-2022
  S1  windows starting 1990-2012 (the CPS pairs' income years)
  S2  drop self-employed men (PSID work-for-self item at row t: self only or both), as the CPS keeps private wage and
      salary workers only
  S3  origin industry = row t (job at the interview after year t, the closest PSID analogue of the CPS 'longest job in
      year t'); no earnings needed at t-2
  S4  drop men whose family changed state between the interviews after t and after t+h (interstate movers; the CPS
      also loses within-state movers, which the PSID extracts cannot identify)
  S5  one-year change t -> t+1 (annual interviews: t 1990-1995; from 2000 the odd year t+1 comes from the PSID's
      two-years-back items, a different question, so shown separately)
CPS block:
  (a) attrition: among men 25-60 in March of year t+1 in months-in-sample 1-4 (eligible to be re-interviewed next
      March), private wage and salary, earnings above the floor, imputed or not, is the chance of being matched next
      March lower in industries with a software rise? (matched x 100 on the rise slope, same dummies)
  (b) heads and husbands only (the PSID's universe)

Usage: python3 -I tech_risk/scripts/ai_reconcile.py  -> tech_risk/output/ai_est_recon.csv
"""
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

put, reg = A.put, A.reg
ODD = os.path.join(os.path.dirname(tr.PANEL), "worker_panel_oddyears.csv")
FAM = os.path.join(os.path.dirname(tr.PANEL), "psid_family_year.parquet")


def load_psid():
    """Men, SRC sample, even and odd years together, relative log earnings by year (as tr.residualize), self-employment
    and family state attached."""
    W, floor = tr.load(1)
    W["src"] = "main"
    extra = pd.read_csv(tr.PANEL, usecols=["person_id", "year", "self_employment", "fid", "survey_year"])
    W = W.merge(extra, on=["person_id", "year"], how="left")
    cols = ["person_id", "year", "sex", "sample", "age", "labor_earnings", "education_years", "industry_code", "bea_code",
            "bea_split", "role"]
    O = pd.read_csv(ODD, usecols=lambda c: c in cols, low_memory=False)
    O = O[(O["sample"] == "SRC") & (O["sex"] == 1)].copy()
    O["src"] = "odd"
    O["educ4"] = pd.cut(O["education_years"], [-1, 11, 12, 15, 99], labels=["lt_hs", "hs", "some_col", "col"])
    O["ok"] = O["age"].between(*tr.AGE) & (O["labor_earnings"] >= floor)
    O["logy"] = np.log(O["labor_earnings"].where(O["ok"]))
    W = pd.concat([W, O], ignore_index=True)
    W = tr.residualize(W)
    F = pd.read_parquet(FAM, columns=["year", "fid", "state_fips"]).rename(columns={"year": "survey_year"})
    W = W.merge(F, on=["survey_year", "fid"], how="left")
    return W


def windows(W, h, origin, need_m2):
    """One row per man and start year t: change r(t+h) - r(t), origin industry from row t-2 or row t."""
    K = ["person_id", "year"]
    base = W[W["src"] == "main"][K + ["r", "ok", "age", "educ4", "industry_code", "bea_code", "self_employment",
                                      "state_fips"]]
    G = base.rename(columns={c: f"{c}_0" for c in base.columns if c not in K})
    end = W[K + ["r", "ok", "state_fips", "src"]].copy()
    end["year"] -= h
    G = G.merge(end.rename(columns={"r": "r_e", "ok": "ok_e", "state_fips": "state_e", "src": "src_e"}), on=K, how="inner")
    pre = base.copy()
    pre["year"] += 2
    G = G.merge(pre.rename(columns={c: f"{c}_m2" for c in base.columns if c not in K}), on=K, how="left")
    G["t"] = G["year"]
    ok = G["ok_0"].fillna(False).astype(bool) & G["ok_e"].fillna(False).astype(bool)
    if need_m2:
        ok &= G["ok_m2"].fillna(False).astype(bool)
    G = G[ok].copy()
    if origin == "m2":
        G["orig_bea"], G["orig_ind"], G["educ"] = G["bea_code_m2"], G["industry_code_m2"], G["educ4_m2"]
    else:
        G["orig_bea"], G["orig_ind"], G["educ"] = G["bea_code_0"], G["industry_code_0"], G["educ4_0"]
    S, _ = ic.series()
    at = lambda k: pd.Series(list(zip(G["orig_bea"], G["t"] + k)), index=G.index).map(S["sw"])
    G["dx"] = at(0) - at(-2)
    G = G[G["dx"].notna() & G["t"].between(1990, 2022)].copy()
    G["loss30"] = ((G["r_e"] - G["r_0"]) <= -0.3).astype(float) * 100
    G["self"] = G["self_employment_0"].isin([2, 3])
    # columns the shared helpers expect
    G["bea_code_m2"], G["industry_code_m2"], G["educ4_m2"] = G["orig_bea"], G["orig_ind"], G["educ"]
    G["age_band"] = (G["age_0"] // 5 * 5).astype(int)
    return G.reset_index(drop=True)


def slope(key, D):
    D = D.reset_index(drop=True)
    x = D["dx"].to_numpy(float)
    b, V, n = reg(D, D["loss30"].to_numpy(float), [np.maximum(x, 0), np.minimum(x, 0)])
    put(key, b[0], np.sqrt(V[0, 0]), n=n, mean=float(D["loss30"].mean()))
    big = (x >= A.BIG).astype(float)
    b2, V2, _ = reg(D, D["loss30"].to_numpy(float), [big, np.minimum(x, 0)])
    put(key + ".big", b2[0], np.sqrt(V2[0, 0]), n=int(big.sum()))
    return b[0]


def top_industries(k=10):
    """The ten industries that carry most of the identifying variation in the PSID estimate (ai_leverage.csv)."""
    L = pd.read_csv(os.path.join(tr.OUT, "ai_leverage.csv"))
    L = L[(L["measure"] == "sw") & (L["rank"] >= 1)].sort_values("rank")
    return set(L["bea_code"].head(k))


def psid_block():
    W = load_psid()
    two_m2 = windows(W, 2, "m2", True)
    two_0 = windows(W, 2, "0", False)
    one_0 = windows(W, 1, "0", False)
    one_m2 = windows(W, 1, "m2", True)
    for D in (two_m2, two_0, one_0, one_m2):
        D["mover"] = D["state_fips_0"].notna() & D["state_e"].notna() & (D["state_fips_0"] != D["state_e"])
    put("rc.mover_share", float(two_0["mover"].mean() * 100), k=1)
    put("rc.self_share", float(two_m2["self"].mean() * 100), k=1)
    yrs = lambda D: D["t"].between(1990, 2012)
    annual = lambda D: D["t"].between(1990, 1995) & (D["src_e"] == "main")
    oddsrc = lambda D: (D["t"] >= 2000) & (D["src_e"] == "odd") & D["t"].between(1990, 2012)
    # sequential
    slope("rc.seq.s0", two_m2)
    slope("rc.seq.s1", two_m2[yrs(two_m2)])
    slope("rc.seq.s2", two_m2[yrs(two_m2) & ~two_m2["self"]])
    slope("rc.seq.s3", two_0[yrs(two_0) & ~two_0["self"]])
    slope("rc.seq.s4", two_0[yrs(two_0) & ~two_0["self"] & ~two_0["mover"]])
    slope("rc.seq.s5a", one_0[annual(one_0) & ~one_0["self"] & ~one_0["mover"]])
    slope("rc.seq.s5b", one_0[(annual(one_0) | oddsrc(one_0)) & ~one_0["self"] & ~one_0["mover"]])
    # each step alone on the main design
    slope("rc.alone.s1", two_m2[yrs(two_m2)])
    slope("rc.alone.s2", two_m2[~two_m2["self"]])
    slope("rc.alone.s3", two_0)
    slope("rc.alone.s3b", two_0[two_0["ok_m2"].fillna(False).astype(bool)])   # origin at t, same men as S0
    slope("rc.alone.s4", two_m2[~two_m2["mover"]])
    slope("rc.alone.s5a", one_m2[annual(one_m2)])
    slope("rc.alone.s5b", one_m2[annual(one_m2) | ((one_m2["t"] >= 2000) & (one_m2["src_e"] == "odd"))])
    slope("rc.alone.s5c", two_m2[two_m2["t"].between(1990, 1995)])      # two-year changes, same start years as S5a
    # the main design restricted to the SIPP's window start years
    sy = [1996, 1997, 2004, 2005, 2009, 2010, 2014, 2018, 2020, 2021, 2022]
    slope("rc.psid_sipp_years", two_m2[two_m2["t"].isin(sy)])
    top = top_industries()
    S4 = two_0[yrs(two_0) & ~two_0["self"] & ~two_0["mover"]]
    slope("rc.seq.s4.top10", S4[S4["orig_bea"].isin(top)])
    slope("rc.seq.s4.rest", S4[~S4["orig_bea"].isin(top)])
    # who changes origin when the industry is coded at t: men whose industry at t differs from t-2
    sw = two_0[two_0["bea_code_m2"].notna()]
    chg = (two_m2.set_index(["person_id", "t"])["orig_bea"])
    put("rc.orig_differs", float((pd.Series(list(zip(two_0["person_id"], two_0["t"]))).map(chg).astype(str)
                                  != two_0["orig_bea"].astype(str).to_numpy()).mean() * 100), k=1)
    A.flush("recon_psid")


def cps_block():
    # (b) heads and husbands only, and (a) attrition
    os.makedirs(A.DL, exist_ok=True)
    cpi = pd.read_csv(tr.CPI).set_index("year")["cpi_u_2025"]
    floor = 2000.0 / cpi.loc[1992]
    m90, m02, m07 = CP.code_maps()
    bm = CP.bea_maps()
    L = pd.read_parquet(os.path.join(CP.CPSD, "asec_links.parquet"))
    good = [y for y, n in L["asec_year"].value_counts().items() if n > 10000]
    S, _ = ic.series()
    rows = []
    for t in sorted(good):
        fs = [os.path.join(CP.CPSD, f) for f in sorted(os.listdir(CP.CPSD))
              if f.startswith(f"asec_{t}_") and not any(s in f for s in ("research", "bridge"))]
        for f in fs:
            c = pd.read_parquet(f, columns=["ph_seq", "pppos", "age", "sex", "a_hga", "a_hgc", "pearnval", "ljcw",
                                            "industry", "h_mis", "a_exprrp", "i_ernval", "i_wsval", "i_seval",
                                            "i_frmval", "income_year", "asec_year", "file"]
                                if "a_hgc" in __import__("pyarrow.parquet", fromlist=["x"]).read_schema(f).names
                                else ["ph_seq", "pppos", "age", "sex", "a_hga", "pearnval", "ljcw", "industry", "h_mis",
                                      "a_exprrp", "i_ernval", "i_wsval", "i_seval", "i_frmval", "income_year",
                                      "asec_year", "file"])
            if "a_hgc" not in c:
                c["a_hgc"] = 1
            c["educ4"] = CP.educ4(c)
            c = c[(c["sex"] == 1) & c["age"].between(25, 60) & c["h_mis"].between(1, 4) & (c["ljcw"] == 1)]
            c = c[c["pearnval"] / c["income_year"].map(cpi) >= floor]
            Lt = L[(L["asec_year"] == t)][["file_t", "ph_seq_t", "pppos_t"]].drop_duplicates()
            Lt["matched"] = 1.0
            c = c.merge(Lt, left_on=["file", "ph_seq", "pppos"], right_on=["file_t", "ph_seq_t", "pppos_t"], how="left")
            c["matched"] = c["matched"].fillna(0.0)
            rows.append(c)
    C = pd.concat(rows, ignore_index=True)
    ind, ay = C["industry"].astype(int), C["asec_year"]
    c00 = pd.Series(np.where(ay <= 2002, ind.map(m90), np.where(ay <= 2008, ind.map(m02), ind.map(m07))), index=C.index)
    C["bea"] = c00.map(lambda v: bm["census2000"].get(int(v)) if np.isfinite(v) else None).where(C["industry"] > 0)
    C["t"] = C["income_year"].astype(int)
    at = lambda k: pd.Series(list(zip(C["bea"], C["t"] + k)), index=C.index).map(S["sw"])
    C["dx"] = at(0) - at(-2)
    C = C[C["dx"].notna() & ~C["bea"].isin(["GOV", "HH"]) & (C["t"] >= 1990)].reset_index(drop=True)
    C["bea_code_m2"], C["industry_code_m2"], C["educ4_m2"] = C["bea"], C["industry"], C["educ4"]
    C["age_band"] = (C["age"] // 5 * 5).astype(int)
    C["person_id"] = np.arange(len(C))
    x = C["dx"].to_numpy(float)
    y = C["matched"].to_numpy(float) * 100
    put("rc.cps.match_rate", float(y.mean()), k=1)
    b, V, n = reg(C, y, [np.maximum(x, 0), np.minimum(x, 0)])
    put("rc.cps.match", b[0], np.sqrt(V[0, 0]), n=n, mean=float(y.mean()))
    big = (x >= A.BIG).astype(float)
    b, V, n = reg(C, y, [big, np.minimum(x, 0)])
    put("rc.cps.match.big", b[0], np.sqrt(V[0, 0]), n=int(big.sum()))
    # earnings at t of the men who are not matched, relative to those who are (log points), and by exposure
    C["le"] = np.log(C["pearnval"] / C["income_year"].map(cpi))
    put("rc.cps.unmatched_earn_gap", float((C.loc[C["matched"] == 0, "le"].mean() - C.loc[C["matched"] == 1, "le"].mean()) * 100), k=1)
    A.flush("recon_cps")


def cps_heads():
    """Re-run the CPS main test on heads and husbands only (the PSID universe)."""
    C, floor = CP.build()
    C = C[C["ok"]].reset_index(drop=True)
    # relationship comes from the first-year file
    rel = []
    for t in sorted(C["asec_year_x"].unique()):
        fs = [os.path.join(CP.CPSD, f) for f in sorted(os.listdir(CP.CPSD))
              if f.startswith(f"asec_{t}_") and not any(s in f for s in ("research", "bridge"))]
        for f in fs:
            r = pd.read_parquet(f, columns=["ph_seq", "pppos", "a_exprrp", "file"])
            r["ay0"] = t
            rel.append(r)
    R = pd.concat(rel, ignore_index=True)
    C = C.merge(R, left_on=["asec_year_x", "file", "ph_seq", "pppos"], right_on=["ay0", "file", "ph_seq", "pppos"], how="left", suffixes=("", "_r"))
    C = CP.resid(C)
    C["loss30"] = ((C["r1"] - C["r0"]) <= -0.3).astype(float) * 100
    S, _ = ic.series()
    C["t"] = C["income_year"].astype(int)
    at = lambda k: pd.Series(list(zip(C["bea"], C["t"] + k)), index=C.index).map(S["sw"])
    C["dx"] = at(0) - at(-2)
    C["bea_code_m2"], C["industry_code_m2"], C["educ4_m2"] = C["bea"], C["industry"], C["educ4"]
    C["age_band"] = (C["age"] // 5 * 5).astype(int)
    C["person_id"] = np.arange(len(C))
    D = C[(C["ljcw"] == 1) & ~C["imputed"] & C["dx"].notna() & C["bea"].notna() & ~C["bea"].isin(["GOV", "HH"])
          & (C["t"] >= 1990)]
    slope("rc.cps.all", D)
    slope("rc.cps.heads", D[D["a_exprrp"].isin([1, 2, 3])])
    slope("rc.cps.h1", D[D["t"] <= 1995])
    top = top_industries()
    slope("rc.cps.top10", D[D["bea"].isin(top)])
    slope("rc.cps.rest", D[~D["bea"].isin(top)])
    A.flush("recon_cps2")


def main():
    only = os.environ.get("ONLY", "")
    run = lambda k: not only or k in only.split(",")
    if run("psid"):
        psid_block()
    if run("cps"):
        cps_block()
    if run("cps2"):
        cps_heads()
    RV.stamp("ai_reconcile.py")


if __name__ == "__main__":
    main()
