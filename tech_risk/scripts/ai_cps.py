"""Replication of the main large-loss result for software rises in the matched March CPS (item 7 of the 2026-12-09
review): a different survey, more men, one-year instead of two-year changes.

Sample: men 25-60 in ASEC year t and t+1, linked across adjacent Marches (cps/data/asec_links.parquet, Madrian and
Lefgren 2008; pairs exist for income years 1987-1992 and 1995-2013), earnings (PEARNVAL) of at least $2,000 of 1992
in both income years, no imputed earnings items in either year, private wage and salary workers on the longest job
of the first year (class of worker 1; the self-employed are a separate check), industry mapped to the PSID's BEA
industries.
Industry: longest job in the first income year y. Census 1980 codes (ASEC to 2002) go through the Census crosswalk
to Census 2000 codes, ASEC 2003-2013 2002/2007 codes to Census 2000 codes, ASEC 2014 2012 codes directly; then the
PSID crosswalk psid/crosswalks/industry_to_bea.csv. A code that spans BEA industries takes its largest-weight
industry (first listed on ties).
Exposure: the industry's software/sales rise over y-2 to y (before the change from y to y+1), as in the PSID.
Outcome: one-year change in log real earnings relative to men of the same age (year-specific age cubic); a large loss
is a fall of 30 log points or more. Regression and dummies as in the PSID (industry, year, five-year age band, four
education groups), clustered by industry; wild bootstrap by industry.

Usage: python3 -I tech_risk/scripts/ai_cps.py   -> tech_risk/output/ai_est_cps.csv
"""
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ai_changes as A  # noqa: E402
import ai_review as RV  # noqa: E402
import intensity_changes as ic  # noqa: E402
import tech_risk as tr  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
CPSD = os.path.join(ROOT, "cps", "data")
XW_URL = "https://www2.census.gov/programs-surveys/demo/guidance/industry-occupation/industry-crosswalk-90-00-02-07-12.xls"
COLS = ["asec_year", "income_year", "ph_seq", "pppos", "age", "sex", "a_hga", "a_hgc", "pearnval", "ljcw", "industry",
        "i_ernval", "i_wsval", "i_seval", "i_frmval", "file"]


def code_maps():
    """1990 (= 1980 for nearly all codes), 2002 and 2007 Census codes -> Census 2000 code (first listed)."""
    f = os.path.join(A.DL, "industry-crosswalk-90-00-02-07-12.xls")
    if not os.path.exists(f):
        import subprocess
        subprocess.run(["curl", "-sfL", "-A", "Mozilla/5.0", "-o", f, XW_URL], check=True)
    x = pd.read_excel(f, header=None, dtype=str).fillna("")
    start = x.index[x[0].str.strip() == "1990 Census"][0] + 1
    m90, m02, m07 = {}, {}, {}
    for _, r in x.iloc[start:].iterrows():
        c00 = re.sub(r"\D", "", r[2])
        if not c00:
            continue
        c00 = int(c00)
        for c in re.findall(r"\d{2,3}", r[0]):
            m90.setdefault(int(c), c00)
        for col, mp in ((5, m02), (8, m07)):
            c = re.sub(r"\D", "", r[col])
            if c:
                mp.setdefault(int(c), c00)
    return m90, m02, m07


def bea_maps():
    c = pd.read_csv(os.path.join(ROOT, "psid", "crosswalks", "industry_to_bea.csv"))
    c = c.sort_values(["vintage", "code", "weight"], ascending=[True, True, False]).drop_duplicates(["vintage", "code"])
    return {v: dict(zip(g["code"].astype(int), g["bea_code"])) for v, g in c.groupby("vintage")}


def educ4(c):
    hga = c["a_hga"]
    if c["asec_year"].iloc[0] <= 1991:
        yrs = hga - (c["a_hgc"] != 1).astype(int)
        return pd.Series(np.select([yrs >= 16, yrs >= 13, yrs >= 12], ["col", "some_col", "hs"], "lt_hs"), index=c.index)
    return pd.Series(np.select([hga >= 43, hga >= 40, hga >= 39], ["col", "some_col", "hs"], "lt_hs"), index=c.index)


def load_year(t):
    fs = [os.path.join(CPSD, f) for f in sorted(os.listdir(CPSD))
          if f.startswith(f"asec_{t}_") and not any(s in f for s in ("research", "bridge"))]
    out = []
    for f in fs:
        import pyarrow.parquet as pq
        have = set(pq.read_schema(f).names)
        c = pd.read_parquet(f, columns=[x for x in COLS if x in have])
        if "a_hgc" not in c:
            c["a_hgc"] = 1
        c["educ4"] = educ4(c)
        out.append(c)
    return pd.concat(out, ignore_index=True)


def build():
    L = pd.read_parquet(os.path.join(CPSD, "asec_links.parquet"))
    L = L[L["asec_year"].isin([y for y, n in L["asec_year"].value_counts().items() if n > 10000])]
    cpi = pd.read_csv(tr.CPI).set_index("year")["cpi_u_2025"]
    floor = 2000.0 / cpi.loc[1992]
    m90, m02, m07 = code_maps()
    bm = bea_maps()
    rows = []
    for t in sorted(L["asec_year"].unique()):
        a, b = load_year(t), load_year(t + 1)
        Lt = L[L["asec_year"] == t]
        a = a.merge(Lt, left_on=["file", "ph_seq", "pppos"], right_on=["file_t", "ph_seq_t", "pppos_t"])
        a = a.merge(b, left_on=["file_t1", "ph_seq_t1", "pppos_t1"], right_on=["file", "ph_seq", "pppos"], suffixes=("", "_1"))
        rows.append(a)
    C = pd.concat(rows, ignore_index=True)
    C = C[(C["sex"] == 1) & C["age"].between(25, 60)].copy()
    imp = lambda s: (C[[f"i_ernval{s}", f"i_wsval{s}", f"i_seval{s}", f"i_frmval{s}"]].fillna(0) != 0).any(axis=1)
    C["imputed"] = imp("") | imp("_1")
    y0 = C["income_year"]
    C["e0"] = C["pearnval"] / y0.map(cpi)                    # 2025 dollars (cpi_u_2025 = price level / 2025 level)
    C["e1"] = C["pearnval_1"] / C["income_year_1"].map(cpi)
    C["ok"] = (C["e0"] >= floor) & (C["e1"] >= floor)
    # industry -> Census 2000 code -> BEA
    ind, ay = C["industry"].astype(int), C["asec_year_x"]   # industry is from the first-year file
    c00 = np.where(ay <= 2002, ind.map(m90), np.where(ay <= 2008, ind.map(m02), np.where(ay <= 2013, ind.map(m07), np.nan)))
    c00 = pd.Series(c00, index=C.index)
    bea = c00.map(lambda v: bm["census2000"].get(int(v)) if np.isfinite(v) else None)
    b12 = ind.map(bm["census2012"])
    C["bea"] = np.where(ay >= 2014, b12, bea)
    C["bea"] = C["bea"].where(C["industry"] > 0)
    return C, floor


def resid(C):
    """Relative log earnings: log real earnings minus an income-year-specific cubic in age (fitted on the sample)."""
    for s, yc, ac in [("0", "income_year", "age"), ("1", "income_year_1", "age_1")]:
        r = np.full(len(C), np.nan)
        for y, idx in C.groupby(yc).groups.items():
            S = C.loc[idx]
            a = (S[ac].to_numpy(float) - 40) / 10
            X = np.column_stack([a ** p for p in range(4)])
            ly = np.log(S[f"e{s}"].to_numpy(float))
            bb, *_ = np.linalg.lstsq(X, ly, rcond=None)
            r[C.index.get_indexer(idx)] = ly - X @ bb
        C[f"r{s}"] = r
    return C


def main():
    os.makedirs(A.DL, exist_ok=True)
    C, floor = build()
    C = C[C["ok"]].reset_index(drop=True)
    put = A.put
    put("cps.n_linked_men", len(C), k=0)
    C = resid(C)
    C["g"] = C["r1"] - C["r0"]
    C["loss30"] = (C["g"] <= -0.3).astype(float)
    C["gain30"] = (C["g"] >= 0.3).astype(float)
    C["g_ann"] = C["g"] * 100
    S, _ = ic.series()
    C["t"] = C["income_year"].astype(int)
    at = lambda k: pd.Series(list(zip(C["bea"], C["t"] + k)), index=C.index).map(S["sw"])
    C["dx_sw"] = at(0) - at(-2)
    # columns the PSID helpers expect
    C["bea_code_m2"], C["industry_code_m2"], C["educ4_m2"] = C["bea"], C["industry"], C["educ4"]
    C["age_band"] = (C["age"] // 5 * 5).astype(int)
    C["person_id"] = np.arange(len(C))
    for nm, sel in [("main", (C["ljcw"] == 1) & ~C["imputed"]), ("withimp", C["ljcw"] == 1),
                    ("withself", C["ljcw"].isin([1, 5, 6]) & ~C["imputed"])]:
        D = C[sel & C["dx_sw"].notna() & C["bea"].notna() & ~C["bea"].isin(["GOV", "HH"])].reset_index(drop=True)
        D = D[D["t"] >= 1987].reset_index(drop=True)
        dx = D["dx_sw"].to_numpy(float)
        post = (D["t"] >= A.SPLIT).to_numpy(float)
        put(f"cps.{nm}.n", len(D), k=0)
        put(f"cps.{nm}.n_post", int(post.sum()), k=0)
        for oc in ["loss30", "gain30", "g_ann"]:
            y = D[oc].to_numpy(float) * (100 if oc != "g_ann" else 1)
            A.est(f"cps.{nm}.{oc}", D, y, A.rise_cols(dx, post), boot=(nm == "main" and oc == "loss30"))
            if nm == "main":
                b, V, n = A.reg(D, y, RV.band_cols(dx, post))
                put(f"cps.main.{oc}.band", b[0], np.sqrt(V[0, 0]), n=int(((dx >= A.BIG) & (post == 1)).sum()))
        if nm == "main":
            pm = post == 1
            put("cps.main.rate", float(D["loss30"][pm].mean() * 100), k=1)
            put("cps.main.share_big", float((dx[pm] >= A.BIG).mean() * 100), k=1)
            put("cps.main.n_ind", D["bea"].nunique(), k=0)
            for a_, z_, lab in [(1990, 2001, "h1"), (2002, 2013, "h2")]:
                pe = ((D["t"] >= a_) & (D["t"] <= z_)).to_numpy(float)
                b, V, n = A.reg(D, D["loss30"].to_numpy(float) * 100, A.rise_cols(dx, pe) + [dx * (post - pe)])
                put(f"cps.main.loss30.{lab}", b[0], np.sqrt(V[0, 0]), n=int(pe.sum()))
            put("cps.self_share", float((C["ljcw"].isin([5, 6]) & (C["t"] >= 1990)).mean() * 100), k=1)
    A.flush("cps")
    RV.stamp("ai_cps.py")


if __name__ == "__main__":
    main()
