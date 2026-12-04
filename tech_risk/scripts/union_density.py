"""Union density (share of wage and salary workers who are union members) by BEA industry and year, 1983-2024, from
the Union Membership and Coverage Database (Hirsch, Macpherson and Even, unionstats.com; CPS outgoing rotation
groups), industry files ind_YYYY.xlsx.

Industry codes: 1983-2002 files use 1980/1990 Census codes (3-digit), mapped to BEA through the 1990 codes carried
by this project's 2000-code crosswalk rows; 2003-2024 files use 2002/2007/2012/2017 Census codes (4-digit), mapped
with the 2012-code crosswalk, else the 2000-code crosswalk (2000 code x 10). Each BEA industry's density is the
employment-weighted mean over the Census industries mapped to it (crosswalk weight x CPS employment).

Usage: python3 -I tech_risk/scripts/union_density.py UNION_DIR  -> tech_risk/output/union_density_bea.csv
Cite: Barry T. Hirsch, David A. Macpherson and William E. Even, Union Membership and Coverage Database from the CPS.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
XW = os.path.join(ROOT, "psid", "crosswalks")
OUT = os.path.join(ROOT, "tech_risk", "output")


def crosswalks():
    tb = pd.read_csv(os.path.join(XW, "industry_to_bea.csv"))
    cw = pd.read_csv(os.path.join(XW, "industry_crosswalk.csv"))
    tb = tb[tb["bea_code"].notna()]
    # 1990 codes -> BEA, via 2000-code rows that carry the 1990 code
    c00 = cw[(cw["vintage"] == "census2000") & cw["ind1990"].notna()][["code", "ind1990"]]
    m90 = c00.merge(tb[tb["vintage"] == "census2000"][["code", "bea_code", "weight"]], on="code")
    m90 = m90.groupby(["ind1990", "bea_code"])["weight"].sum().reset_index()
    m90["weight"] = m90["weight"] / m90.groupby("ind1990")["weight"].transform("sum")
    m90 = m90.rename(columns={"ind1990": "cic"})
    # 4-digit codes: 2012 crosswalk, else 2000 code x 10
    m12 = tb[tb["vintage"] == "census2012"][["code", "bea_code", "weight"]].rename(columns={"code": "cic"})
    m00 = tb[tb["vintage"] == "census2000"][["code", "bea_code", "weight"]].assign(cic=lambda d: d["code"] * 10)
    m00 = m00[~m00["cic"].isin(m12["cic"])][["cic", "bea_code", "weight"]]
    return m90, pd.concat([m12, m00], ignore_index=True)


def main(src):
    m90, m4 = crosswalks()
    rows, cover = [], []
    for y in range(1983, 2030):
        f = os.path.join(src, f"ind_{y}.xlsx")
        if not os.path.exists(f):
            continue
        d = pd.read_excel(f, header=None, skiprows=3).iloc[:, :8]
        d.columns = ["cic", "title", "obs", "emp", "mem", "cov", "pmem", "pcov"]
        d["cic"] = pd.to_numeric(d["cic"], errors="coerce")
        d = d[d["cic"].notna() & pd.to_numeric(d["emp"], errors="coerce").notna()].copy()
        d[["emp", "mem", "cov"]] = d[["emp", "mem", "cov"]].astype(float)
        m = (m90 if y <= 2002 else m4).merge(d, on="cic")
        cover.append(dict(year=y, emp_matched=m.groupby("cic")["emp"].first().sum() / d["emp"].sum()))
        m["e"] = m["emp"] * m["weight"]
        m["mw"] = m["mem"] * m["weight"]
        m["cw"] = m["cov"] * m["weight"]
        g = m.groupby("bea_code")[["e", "mw", "cw"]].sum()
        rows.append(pd.DataFrame(dict(year=y, bea_code=g.index, emp=g["e"], union_mem=g["mw"] / g["e"],
                                      union_cov=g["cw"] / g["e"])))
    U = pd.concat(rows, ignore_index=True)
    U.to_csv(os.path.join(OUT, "union_density_bea.csv"), index=False, float_format="%.5g")
    print(pd.DataFrame(cover).describe().round(3))
    print(U.groupby("year")["bea_code"].nunique().describe())


if __name__ == "__main__":
    main(sys.argv[1])
