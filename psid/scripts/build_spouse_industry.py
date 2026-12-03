"""Spouse/partner main-job industry by family-year, from PSID extract J367939 (extract 5).

Usage: python3 -I psid/scripts/build_spouse_industry.py RAW_DIR5 [OUT_DIR]
RAW_DIR5 holds J367939.do and J367939.txt (All Individuals Data, 85,536 rows). Writes
OUT_DIR/psid_spouse_industry_family_year.parquet (default /mnt/project-files/psid), one row per
(survey year, family interview number), merged 1:1 into the worker panel by build_worker_panel.py.

Variables (all confirmed in the PSID online codebook, 2026-12-02):
  1968-1970  V243_B, V609_B, V1367_B: retrospective 1970 Census 3-digit (selected wives only)
  1971-1980  V2075_A ... V7199_A retrospective 3-digit, and V2075 ... V7199 original PSID 2-digit codes
  1981-2001  V7886 ... ER17797: 1970 Census 3-digit ("INDUSTRY (WF-E)", "MAIN IND:3 DIGT(W-E)")
  2003-2015  ER21396 ... ER60458: Census 2000 3-digit ("MAIN IND FOR JOB 1: 2000 CODE (WF/SP)")
  2017-2023  ER66471 ... ER82501: Census 2012 4-digit ("MAIN IND FOR JOB 1: 2012 CODE (SP)")
0 = inapplicable and 999/9999 = NA/DK are set to missing.
"""
import re
import sys
from pathlib import Path

import pandas as pd

RAW = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/mnt/project-files/psid")

YEARS = [1968, 1969, 1970, 1971, 1972, 1973, 1974, 1975, 1976, 1977, 1978, 1979, 1980, 1981, 1982, 1983, 1984,
         1985, 1986, 1987, 1988, 1989, 1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1999, 2001, 2003, 2005,
         2007, 2009, 2011, 2013, 2015, 2017, 2019, 2021, 2023]
INTERVIEW = ("ER30001 ER30020 ER30043 ER30067 ER30091 ER30117 ER30138 ER30160 ER30188 ER30217 ER30246 ER30283 "
             "ER30313 ER30343 ER30373 ER30399 ER30429 ER30463 ER30498 ER30535 ER30570 ER30606 ER30642 ER30689 "
             "ER30733 ER30806 ER33101 ER33201 ER33301 ER33401 ER33501 ER33601 ER33701 ER33801 ER33901 ER34001 "
             "ER34101 ER34201 ER34301 ER34501 ER34701 ER34901 ER35101").split()
RETRO = {1968: "V243_B", 1969: "V609_B", 1970: "V1367_B", 1971: "V2075_A", 1972: "V2673_A", 1973: "V3184_A",
         1974: "V3602_A", 1975: "V4056_A", 1976: "V4606_A", 1977: "V5508_A", 1978: "V6040_A", 1979: "V6597_A",
         1980: "V7199_A"}
ORIG2D = {1971: "V2075", 1972: "V2673", 1973: "V3184", 1974: "V3602", 1975: "V4056", 1976: "V4606",
          1977: "V5508", 1978: "V6040", 1979: "V6597", 1980: "V7199"}
CURRENT = dict(zip(YEARS[13:], ("V7886 V8545 V9195 V10679 V12015 V13234 V14330 V15465 V16983 V18404 V19704 V21004 "
                                "V22810 ER4049 ER6889 ER9140 ER12117 ER13728 ER17797 ER21396 ER25386 ER36391 "
                                "ER42420 ER47737 ER53443 ER60458 ER66471 ER72473 ER78513 ER82501").split()))


def vint(y):
    return "census1970" if y <= 2001 else ("census2000" if y <= 2015 else "census2012")


def main():
    dos = [RAW / "J367939.do"] if (RAW / "J367939.do").exists() else \
        [f for f in RAW.glob("J*.do") if re.fullmatch(r"J\d+\.do", f.name)]
    assert len(dos) == 1, f"{RAW}: expected J367939.do or exactly one J*.do, found {dos}"
    do = dos[0].read_text()
    pos = {m[0]: (int(m[1]) - 1, int(m[2])) for m in re.findall(r"(\w+)\s+(\d+)\s*-\s*(\d+)", do)}
    need = INTERVIEW + list(RETRO.values()) + list(ORIG2D.values()) + list(CURRENT.values())
    missing = [v for v in need if v not in pos]
    assert not missing, missing
    df = pd.read_fwf(dos[0].with_suffix(".txt"), colspecs=[pos[v] for v in need], names=need, header=None)
    print("rows", len(df))
    out = []
    for y, iv in zip(YEARS, INTERVIEW):
        cols = {"code": RETRO.get(y) or CURRENT.get(y), "psid2d": ORIG2D.get(y)}
        d = pd.DataFrame({"year": y, "fid": df[iv], "indus_sp": df[cols["code"]],
                          "indus_sp_psid2d": df[cols["psid2d"]] if cols["psid2d"] else pd.NA})
        d = d[d.fid > 0]
        # family variable: every member of a family carries the same value; check, then keep one row per family
        nun = d.groupby("fid").indus_sp.nunique()
        assert (nun <= 1).all(), (y, int((nun > 1).sum()))
        d = d.drop_duplicates("fid")
        na = 9999 if y >= 2017 else 999
        d["indus_sp"] = d.indus_sp.where((d.indus_sp > 0) & (d.indus_sp != na))
        if cols["psid2d"]:
            d["indus_sp_psid2d"] = d.indus_sp_psid2d.where(d.indus_sp_psid2d.between(1, 98))
        d["indus_sp_vint"] = vint(y)
        d["indus_sp_retro"] = y <= 1980
        out.append(d)
    res = pd.concat(out, ignore_index=True)
    res = res[res.indus_sp.notna() | res.indus_sp_psid2d.notna()]
    for c in ["indus_sp", "indus_sp_psid2d"]:
        res[c] = pd.to_numeric(res[c]).astype("Int64")
    print(res.groupby("year").agg(n=("indus_sp", "count"), n2d=("indus_sp_psid2d", "count")).T.to_string())
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_parquet(OUT / "psid_spouse_industry_family_year.parquet", index=False)
    print("wrote", OUT / "psid_spouse_industry_family_year.parquet", len(res))


if __name__ == "__main__":
    main()
