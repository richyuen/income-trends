"""Head and spouse/partner self-employment on the main job, by family-year, from PSID extract J368162 (extract 7).

Usage: python3 -I psid/scripts/build_selfemp.py RAW_DIR7 [OUT_DIR]
RAW_DIR7 holds J368162.do and J368162.txt (All Individuals Data). Writes OUT_DIR/psid_selfemp_family_year.parquet
(default /mnt/project-files/psid), one row per (survey year, family interview number), merged 1:1 into the worker
panel by build_worker_panel.py.

The question (all confirmed in the PSID online codebook, 2026-12-09): "Do you work for someone else, yourself, or
what?" on the main job. Codes 1 someone else (only), 2 both someone else and self, 3 self(-employed) only;
8/9 DK/NA and 0 inapplicable are set to missing.
  Head, current main job, surveys 1968-2001: V198 ... ER17221 (labels SELF-EMPLOYED, WORK SELF/OTR? (HD-E))
  Head, last main job of a head not working now (unemployed), 1984-2001: V10607 ... ER17535 (HD-U)
  Head, current or most recent main job ("job 1"), 2003-2023: ER21147 ... ER82186 (BC22)
  Spouse, current main job, 1976 and 1979-2001: V4844, V6592 ... ER17791 (WF-E); not asked 1968-1975, 1977-1978
  Spouse, last main job if not working now, 1984-2001: V10807 ... ER18106 (WF-U)
  Spouse, current or most recent main job, 2003-2023: ER21397 ... ER82505 (DE22)
  1994-1996: heads/spouses with two main jobs answer a follow-up for "that main job" (B4C/D4C, C12C/E12C); it
  replaces a code-2 answer when it is 1 or 3.
  Incorporated (1 unincorporated, 2 corporation), asked of the self-employed: head 1975-1976, 1985-2023; spouse
  2003-2023.
Up to 2001 a person who is not working at the interview has the main-job item only if unemployed (the HD-U/WF-U
item); from 2003 the item covers the current or most recent main job of anyone who worked in the past two years.
selfemp_*_src says which item the value came from.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/mnt/project-files/psid")
JOB = "J368162"

YEARS = [1968, 1969, 1970, 1971, 1972, 1973, 1974, 1975, 1976, 1977, 1978, 1979, 1980, 1981, 1982, 1983, 1984,
         1985, 1986, 1987, 1988, 1989, 1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1999, 2001, 2003, 2005,
         2007, 2009, 2011, 2013, 2015, 2017, 2019, 2021, 2023]
INTERVIEW = ("ER30001 ER30020 ER30043 ER30067 ER30091 ER30117 ER30138 ER30160 ER30188 ER30217 ER30246 ER30283 "
             "ER30313 ER30343 ER30373 ER30399 ER30429 ER30463 ER30498 ER30535 ER30570 ER30606 ER30642 ER30689 "
             "ER30733 ER30806 ER33101 ER33201 ER33301 ER33401 ER33501 ER33601 ER33701 ER33801 ER33901 ER34001 "
             "ER34101 ER34201 ER34301 ER34501 ER34701 ER34901 ER35101").split()


def ymap(years, names):
    names = names.split()
    assert len(years) == len(names), (years, names)
    return dict(zip(years, names))


Y8401 = [y for y in YEARS if 1984 <= y <= 2001]
Y03 = [y for y in YEARS if y >= 2003]
HEAD_E = ymap([y for y in YEARS if y <= 2001] + Y03,
              "V198 V641 V1280 V1986 V2584 V3117 V3532 V3970 V4461 V5376 V5875 V6493 V7096 V7707 V8375 V9006 "
              "V10456 V11640 V13049 V14149 V15157 V16658 V18096 V19396 V20696 V22451 ER2074 ER5073 ER7169 ER10086 "
              "ER13210 ER17221 ER21147 ER25129 ER36134 ER42169 ER47482 ER53182 ER60197 ER66198 ER72198 ER78203 "
              "ER82186")
HEAD_U = ymap(Y8401, "V10607 V11760 V13156 V14254 V15325 V16840 V18264 V19564 V20864 V22652 ER2341 ER5340 ER7436 "
                     "ER10354 ER13495 ER17535")
SP_E = ymap([1976] + [y for y in YEARS if 1979 <= y <= 2001] + Y03,
            "V4844 V6592 V7194 V7880 V8539 V9189 V10674 V12003 V13228 V14324 V15459 V16977 V18398 V19698 V20998 "
            "V22804 ER2568 ER5567 ER7663 ER10568 ER13722 ER17791 ER21397 ER25387 ER36392 ER42421 ER47739 ER53445 "
            "ER60460 ER66473 ER72475 ER78517 ER82505")
SP_U = ymap(Y8401, "V10807 V12123 V13324 V14418 V15627 V17159 V18566 V19866 V21166 V23005 ER2835 ER5834 ER7930 "
                   "ER10836 ER14007 ER18106")
# 1994-1996 follow-up for people with more than one main job: (employed item, unemployed item)
HEAD_C = {1994: ("ER2076", "ER2343"), 1995: ("ER5075", "ER5342"), 1996: ("ER7171", "ER7438")}
SP_C = {1994: ("ER2570", "ER2837"), 1995: ("ER5569", "ER5836"), 1996: ("ER7665", "ER7932")}
HEAD_CORP = ymap([1975, 1976] + [y for y in YEARS if y >= 1985],
                 "V3972 V4472 V11641 V13050 V14150 V15158 V16659 V18097 V19397 V20697 V22452 ER2077 ER5076 ER7172 "
                 "ER10087 ER13211 ER17222 ER21148 ER25130 ER36135 ER42170 ER47483 ER53183 ER60198 ER66199 ER72199 "
                 "ER78204 ER82187")
SP_CORP = ymap(Y03, "ER21398 ER25388 ER36393 ER42422 ER47740 ER53446 ER60461 ER66474 ER72476 ER78518 ER82506")


def code(s):
    return s.where(s.isin([1, 2, 3]))


def person(df, y, E, U, C):
    """Self-employment code and source for one role in survey year y."""
    v = code(df[E[y]]) if y in E else pd.Series(np.nan, index=df.index)
    src = pd.Series(np.where(v.notna(), "current" if y <= 2001 else "current_or_recent", None), index=df.index)
    if y in C:   # two main jobs: the follow-up says which kind "that main job" is
        f = code(df[C[y][0]])
        v = v.where(~((v == 2) & f.isin([1, 3])), f)
    if y in U:
        u = code(df[U[y]])
        if y in C:
            f = code(df[C[y][1]])
            u = u.where(~((u == 2) & f.isin([1, 3])), f)
        fill = v.isna() & u.notna()
        v = v.where(~fill, u)
        src = src.where(~fill, "last_job")
    return v, src


def corp(df, y, M):
    return df[M[y]].where(df[M[y]].isin([1, 2])) if y in M else pd.Series(np.nan, index=df.index)


def main():
    dos = [RAW / f"{JOB}.do"] if (RAW / f"{JOB}.do").exists() else \
        [f for f in RAW.glob("J*.do") if re.fullmatch(r"J\d+\.do", f.name)]
    assert len(dos) == 1, f"{RAW}: expected {JOB}.do or exactly one J*.do, found {dos}"
    do = dos[0].read_text()
    pos = {m[0]: (int(m[1]) - 1, int(m[2])) for m in re.findall(r"(\w+)\s+(\d+)\s*-\s*(\d+)", do)}
    need = list(dict.fromkeys(INTERVIEW + list(HEAD_E.values()) + list(HEAD_U.values()) + list(SP_E.values())
                              + list(SP_U.values()) + [v for p in list(HEAD_C.values()) + list(SP_C.values()) for v in p]
                              + list(HEAD_CORP.values()) + list(SP_CORP.values())))
    missing = [v for v in need if v not in pos]
    assert not missing, missing
    df = pd.read_fwf(dos[0].with_suffix(".txt"), colspecs=[pos[v] for v in need], names=need, header=None)
    print("rows", len(df))
    out = []
    for y, iv in zip(YEARS, INTERVIEW):
        d = df[df[iv] > 0]
        h, hs = person(d, y, HEAD_E, HEAD_U, HEAD_C)
        w, ws = person(d, y, SP_E, SP_U, SP_C)
        r = pd.DataFrame({"year": y, "fid": d[iv], "selfemp_h": h, "selfemp_h_src": hs, "selfemp_w": w,
                          "selfemp_w_src": ws, "corp_h": corp(d, y, HEAD_CORP), "corp_w": corp(d, y, SP_CORP)})
        # family variables: every member of a family carries the same values; check, then keep one row per family
        for c in ["selfemp_h", "selfemp_w"]:
            nun = r.groupby("fid")[c].nunique()
            assert (nun <= 1).all(), (y, c, int((nun > 1).sum()))
        out.append(r.drop_duplicates("fid"))
    res = pd.concat(out, ignore_index=True)
    for c in ["selfemp_h", "selfemp_w", "corp_h", "corp_w"]:
        res[c] = pd.to_numeric(res[c]).astype("Int64")
    t = res.groupby("year").agg(n_h=("selfemp_h", "count"), self_h=("selfemp_h", lambda s: (s >= 2).mean()),
                                n_w=("selfemp_w", "count"), self_w=("selfemp_w", lambda s: (s >= 2).mean()))
    print(t.round(3).to_string())
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_parquet(OUT / "psid_selfemp_family_year.parquet", index=False)
    print("wrote", OUT / "psid_selfemp_family_year.parquet", len(res))


if __name__ == "__main__":
    main()
