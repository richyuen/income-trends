"""Head's reason the last job ended, tenure with the present employer and union status of the main job, by
family-year, from PSID extract J368180 (extract 8, family file items only; 2026-12-09).

Usage: python3 -I psid/scripts/build_jobreasons.py RAW_DIR8 [OUT_DIR]
RAW_DIR8 holds J368180.do and J368180.txt. Writes OUT_DIR/psid_jobreasons_family_year.parquet (default
/mnt/project-files/psid): one row per (survey year, family interview number), heads only.

Items (all confirmed in the PSID online codebook, 2026-12-09; codes 1 company folded/moved/out of business,
2 strike/lockout, 3 laid off/fired, 4 quit/resigned/retired, 7 other, 8 job completed/seasonal/temporary,
9 DK/NA, 0 inapplicable):
  why_unemp   head not working now: why the last job ended (C15 / BC51 HD-U), 1988-2023
  why_prev    head working now: why he left his previous employer (B55 HD-E), 1988-2001
  why_job2-4  2003-2023 job history: why the job with the 2nd-4th employer of the past two years ended (BC51)
Tenure with the present employer, head working for someone else: B23/BC41 years, months (1994-2023; one unit
reported, 98/99 DK/NA); 1988-1993 from the month and year he began with the present employer (B24).
Union: B7 main job covered by a union contract, B8 belongs to a union (1 yes, 5 no), 1988-2023.
In a family-only Data Center extract each year's block is its own set of records, keyed by that year's interview
number; rows of different years are not linked.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/mnt/project-files/psid")
JOB = "J368180"
Y = [1988, 1989, 1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1999, 2001, 2003, 2005, 2007, 2009, 2011, 2013,
     2015, 2017, 2019, 2021, 2023]
Y01 = [y for y in Y if y <= 2001]
Y03 = [y for y in Y if y >= 2003]
Y94 = [y for y in Y if y >= 1994]
Y8893 = [y for y in Y if y <= 1993]
m = lambda ys, s: dict(zip(ys, s.split()))
IDV = m(Y, "V14802 V16302 V17702 V19002 V20302 V21602 ER2002 ER5002 ER7002 ER10002 ER13002 ER17002 ER21002 "
           "ER25002 ER36002 ER42002 ER47302 ER53002 ER60002 ER66002 ER72002 ER78002 ER82002")
ITEMS = {
    "why_unemp": m(Y, "V15328 V16843 V18267 V19567 V20867 V22655 ER4034 ER6874 ER9125 ER12102 ER13498 ER17538 "
                      "ER21184 ER25173 ER36178 ER42211 ER47524 ER53224 ER60239 ER66242 ER72242 ER78247 ER82234"),
    "why_prev": m(Y01, "V15240 V16741 V18179 V19479 V20779 V22551 ER4023 ER6863 ER9114 ER12091 ER13310 ER17321"),
    "why_job2": m(Y03, "ER21216 ER25205 ER36210 ER42241 ER47554 ER53254 ER60269 ER66272 ER72272 ER78277 ER82264"),
    "why_job3": m(Y03, "ER21248 ER25237 ER36242 ER42271 ER47584 ER53284 ER60299 ER66302 ER72302 ER78307 ER82294"),
    "why_job4": m(Y03, "ER21280 ER25269 ER36274 ER42301 ER47614 ER53314 ER60329 ER66332 ER72332 ER78337 ER82324"),
    "ten_y": m(Y94, "ER2098 ER5097 ER7193 ER10117 ER13243 ER17254 ER21171 ER25160 ER36165 ER42200 ER47513 ER53213 "
                    "ER60228 ER66231 ER72231 ER78236 ER82223"),
    "ten_m": m(Y94, "ER2099 ER5098 ER7194 ER10118 ER13244 ER17255 ER21172 ER25161 ER36166 ER42201 ER47514 ER53214 "
                    "ER60229 ER66232 ER72232 ER78237 ER82224"),
    "beg_mo": m(Y8893, "V15182 V16683 V18121 V19421 V20721 V22490"),
    "beg_yr": m(Y8893, "V15183 V16684 V18122 V19422 V20722 V22491"),
    "union_cov": m(Y, "V15160 V16661 V18099 V19399 V20699 V22454 ER2079 ER5078 ER7174 ER10089 ER13213 ER17224 "
                      "ER21150 ER25138 ER36143 ER42178 ER47491 ER53191 ER60206 ER66207 ER72207 ER78212 ER82195"),
    "union_mem": m(Y, "V15161 V16662 V18100 V19400 V20700 V22455 ER2080 ER5079 ER7175 ER10090 ER13214 ER17225 "
                      "ER21151 ER25139 ER36144 ER42179 ER47492 ER53192 ER60207 ER66208 ER72208 ER78213 ER82196"),
}


def main():
    do = (RAW / f"{JOB}.do").read_text(errors="replace")
    spec = {n: (int(a) - 1, int(b)) for n, a, b in re.findall(r"(\w+)\s+(\d+)\s*-\s*(\d+)", do.split("infix")[1].split("using")[0])}
    need = set(IDV.values()) | {v for d in ITEMS.values() for v in d.values()}
    miss = need - set(spec)
    assert not miss, f"variables missing from {JOB}.do: {sorted(miss)}"
    lines = (RAW / f"{JOB}.txt").read_text().splitlines()
    col = lambda v: pd.to_numeric(pd.Series([ln[spec[v][0]:spec[v][1]] for ln in lines]).str.strip(), errors="coerce")
    out = []
    for y in Y:
        d = pd.DataFrame({"survey_year": y, "fid": col(IDV[y])})
        for k, vm in ITEMS.items():
            d[k] = col(vm[y]) if y in vm else np.nan
        d = d[d["fid"] > 0]
        for k in ("why_unemp", "why_prev", "why_job2", "why_job3", "why_job4"):
            d[k] = d[k].where(d[k].isin([1, 2, 3, 4, 7, 8]))
        ty = d["ten_y"].where(d["ten_y"].between(1, 97))
        tm = d["ten_m"].where(d["ten_m"].between(1, 97))
        ten = ty.fillna(tm / 12)
        if y <= 1993:
            by = d["beg_yr"].where(d["beg_yr"].between(1, 95) | d["beg_yr"].between(1900, y))
            by = np.where(by < 100, 1900 + by, by)
            bm = d["beg_mo"].where(d["beg_mo"].between(1, 12)).fillna(6)
            ten = pd.Series((y - by) + (4 - bm) / 12, index=d.index).clip(lower=0)   # interviews mostly in spring
            ten = ten.where(~d["beg_yr"].isin([97]), np.nan)
        d["tenure_years"] = ten
        for k in ("union_cov", "union_mem"):
            d[k] = d[k].map({1: 1.0, 5: 0.0})
        d["displaced"] = d[["why_unemp", "why_prev", "why_job2", "why_job3", "why_job4"]].isin([1, 3]).any(axis=1).astype(float)
        d["quit"] = d[["why_unemp", "why_prev", "why_job2", "why_job3", "why_job4"]].isin([4]).any(axis=1).astype(float)
        d["job_ended"] = d[["why_unemp", "why_prev", "why_job2", "why_job3", "why_job4"]].notna().any(axis=1).astype(float)
        out.append(d.drop(columns=["ten_y", "ten_m", "beg_mo", "beg_yr"]))
    out = pd.concat(out, ignore_index=True)
    out["fid"] = out["fid"].astype(int)
    assert not out.duplicated(["survey_year", "fid"]).any()
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / "psid_jobreasons_family_year.parquet", index=False)
    print(out.groupby("survey_year")[["displaced", "quit", "tenure_years", "union_cov", "union_mem"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
