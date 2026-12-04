"""Labor earnings, weeks and hours for the odd years 2001-2021, from PSID's "two years before the interview" items.

Usage: python3 -I psid/scripts/build_t2_earnings.py RAW_DIR [OUT_DIR]
RAW_DIR holds the unzipped PSID extract J367983 (J367983.txt + J367983.do; any single J*.do/.txt pair is accepted).
Writes OUT_DIR/psid_t2_family_year.parquet (default /mnt/project-files/psid): one row per family interview of surveys
2003-2023, with head and spouse earnings for the calendar year survey_year - 2.

Since 1999 PSID interviews every other year. From 2003 on it asks head and spouse a short block about the year before
last (codebook index "year before last"): whether they worked for money, weeks worked, usual hours per week, and
"about how much did you earn altogether" from all work, including self-employment and business income, with a time
unit. The 1999 survey asks only total family income for 1997, and the 2001 survey asks nothing about 1999, so 1997 and
1999 have no labor earnings. Variable names were confirmed in the PSID online codebook (cross-year "Years Available"
lists of the 2009 items) on 2026-12-03.

Coding:
- labinc_t2: amount x time unit, annualized: year x1; month x weeks/52*12; two weeks x weeks/2; week x weeks;
  day x 5 x weeks; hour x hours/week x weeks. Unit "other", DK or NA -> missing. DK/NA amounts (9,999,999 and
  99,999,998/9 and the -999,999 / -9,999,999 "loss, DK how much") -> missing. Losses are kept (negative).
  Did not work for money -> 0.
- hours_t2 = weeks x hours/week (weeks 99, hours 998/999 -> missing); 0 if did not work.
- imputed flag: PSID's "accuracy" item (1 = imputed; almost never).
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/mnt/project-files/psid")

SURVEYS = [2003, 2005, 2007, 2009, 2011, 2013, 2015, 2017, 2019, 2021, 2023]
INTERVIEW = "ER33701 ER33801 ER33901 ER34001 ER34101 ER34201 ER34301 ER34501 ER34701 ER34901 ER35101".split()
ITEMS = ["worked", "weeks", "hrs_wk", "amount", "unit", "imputed"]
# head items then spouse items, per survey (2003-2007 names carry letter suffixes in PSID's file)
VARS = {
    2003: "ER23702D2 ER23702D3 ER23702E8 ER23702F1 ER23702F2 ER23702F3 ER23702J5 ER23702J6 ER23702L2 ER23702L4 ER23702L5 ER23702L6",
    2005: "ER27711D2 ER27711D3 ER27711E8 ER27711F1 ER27711F2 ER27711F3 ER27711J5 ER27711J6 ER27711L2 ER27711L4 ER27711L5 ER27711L6",
    2007: "ER40686D2 ER40686D3 ER40686E8 ER40686F1 ER40686F2 ER40686F3 ER40686J5 ER40686J6 ER40686L2 ER40686L4 ER40686L5 ER40686L6",
    2009: "ER46669 ER46670 ER46671 ER46673 ER46674 ER46675 ER46680 ER46681 ER46682 ER46684 ER46685 ER46686",
    2011: "ER52070 ER52071 ER52072 ER52074 ER52075 ER52076 ER52081 ER52082 ER52083 ER52085 ER52086 ER52087",
    2013: "ER57824 ER57825 ER57839 ER57841 ER57842 ER57843 ER57872 ER57873 ER57887 ER57889 ER57890 ER57891",
    2015: "ER65004 ER65005 ER65019 ER65021 ER65022 ER65023 ER65052 ER65053 ER65067 ER65069 ER65070 ER65071",
    2017: "ER71096 ER71097 ER71111 ER71113 ER71114 ER71115 ER71144 ER71145 ER71159 ER71161 ER71162 ER71163",
    2019: "ER77118 ER77119 ER77133 ER77135 ER77136 ER77137 ER77166 ER77167 ER77181 ER77183 ER77184 ER77185",
    2021: "ER81454 ER81455 ER81469 ER81471 ER81472 ER81473 ER81502 ER81503 ER81517 ER81519 ER81520 ER81521",
    2023: "ER85311 ER85312 ER85326 ER85328 ER85329 ER85330 ER85359 ER85360 ER85374 ER85376 ER85377 ER85378",
}
AMOUNT_NA = [9999998, 9999999, 99999997, 99999998, 99999999, -999999, -9999999]


def recode(worked, weeks, hrs, amount, unit, imputed):
    worked = worked.where(worked.isin([1, 5]))
    no = worked.eq(5)
    weeks = weeks.where(weeks.between(1, 52))
    hrs = hrs.where(hrs.between(1, 112))
    amt = amount.where(~amount.isin(AMOUNT_NA)).astype(float)
    factor = pd.Series(np.select([unit.eq(6), unit.eq(5), unit.eq(4), unit.eq(3), unit.eq(2), unit.eq(1)],
                                 [1.0, weeks / 52 * 12, weeks / 2, weeks, 5 * weeks, hrs * weeks], np.nan),
                       index=unit.index)
    lab = amt * factor
    lab = lab.where(~amt.eq(0), 0.0)            # 0 = inap: zero, broke even, or did not work
    lab = lab.where(~no, 0.0).where(worked.notna())
    hours = (weeks * hrs).where(~no, 0.0).where(worked.notna())
    return pd.DataFrame({"worked_t2": worked.eq(1).astype(float).where(worked.notna()), "weeks_t2": weeks.where(~no, 0),
                         "hrs_wk_t2": hrs, "hours_t2": hours, "labinc_t2": lab, "labinc_t2_unit": unit,
                         "labinc_t2_imputed": imputed.eq(1)})


def main():
    dos = [RAW / "J367983.do"] if (RAW / "J367983.do").exists() else \
        [f for f in RAW.glob("J*.do") if re.fullmatch(r"J\d+\.do", f.name)]
    assert len(dos) == 1, f"{RAW}: expected J367983.do or exactly one J*.do, found {dos}"
    do = dos[0].read_text()
    pos = {m[0]: (int(m[1]) - 1, int(m[2])) for m in re.findall(r"(\w+)\s+(\d+)\s*-\s*(\d+)", do)}
    need = INTERVIEW + [v for s in SURVEYS for v in VARS[s].split()]
    missing = [v for v in need if v not in pos]
    assert not missing, missing
    df = pd.read_fwf(dos[0].with_suffix(".txt"), colspecs=[pos[v] for v in need], names=need, header=None)
    print("rows", len(df))
    out = []
    for s, iv in zip(SURVEYS, INTERVIEW):
        v = VARS[s].split()
        d = df[[iv] + v].rename(columns={iv: "fid"})
        d = d[d.fid > 0]
        nun = d.groupby("fid")[v].nunique().max().max()      # family variables: constant within the family
        assert nun <= 1, (s, nun)
        d = d.drop_duplicates("fid")
        h = recode(*(d[c] for c in v[:6])).add_suffix("_h")
        w = recode(*(d[c] for c in v[6:])).add_suffix("_w")
        out.append(pd.concat([pd.DataFrame({"survey_year": s, "year": s - 2, "fid": d.fid}), h, w], axis=1))
    res = pd.concat(out, ignore_index=True)
    g = res.groupby("year")
    print(pd.DataFrame({"families": g.size(), "head_worked": g.worked_t2_h.mean(), "head_labinc_ok": g.labinc_t2_h.count(),
                        "head_median_if_worked": g.apply(lambda x: x.loc[x.worked_t2_h == 1, "labinc_t2_h"].median()),
                        "spouse_worked_n": g.worked_t2_w.sum(), "unit_not_year_h": g.apply(
                            lambda x: (x.labinc_t2_unit_h.between(1, 5)).mean())}).round(3).to_string())
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_parquet(OUT / "psid_t2_family_year.parquet", index=False)
    print("wrote", OUT / "psid_t2_family_year.parquet", len(res))


if __name__ == "__main__":
    main()
