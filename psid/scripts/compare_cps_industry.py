"""Industry mix check: PSID worker panel vs CPS ASEC, by earnings year.

Usage: python3 -I psid/scripts/compare_cps_industry.py CENSUS_XWALK_XLS CENSUS_2022_XWALK_XLSX [PANEL_CSV]
CENSUS_XWALK_XLS = industry-crosswalk-90-00-02-07-12.xls; CENSUS_2022_XWALK_XLSX = 2022-Census-Industry-Code-List-with-Crosswalk.xlsx
(both from https://www2.census.gov/programs-surveys/demo/guidance/industry-occupation/).

Both sides use the same 16 harmonized groups (psid/WORKER_PANEL.md):
- PSID: employed heads and spouses/partners (worked any hours in the year) with a positive person weight, weighted.
- CPS ASEC (cps/data): people 18+ who worked last year (wkswork > 0), weighted by marsupwt, restricted to
  householders, spouses, unmarried partners and other non-relatives (a_exprrp 1-4, 12-14), the people who would be
  PSID heads or spouses. CPS industry is the longest job last year (`industry`): Census 1980 codes to ASEC 2002,
  Census 2002/2007/2012/2017/2022 4-digit codes after, mapped to 1990 codes through the Census crosswalks.
Writes psid/output/cps_industry_compare.csv (shares by year, source, group) and cps_industry_compare_summary.csv.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from industry_crosswalk import GROUPS, NEW, g1990  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PANEL = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("/mnt/project-files/psid/worker_panel.csv")


def four_digit_maps(xls, x22):
    """vintage -> {4-digit code: harmonized group}, for Census 2002, 2007, 2012, 2017, 2022 codes."""
    x = pd.read_excel(xls, header=None, dtype=str).fillna("")
    start = x.index[x[0].str.strip() == "1990 Census"][0] + 1
    maps = {v: {} for v in ("2002", "2007", "2012", "2017", "2022")}
    by2007 = {}
    for _, r in x.iloc[start:].iterrows():
        c90 = r[0].strip()
        m = re.match(r"(\d{2,3})", c90)
        for vint, col in (("2002", 5), ("2007", 8), ("2012", 11)):
            code = re.sub(r"\D", "", r[col])
            if not code:
                continue
            code = int(code)
            if m:
                g = g1990(int(m.group(1)))
            else:
                g = NEW.get(str(code), NEW.get(str(code // 10).zfill(3), (None,)))[0]
            if g:
                maps[vint].setdefault(code, g)
                if vint == "2007":
                    by2007[code] = g
    y = pd.read_excel(x22, sheet_name="2007 to 2022 Industry Crosswalk", header=None, dtype=str).fillna("")
    last = None
    for _, r in y.iterrows():
        c07 = re.sub(r"\D", "", r[0])
        if c07:
            last = int(c07)
        elif not any(re.search(r"\d{4}", r[c]) for c in (4, 8, 12)):
            continue
        # rows with a blank 2007 cell continue the 2007 category above (a split into several new codes)
        if last not in by2007:
            continue
        g = by2007[last]
        for vint, col in (("2012", 4), ("2017", 8), ("2022", 12)):
            for c in re.findall(r"\d{4}", r[col]):
                maps[vint].setdefault(int(c), g)
    return maps


def cps_vintage(asec_year):
    if asec_year <= 2002:
        return "1980"
    if asec_year <= 2008:
        return "2002"
    if asec_year <= 2013:
        return "2007"
    if asec_year <= 2019:
        return "2012"
    if asec_year <= 2024:
        return "2017"
    return "2022"


def main():
    maps = four_digit_maps(sys.argv[1], sys.argv[2])
    rows, unmapped = [], []
    for f in sorted((ROOT / "cps" / "data").glob("asec_*_production.parquet")):
        ay = int(f.name.split("_")[1])
        d = pd.read_parquet(f, columns=["age", "a_exprrp", "wkswork", "industry", "marsupwt"])
        d = d[(d.age >= 18) & (d.wkswork > 0) & d.a_exprrp.isin([1, 2, 3, 4, 12, 13, 14]) & (d.industry > 0)]
        v = cps_vintage(ay)
        military = d.industry.isin([991, 9890])   # armed forces: folded into public administration, as in PSID
        if v == "1980":
            g = d.industry.map(lambda c: g1990(int(c)))   # 1980 codes follow the 1990 major-group ranges
        else:
            order = [v] + [k for k in ("2022", "2017", "2012", "2007", "2002") if k != v]
            g = d.industry.map(lambda c: next((maps[k][int(c)] for k in order if int(c) in maps[k]), None))
        g = g.where(~military, 16)
        miss = d.marsupwt[g.isna()].sum() / d.marsupwt.sum()
        unmapped.append((ay - 1, v, round(miss, 4), sorted(d.industry[g.isna()].unique().tolist())[:10]))
        d = d.assign(g=g).dropna(subset=["g"])
        s = d.groupby("g").marsupwt.sum() / d.marsupwt.sum()
        rows += [dict(year=ay - 1, source="CPS", group=int(k), share=val) for k, val in s.items()]
    print(pd.DataFrame(unmapped, columns=["year", "vintage", "unmapped_wt_share", "examples"]).to_string())

    p = pd.read_csv(PANEL, usecols=["year", "employed", "industry_code", "person_weight"], low_memory=False)
    p = p[(p.employed == 1) & p.industry_code.notna() & (p.person_weight > 0)]
    s = p.groupby(["year", "industry_code"]).person_weight.sum() / p.groupby("year").person_weight.sum()
    rows += [dict(year=y, source="PSID", group=int(k), share=val) for (y, k), val in s.items()]

    out = pd.DataFrame(rows)
    out["label"] = out.group.map(GROUPS)
    wide = out.pivot_table(index=["year", "group", "label"], columns="source", values="share").reset_index()
    wide = wide.dropna(subset=["PSID", "CPS"])
    wide["diff_pp"] = 100 * (wide.PSID - wide.CPS)
    wide.round(4).to_csv(ROOT / "psid" / "output" / "cps_industry_compare.csv", index=False)

    era = pd.cut(wide.year, [1986, 2001, 2022], labels=["1987-2000", "2002-2022"])
    summ = (wide.assign(era=era).groupby(["era", "group", "label"], observed=True)
            .agg(PSID=("PSID", "mean"), CPS=("CPS", "mean"), diff_pp=("diff_pp", "mean")).reset_index())
    summ[["PSID", "CPS"]] = (100 * summ[["PSID", "CPS"]]).round(1)
    summ["diff_pp"] = summ.diff_pp.round(1)
    summ.to_csv(ROOT / "psid" / "output" / "cps_industry_compare_summary.csv", index=False)
    print(summ.to_string())
    dis = wide.groupby("year").apply(lambda d: 0.5 * d.diff_pp.abs().sum()).round(1)
    print("dissimilarity index (pp of workers to move), by year:\n", dis.to_string())


if __name__ == "__main__":
    main()
