"""Odd-year rows (2001-2021) for the worker panel, from the "two years before the interview" items.

Usage: python3 -I psid/scripts/build_worker_panel_odd.py [PANEL_DIR]
Reads PANEL_DIR/worker_panel.csv and PANEL_DIR/psid_t2_family_year.parquet (build_t2_earnings.py); default
/mnt/project-files/psid. Writes PANEL_DIR/worker_panel_oddyears.csv with the same columns as worker_panel.csv plus
earnings_source, and psid/checks/worker_panel_oddyears_checks.csv (aggregates only).

Each head or spouse in survey S (2003-2023) gets a row for year S - 2, built from their row for year S - 1 in
worker_panel.csv: identity, role, sex, birth year, education, weights and family id are copied; age is recomputed.
Earnings and hours come from the t-2 items. Industry and occupation are not asked about year S - 2, so they are
blank (the job at the S interview is in the S - 1 row). The person is whoever was head or spouse at the S interview,
which may differ from the family's head or spouse two years earlier.

Concatenate the two files for an annual panel 1967-2022 without 1997 and 1999:
  pd.concat([pd.read_csv("worker_panel.csv"), pd.read_csv("worker_panel_oddyears.csv")])
The even-year rows have earnings_source missing in that concat (they come from the regular t-1 income section).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/mnt/project-files/psid")


def main():
    wp = pd.read_csv(PANEL / "worker_panel.csv", low_memory=False)
    t2 = pd.read_parquet(PANEL / "psid_t2_family_year.parquet")
    cpi = pd.read_csv(ROOT / "cpi" / "data" / "price_indexes_annual.csv").set_index("year")["cpi_u_2025"]
    cols = list(wp.columns)

    base = wp[wp.survey_year.isin(t2.survey_year.unique())].copy()
    long = []
    for role, sfx in (("head", "_h"), ("spouse", "_w")):
        x = t2[["survey_year", "fid"] + [c for c in t2.columns if c.endswith(sfx)]].copy()
        x.columns = [c[:-2] if c.endswith(sfx) else c for c in x.columns]
        x["role"] = role
        long.append(x)
    long = pd.concat(long)
    df = base.merge(long, on=["survey_year", "fid", "role"], how="inner", validate="1:1")
    print(f"{len(base):,} head/spouse rows in surveys 2003-2023; matched {len(df):,}")

    df["year"] = df.survey_year - 2
    df["age"] = df.year - df.birth_year
    df["labor_earnings_nominal"] = df.labinc_t2
    df["labor_earnings"] = df.labinc_t2 * cpi.loc[2025] / df.year.map(cpi)
    df["labor_earnings_psiddef_nominal"] = np.nan
    df["annual_hours"] = df.hours_t2
    df["employed"] = df.worked_t2
    for c in ["industry_code", "occupation_code", "industry_label", "industry_code23", "industry_label23", "bea_code",
              "bea_title", "bea_split", "industry_src", "industry_code_orig", "industry_vintage", "industry_code_psid2d",
              "occupation_vintage", "occupation_code_psid_orig", "occupation_psid_orig_vintage", "emp_status_interview",
              "working_at_interview", "self_employment", "self_employment_src", "incorporated"]:
        if c in df.columns:
            df[c] = np.nan
    df["earnings_source"] = "t2_report"
    df["t2_unit"] = df.labinc_t2_unit
    df["t2_imputed"] = df.labinc_t2_imputed
    out = df[cols + ["earnings_source", "t2_unit", "t2_imputed"]].sort_values(["person_id", "year"])
    assert not out.duplicated(["person_id", "year"]).any()
    assert not out.year.isin(wp.year.unique()).any(), "odd-year rows overlap regular years"
    out.to_csv(PANEL / "worker_panel_oddyears.csv", index=False, float_format="%.6g")
    print("wrote", PANEL / "worker_panel_oddyears.csv", f"{len(out):,} rows")

    # ---- checks: odd-year levels against the neighboring regular years, same definitions, aggregates only
    allp = pd.concat([wp.assign(earnings_source="regular_t1"), out])
    m = allp[(allp.sex == 1) & (allp.role == "head") & allp.age.between(25, 60) & (allp.person_weight > 0)
             & allp.year.between(1996, 2022)]
    e = m[m.labor_earnings > 0]

    def wq(g, q):
        g = g.sort_values("labor_earnings")
        c = g.person_weight.cumsum() / g.person_weight.sum()
        return g.labor_earnings.values[np.searchsorted(c.values, q)]

    chk = pd.DataFrame({
        "source": m.groupby("year").earnings_source.first(),
        "male_heads_25_60": m.groupby("year").size(),
        "share_employed": m.groupby("year").apply(lambda g: np.average(g.employed.fillna(0), weights=g.person_weight)),
        "earnings_missing_if_employed": m[m.employed == 1].groupby("year").labor_earnings.apply(lambda s: s.isna().mean()),
        "p10": e.groupby("year").apply(wq, 0.1), "p50": e.groupby("year").apply(wq, 0.5),
        "p90": e.groupby("year").apply(wq, 0.9),
        "mean_hours_employed": m[m.employed == 1].groupby("year").apply(
            lambda g: np.average(g.annual_hours.dropna(), weights=g.loc[g.annual_hours.notna(), "person_weight"])),
    })
    # person-level: log earnings in odd year t vs the same person's regular reports for t-1 and t+1
    p = e.pivot_table(index="person_id", columns="year", values="labor_earnings")
    corr = {}
    for t in range(2001, 2022, 2):
        if {t - 1, t, t + 1} <= set(p.columns):
            a = np.log(p[[t - 1, t, t + 1]]).dropna()
            corr[t] = {"n_pairs": len(a), "corr_prev": a[t].corr(a[t - 1]), "corr_next": a[t].corr(a[t + 1]),
                       "corr_prev_next": a[t - 1].corr(a[t + 1]),
                       "mean_dlog_vs_midpoint": (a[t] - (a[t - 1] + a[t + 1]) / 2).mean()}
    chk = chk.join(pd.DataFrame(corr).T)
    (ROOT / "psid" / "checks").mkdir(exist_ok=True)
    chk.round(4).to_csv(ROOT / "psid" / "checks" / "worker_panel_oddyears_checks.csv")
    print(chk.round(3).to_string())


if __name__ == "__main__":
    main()
