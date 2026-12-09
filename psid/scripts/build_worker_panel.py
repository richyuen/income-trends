"""PSID worker panel: one row per person (head or spouse/partner) per earnings year.

Usage: python3 -I psid/scripts/build_worker_panel.py [PANEL_DIR]
Reads PANEL_DIR/psid_family_year.parquet and psid_person_year.parquet (default /mnt/project-files/psid,
built by build.py), psid_spouse_industry_family_year.parquet and psid_selfemp_family_year.parquet when present, psid/crosswalks/industry_crosswalk.csv and cpi/data/price_indexes_annual.csv.
Writes PANEL_DIR/worker_panel.csv (person-level, never in the repo) and the aggregate checks
psid/output/worker_panel_checks.csv and psid/output/worker_panel_industry_shares.csv.
See psid/WORKER_PANEL.md for the codebook.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "psid" / "scripts"))
from bea_mix import mix_code, mix_table  # noqa: E402
PANEL = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/mnt/project-files/psid")
OUTD = ROOT / "psid" / "output"

VINT = {"census1970_3d": "census1970", "census1970_3d_retro": "census1970", "census2000_3d": "census2000",
        "census2012_4d": "census2012"}


def bea_pieces(df, xw):
    """Rows of df (positional) x BEA industries with crosswalk weights, from the code industry_code came from."""
    two = df.industry_src.eq("psid_2d")
    k = pd.DataFrame({"row": np.arange(len(df)), "vintage": np.where(two, "psid_2d", df.industry_vintage),
                      "code": np.where(two, df.industry_code_psid2d, df.industry_code_orig)})
    k = k[df.industry_code.notna().values].dropna(subset=["code"]).astype({"code": int})
    return k.merge(xw[["vintage", "code", "bea_code", "weight"]], on=["vintage", "code"])


def main():
    fam = pd.read_parquet(PANEL / "psid_family_year.parquet")
    per = pd.read_parquet(PANEL / "psid_person_year.parquet")
    cw = pd.read_csv(ROOT / "psid" / "crosswalks" / "industry_crosswalk.csv")
    cpi = pd.read_csv(ROOT / "cpi" / "data" / "price_indexes_annual.csv").set_index("year")["cpi_u_2025"]
    harm = cw.dropna(subset=["harm"]).set_index(["vintage", "code"])["harm"].astype(int)
    labels = cw.dropna(subset=["harm"]).drop_duplicates("harm").set_index("harm")["harm_label"]
    harm23 = cw.dropna(subset=["harm23"]).set_index(["vintage", "code"])["harm23"].astype(int)
    labels23 = cw.dropna(subset=["harm23"]).drop_duplicates("harm23").set_index("harm23")["harm23_label"]

    # ---- heads
    h = pd.DataFrame({
        "survey_year": fam.year, "fid": fam.fid, "pid68": fam.pid68_h, "pn": fam.pn_h, "role": "head",
        "age_interview": fam.age_h, "educ_fam": fam.educ_yrs_h,
        "labinc_nom": fam.labinc_h_cons, "labinc_psiddef_nom": fam.labinc_h, "annual_hours": fam.hours_h,
        "emp_status_interview": fam.emp_h8,
        "industry_code_orig": fam.indus_h, "industry_vintage": fam.indus_vint.map(VINT),
        "industry_code_psid2d": fam.indus_h_orig,
        "occupation_code": fam.occ_h, "occupation_vintage": fam.occ_vint,
        "occupation_code_psid_orig": fam.occ_h_orig, "occupation_psid_orig_vintage": fam.occ_orig_vint,
        "sample": fam["sample"], "family_weight": fam.fam_weight,
    })
    # ---- spouses / partners (relationship 2, 20, 22 in the FU; see psid/README.md)
    sp = fam[fam.spouse_present.astype(bool) & (fam.pn_sp > 0)]
    w = pd.DataFrame({
        "survey_year": sp.year, "fid": sp.fid, "pid68": sp.pid68_sp, "pn": sp.pn_sp, "role": "spouse",
        "age_interview": sp.age_sp, "educ_fam": sp.educ_yrs_sp,
        "labinc_nom": sp.labinc_w_cons, "labinc_psiddef_nom": sp.labinc_w, "annual_hours": sp.hours_w,
        "emp_status_interview": sp.emp_w,
        "occupation_code": sp.occ_w, "occupation_vintage": sp.occ_vint,
        "sample": sp["sample"], "family_weight": sp.fam_weight,
    })
    # spouse industry from extract 5 (build_spouse_industry.py), when it has been built
    spf = PANEL / "psid_spouse_industry_family_year.parquet"
    if spf.exists():
        si = pd.read_parquet(spf).rename(columns={"year": "survey_year"})
        w = w.merge(si[["survey_year", "fid", "indus_sp", "indus_sp_vint", "indus_sp_psid2d"]],
                    on=["survey_year", "fid"], how="left", validate="1:1")
        w["industry_code_orig"] = w.pop("indus_sp")
        w["industry_vintage"] = w.pop("indus_sp_vint").where(w.industry_code_orig.notna(),
                                                             w.survey_year.map(lambda y: "census1970" if y <= 2001 else ("census2000" if y <= 2015 else "census2012")))
        w["industry_code_psid2d"] = w.pop("indus_sp_psid2d")
        print("spouse industry merged from", spf.name)
    else:
        print("no spouse industry file; spouse industry left missing")
    df = pd.concat([h, w], ignore_index=True)
    # self-employment on the main job from extract 7 (build_selfemp.py), when it has been built
    sef = PANEL / "psid_selfemp_family_year.parquet"
    if sef.exists():
        se = pd.read_parquet(sef).rename(columns={"year": "survey_year"})
        long = pd.concat([se[["survey_year", "fid"]].assign(role=r, self_employment=se[f"selfemp_{k}"],
                                                             self_employment_src=se[f"selfemp_{k}_src"],
                                                             incorporated=se[f"corp_{k}"])
                          for r, k in [("head", "h"), ("spouse", "w")]], ignore_index=True)
        df = df.merge(long, on=["survey_year", "fid", "role"], how="left", validate="m:1")
        print("self-employment merged from", sef.name)
    else:
        print("no self-employment file; self-employment left missing")
        df["self_employment"], df["self_employment_src"], df["incorporated"] = np.nan, None, np.nan
    df["pid68"] = df.pid68.astype(int)
    df["pn"] = df.pn.astype(int)
    df["person_id"] = df.pid68 * 1000 + df.pn
    df["year"] = df.survey_year - 1  # PSID income and hours questions refer to the prior calendar year

    # ---- person file: sex, education, weights, age fallback
    p = per.rename(columns={"year": "survey_year"})[
        ["pid68", "pn", "survey_year", "sex", "age", "educ_yrs", "ind_wt_core", "ind_wt_long", "ind_wt_xs", "emp"]]
    df = df.merge(p, on=["pid68", "pn", "survey_year"], how="left", validate="1:1")
    df["age_interview"] = df.age_interview.where(df.age_interview.between(1, 120), df.age)
    df["age_interview"] = df.age_interview.where(df.age_interview.between(1, 120))

    # education: family-file years for head/spouse that wave, else individual file, else nearest wave of the person
    df["education_years"] = df.educ_fam.where(df.educ_fam.between(0, 17), df.educ_yrs)
    df["educ_src"] = np.where(df.educ_fam.between(0, 17), "family_file",
                              np.where(df.educ_yrs.notna(), "individual_file", None))
    df = df.sort_values(["person_id", "year"]).reset_index(drop=True)
    filled = df.groupby("person_id").education_years.transform(lambda s: s.ffill().bfill())
    df.loc[df.education_years.isna() & filled.notna(), "educ_src"] = "other_wave"
    df["education_years"] = filled

    # stable birth year: the most common (survey year - age at interview) over the person's waves (ties: earliest);
    # age = age reached in the earnings year, so it rises by exactly one per calendar year
    by = (df.survey_year - df.age_interview).dropna().astype(int)
    mode = by.groupby(df.loc[by.index, "person_id"]).agg(lambda s: s.value_counts().sort_index().idxmax())
    df["birth_year"] = df.person_id.map(mode)
    df["age"] = df.year - df.birth_year

    # earnings in constant (2025, CPI-U) dollars
    defl = df.year.map(cpi)
    df["labor_earnings"] = df.labinc_nom / defl
    df["labor_earnings_nominal"] = df.labinc_nom
    df["labor_earnings_psiddef_nominal"] = df.labinc_psiddef_nom

    # employed in the earnings year: worked any hours; earnings > 0 if hours missing
    hrs = df.annual_hours
    df["employed"] = np.where(hrs.notna(), (hrs > 0).astype(float),
                              np.where(df.labinc_nom.notna(), (df.labinc_nom > 0).astype(float), np.nan))
    es = df.emp_status_interview
    df["emp_status_interview"] = es.where(es.between(1, 8))
    df.loc[df.role.eq("head") & df.survey_year.le(1975), "emp_status_interview"] = np.nan  # pre-1976 code scheme differs
    df["working_at_interview"] = df.emp_status_interview.isin([1, 2]).astype(float).where(df.emp_status_interview.notna())

    # industry: harmonized code from the 3-digit Census code; 1971-1980 heads without a retrospective code use the
    # original PSID 2-digit code
    keys = list(zip(df.industry_vintage, df.industry_code_orig))
    df["industry_code"] = pd.Series(keys).map(harm).values
    df["industry_src"] = np.where(df.industry_code.notna(), df.industry_vintage, None)
    k2 = pd.Series(list(zip(["psid_2d"] * len(df), df.industry_code_psid2d))).map(harm).values
    use2 = pd.isna(df.industry_code) & pd.notna(k2)
    df.loc[use2, "industry_code"] = k2[use2]
    df.loc[use2, "industry_src"] = "psid_2d"
    df["industry_code"] = df.industry_code.astype("Int64")
    df["industry_label"] = df.industry_code.map(labels)
    # 23-group version (CPS A-MJIND 1992-2002 numbering), from the same source code as industry_code. Blank where
    # the source code straddles two of the 23 groups (PSID 2-digit 83, 86, 88; 1970 code 499).
    c23 = pd.Series(keys).map(harm23).values
    c23_2d = pd.Series(list(zip(["psid_2d"] * len(df), df.industry_code_psid2d))).map(harm23).values
    df["industry_code23"] = pd.array(np.where(df.industry_src.eq("psid_2d"), c23_2d, c23), dtype="Int64")
    df.loc[df.industry_code.isna(), "industry_code23"] = pd.NA
    df["industry_label23"] = df.industry_code23.map(labels23)
    # BEA industry (industry_to_bea.py): the join key for psid/tech/ intensity files. A code that spans several BEA
    # industries gets a mixed pseudo-industry (bea_mix.py, e.g. M70-717) whose intensity in the psid/tech/ files is the
    # crosswalk-weighted mean of its BEA industries; bea_split = 1 flags it.
    xb = ROOT / "psid" / "crosswalks" / "industry_to_bea.csv"
    df["bea_code"], df["bea_title"], df["bea_split"] = None, None, np.nan
    if xb.exists():
        xw = pd.read_csv(xb)
        m = bea_pieces(df, xw)
        n = m.groupby("row").size()
        first = m.drop_duplicates("row").set_index("row")
        code = np.where(n.reindex(first.index).gt(1),
                        [mix_code(v, c) for v, c in zip(first.vintage, first.code)], first.bea_code)
        rows = np.arange(len(df))
        df["bea_code"] = pd.Series(code, index=first.index).reindex(rows).values
        df["bea_split"] = n.gt(1).astype(float).reindex(rows).values
        mt = mix_table(xw).drop_duplicates("mix_code").set_index("mix_code").mix_title
        df["bea_title"] = df.bea_code.map(pd.concat([xw.drop_duplicates("bea_code").set_index("bea_code").bea_title, mt]))
    for c in ["industry_code_orig", "industry_code_psid2d", "occupation_code", "occupation_code_psid_orig"]:
        df[c] = df[c].where(df[c] > 0).astype("Int64")

    # longitudinal individual weight of the interview wave (core 1968-1996, core/immigrant 1997+)
    df["person_weight"] = np.where(df.survey_year <= 1996, df.ind_wt_core, df.ind_wt_long)
    df["weight_series"] = np.where(df.survey_year <= 1996, "core_1968_1996", "core_immigrant_1997plus")

    cols = ["person_id", "year", "labor_earnings", "annual_hours", "age", "education_years", "industry_code",
            "occupation_code", "employed", "person_weight",
            # extras
            "survey_year", "role", "sex", "birth_year", "age_interview", "pid68", "pn", "fid", "sample",
            "labor_earnings_nominal", "labor_earnings_psiddef_nominal", "educ_src",
            "industry_label", "industry_code23", "industry_label23", "bea_code", "bea_title", "bea_split", "industry_src", "industry_code_orig", "industry_vintage", "industry_code_psid2d",
            "occupation_vintage", "occupation_code_psid_orig", "occupation_psid_orig_vintage",
            "emp_status_interview", "working_at_interview", "weight_series", "family_weight",
            "self_employment", "self_employment_src", "incorporated"]
    df = df[cols].sort_values(["person_id", "year"]).reset_index(drop=True)

    # ---- integrity checks
    assert not df.duplicated(["person_id", "year"]).any(), "duplicate person-year"
    sex_var = df.dropna(subset=["sex"]).groupby("person_id").sex.nunique()
    yob = (df.survey_year - df.age_interview)
    yob_rng = yob.groupby(df.person_id).agg(lambda s: s.max() - s.min())
    gap = (df.age - (df.age_interview - 1)).value_counts(normalize=True).sort_index()
    print("age - (age_interview - 1):", gap.round(4).to_dict())
    print(f"rows {len(df):,}; persons {df.person_id.nunique():,}; earnings years {df.year.min()}-{df.year.max()}")
    print(f"persons with >1 sex code: {(sex_var > 1).sum()}; implied birth-year range > 2 years: {(yob_rng > 2).sum()}"
          f" ({(yob_rng > 2).mean():.2%})")
    print("role switches (persons seen as both head and spouse):",
          (df.groupby("person_id").role.nunique() > 1).sum())

    out = PANEL / "worker_panel.csv"
    df.to_csv(out, index=False, float_format="%.6g")
    print("wrote", out)

    # ---- aggregate checks for the repo
    def stats(g):
        e = g[g.employed == 1]
        m = e[(e.role == "head") & (e.sex == 1) & e.age.between(25, 60) & (e.person_weight > 0)]
        return pd.Series({
            "rows": len(g), "heads": (g.role == "head").sum(), "spouses": (g.role == "spouse").sum(),
            "employed_share": g.employed.mean(),
            "weight_pos_share": (g.person_weight > 0).mean(),
            "educ_nonmissing": g.education_years.notna().mean(),
            "hours_nonmissing": g.annual_hours.notna().mean(),
            "earn_nonmissing": g.labor_earnings.notna().mean(),
            "ind_cov_employed_heads": e.loc[e.role == "head", "industry_code"].notna().mean(),
            "ind_cov_employed_spouses": e.loc[e.role == "spouse", "industry_code"].notna().mean(),
            "occ_cov_employed_heads": e.loc[e.role == "head", "occupation_code"].notna().mean(),
            "occ_cov_employed_spouses": e.loc[e.role == "spouse", "occupation_code"].notna().mean(),
            "ind_src_psid2d_share": (e.industry_src == "psid_2d").mean(),
            "wmean_real_earn_emp_male_heads_25_60": np.average(m.labor_earnings.fillna(0), weights=m.person_weight) if len(m) else np.nan,
            "wmean_hours_emp_male_heads_25_60": np.average(m.annual_hours.fillna(0), weights=m.person_weight) if len(m) else np.nan,
        })
    chk = df.groupby("year").apply(stats).round(4)
    chk.to_csv(OUTD / "worker_panel_checks.csv")
    print(chk.to_string())

    e = df[(df.employed == 1) & df.industry_code.notna() & (df.person_weight > 0)]
    sh = (e.groupby(["role", "year", "industry_code"]).person_weight.sum()
          / e.groupby(["role", "year"]).person_weight.sum()).unstack().round(4)
    sh.columns = [f"ind{int(c)}" for c in sh.columns]
    sh.to_csv(OUTD / "worker_panel_industry_shares.csv")
    print(sh.to_string())


if __name__ == "__main__":
    main()
