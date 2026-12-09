# PSID family-year panel, 1968-2023 (survey years; income years 1967-2022)

Built 2026-10-10 from three PSID Data Center extracts ("All Individuals Data", 85,536 individuals, one row per person, with each wave's family-file variables attached through that wave's interview number). It is the PSID input for the labor income process (deterministic age profile plus permanent and transitory shocks) and replicates the sample of Cocco, Gomes and Maenhout (2005, RFS, Appendix B). The plan is to extend it later by education, industry, income group and cohort.

**PSID conditions of use:** raw PSID files and person-level derived data never go into this repo. The repo holds only code, the variable map (names, labels and codebook value codes) and aggregate tables. The panels are written to `/mnt/project-files/psid/`, the private project folder.

## Inputs (not in the repo)
| Job | Contents | Where it was unzipped |
|---|---|---|
| J366057 | Main extract, 1,625 variables: IDs, the individual-file items (interview number, sequence, relationship, age, education, employment status), and per wave head/wife age, sex, marital status, education, FU size, children, hours, labor income, wages, taxable income, family income, unemployment and workers' comp, Social Security, employment status, occupation, industry, family weight | `/tmp/it_psid/raw2/` |
| J366052 | First extract, 703 variables: state, transfers (SSI, other welfare, child support, help from relatives) for head and wife, year of birth (1988+), family weights | `/tmp/it_psid/raw/` |
| J366062 | Third extract, 453 variables: interview/sequence/relationship; farm income 1994-2023; head and wife labor part of business income 1994-2023; 1994-2003 as-reported transfers with their time-unit (`PER`) items (UC, WC, SSI, ADC/AFDC, other welfare, child support, help from relatives; head and wife); individual weights | `/tmp/it_psid/raw3/` |
| J366067 | Fourth extract, 1,010 variables: head and wife/spouse pensions, annuities, VA pensions and IRA income (all years; 1994-2003 as amount plus time unit), head+wife total transfer income, wife's other transfer income, year retired, pension coverage on the current job, labor income and wage accuracy codes, whether head/spouse is a farmer (G1A, 1994+). Only the pension items are used so far (`build_pensions.py`). | `/tmp/it_psid/raw4/` |

The three files have the same 85,536 rows in the same order (checked on ER30001 and ER30002 in `build.py`). J366052's 1968-2001 "occupation" items are not in this version of the file, so occupation comes from J366057.

## Files
| Path | What |
|---|---|
| `scripts/varmap.py` | The hand-checked variable map (explicit `MAP` table) → `varmap.csv`. Reads only the `.do` labels and the codebook text. |
| `varmap.csv` | One row per survey year × concept (2,041 rows, 98 concepts). A concept has no row in a year with no variable. Columns: `var`, `job`, `label`, `na_codes` (missing-data codes set to NaN), `top_code`/`bottom_code` (copied from the codebook), `per_units` (for `*_per` time-unit items: code = periods per year, from the codebook value labels), `note`. |
| `scripts/build.py RAW_DIR1 RAW_DIR2 RAW_DIR3 [OUT_DIR]` | Reads the three fixed-width files with the infix positions in the `.do` files, applies `varmap.csv`, and writes the two panels. Takes about 80 seconds and 3 GB of RAM. |
| `scripts/validate.py [PANEL_DIR]` | Writes the aggregate checks in `output/`. |
| `output/validation_by_year.csv` | By survey year and group (all, SRC+SEO core, SRC): number of heads, weights, weighted and unweighted mean and median head labor income, share with positive labor income, mean age, share married, share male, mean CGM income, and the modal positive labor income value with its share. |
| `output/cps_compare.csv` | Male heads aged 25-60 (PSID) vs male householders aged 25-60 (CPS ASEC `pearnval`, `marsupwt`): mean, median, share with earnings, mean if positive. |
| `output/jumps.csv` | Year-to-year changes, flagged. |
| `output/cgm_components.csv` | The components of `cgm_inc` in each year, what is missing, and the mean of each component. |
| `output/cgm_sample_check.csv` | Our CGM-style estimation sample against CGM's Table 1. |
| `output/sentinel_counts.csv` | Heads with a missing-data code or a top/bottom code, by year and concept. |
| `output/break_1994_check.csv` | Share of heads aged 25-60 with zero head labor income by year, PSID definition vs the consistent definition, for male heads (all samples, SRC+SEO, hours > 0) and all heads; also the share with `cgm_inc` ≤ 0 under both. |
| `output/annualize_check.csv` | The 1994-2003 annualized transfers (`_ann`, `_full`) against the PSID-generated annual amounts of 1985-1993 and 2005-2009: recipients, mean and median per recipient head, and how many units were assumed. |
| `scripts/build_pensions.py RAW_DIR4 [OUT_DIR]` | Head and spouse pension, annuity, VA and IRA income from J366067, by family-year: `pens_h`, `pens_w`, components (`pens_h_va`, `_ret`, `_ann`, `_ira`, `_oth`), `ira_h`/`ira_w`, `othtr_w` (wife's other transfer income, 1976-1983). The variable map is the explicit `PEN` table in the script. Writes `/mnt/project-files/psid/psid_pensions_family_year.parquet`; merge on (`year`, `fid`), 1:1 with the family-year panel. |
| `output/pensions_by_year.csv` | By survey year: families, share of heads and spouses with positive pension income, mean positive amount, head DK/NA count, the components available. |
| `scripts/industry_crosswalk.py CENSUS_XWALK_XLS [FAMILY_PARQUET]` | Builds `crosswalks/industry_crosswalk.csv`: every PSID industry code (1970 Census, Census 2000, Census 2012, PSID 2-digit) to a 16-group harmonized industry on the 1990 Census basis, with the rule used and the PSID count. Needs the Census Bureau's `industry-crosswalk-90-00-02-07-12.xls`. |
| `scripts/industry_to_bea.py CENSUS_XWALK_XLS` | PSID industry codes (1970, 2000, 2012 Census; PSID 2-digit) to the 74 BEA fixed-asset industries → `crosswalks/industry_to_bea.csv`. |
| `scripts/bea_tech_intensity.py [DOWNLOAD_DIR]` | R&D and ICT intensity by BEA industry and year, 1947-2025, from BEA's detailed fixed-asset tables, plus R&D / gross output 1963-2025 → `tech/bea_tech_intensity.csv` (see `tech/README.md`). Run `industry_to_bea.py` before `build_worker_panel.py` (it sets `bea_code`). |
| `scripts/tech_by_group.py [PANEL_DIR]` | After the panel: intensity files at three levels, `tech/tech_intensity_bea.csv`, `_23.csv`, `_16.csv` (merge on `bea_code`, `industry_code23` or `industry_code`, and `year`), and `crosswalks/industry_bea_to_groups.csv` (BEA industry x 23 group x 16 group with PSID worker shares). |
| `crosswalks/industry_groups_23_to_16.csv` | The 23 finer industry groups (`industry_code23`, CPS A-MJIND 1992-2002 numbering) against the 16 groups (`industry_code`) and the CPS WEMIND recode. Written by `industry_crosswalk.py`. |
| `scripts/build_spouse_industry.py RAW_DIR5 [OUT_DIR]` | Spouse/partner main-job industry by family-year from extract 5 (J367939, 228 variables: spouse industry 1968-2023 incl. retrospective and original 2-digit codes, plus IDs). Writes `/mnt/project-files/psid/psid_spouse_industry_family_year.parquet`, which `build_worker_panel.py` merges on (`survey_year`, `fid`). |
| `scripts/build_selfemp.py RAW_DIR7 [OUT_DIR]` | Head and spouse self-employment on the main job (work for someone else / self / both) and incorporation, by family-year, from extract 7 (J368162, 203 variables, 1968-2023; zip in `/mnt/project-files/psid/raw_extracts/J368162_selfemp.zip`, variable list `extract_varlists/J368162_variables.txt`). Writes `psid_selfemp_family_year.parquet`, which `build_worker_panel.py` merges on (`survey_year`, `fid`, role) into `self_employment`, `self_employment_src`, `incorporated`. |
| `scripts/build_t2_earnings.py RAW_DIR6 [OUT_DIR]` | Odd-year (2001-2021) head and spouse earnings, weeks and hours from the two-years-back items, extract 6 (J367983, 181 variables). Writes `psid_t2_family_year.parquet`. |
| `scripts/build_worker_panel_odd.py [PANEL_DIR]` | After the panel: `worker_panel_oddyears.csv` (odd years 2001-2021, same columns) and `checks/worker_panel_oddyears_checks.csv`. See `WORKER_PANEL.md`. |
| `scripts/compare_cps_industry.py XWALK_XLS XWALK_2022_XLSX [PANEL_CSV]` | Industry-share check of the worker panel against CPS ASEC 1987-2022 in the same 16 groups. Writes `output/cps_industry_compare.csv` and `output/cps_industry_compare_summary.csv`; results in `WORKER_PANEL.md`. |
| `scripts/build_worker_panel.py [PANEL_DIR]` | Worker panel: one row per head or spouse per earnings year, with person id, real earnings, hours, age, education, harmonized industry, occupation, employment and weights. Codebook: `WORKER_PANEL.md`. Writes `/mnt/project-files/psid/worker_panel.csv` and `output/worker_panel_checks.csv`, `output/worker_panel_industry_shares.csv`. |
| `/mnt/project-files/psid/psid_family_year.parquet` | 320,456 family-years (one per family and wave, for the head), 164 columns, 20 MB. |
| `/mnt/project-files/psid/psid_person_year.parquet` | 910,869 person-years (everyone in a responding FU in each wave), 20 columns, 8 MB. |

## Variable map: what was wrong in the first-pass (regex) map
The regex map (`varmap.py` before 2026-10-10) mis-assigned or missed these. All are fixed in the explicit table.
- **Wife labor income** was found only for 1968-1975 and 1993+. From 1976 to 1992 it is labelled `WIFES ANNUAL WAGE`, `WIFE 1976 WAGES` or `WIFE 19xx LABOR/WAGE`, but the codebook defines it as her labor income (V4379, V5289, V5788, V6398 ... V20436). In 1993 the right variable is V23324 (total labor income), not V21807 (excluding business and farm income).
- **Head labor income:** 1976 is V5031 (`HEAD TOTAL LABOR Y`). 1997 and 1999 are ER12080 and ER16463 (`LABOR INCOME-HEAD`).
- **Head wages:** 1968-1969 exist only in brackets (V251, V699; now `wages_h_bkt`). 1976 is V4373 (`ANNUAL WAGES`).
- **Unemployment and workers' comp:** 1970-1976 is one combined head item (V1214 ... V4397; the 1973 label says H+W, but the codebook says head). 1977-1993 head items are separate. Wife items exist only for 1985-1993 and 2005+. From 2005 the map now uses the generated annual amounts (`HEAD UNEMPLOYMENT COMPENSATION-2004` and so on), not the as-reported `AMT` items.
- **Social Security:** 1970 (V1212) is the head only, not head+wife. Head+wife is combined 1971-1985. Head and wife are separate 1986-1993 and 2005+. Only the family total is available 1994-2003.
- **Education:** heads have years of schooling in 1975-1984 and 1991+ and only bracket codes in 1968-1974 and 1985-1990 (the regex skipped the `BKT` versions and mixed the two types). Wife education is a bracket only in 1968 and 1972-1974, is asked only of new wives in 1973, and is missing in 1969-1971.
- **Marital status:** the reported (legal) status and the generated status (married or cohabiting, spouse present, 1977+) are now separate concepts.
- **Employment status:** 1994+ uses the first mention (ER2069 ...). The regex took the single 1994-1996 item for some years and nothing for 1997+. Wife status is not in the extract for 1968-1975 and 1977-1978.
- **Occupation and industry:** 1968-1980 use the retrospective 3-digit 1970 Census codes (`_A`/`_B`; these were coded only for selected heads). The original PSID 1-digit and 2-digit codes are in `occ_h_orig`/`indus_h_orig`, and 1974 V3529 is already 3-digit. 1981-2001 are 1970 3-digit codes, 2003-2015 2000 codes, and 2017+ 2010 occupation and 2012 industry codes (4 digits).
- **Family weights:** picked by year (core 1968-1992; revised core longitudinal 1993-1996; core/immigrant 1997-2023). The regex sometimes matched other variables.
- **Transfers (J366052):** SSI, other welfare, child support and help from relatives, mapped by scope: head only, head+wife combined, or head and wife separately (see the next section). Child support is head+wife in 1976-1980 and includes alimony in 1970-1976. Help from relatives is bracketed in 1968-1975.

## Definitions (family-year file)
- One row per family and wave, for the **head** (reference person from 2017): sequence number 1 and relationship 1 (to 1982) or 10 (1983+); in 1968 relationship 1. The **spouse** is the FU member with relationship 2, 20 or 22 and sequence 1-20. The 1968-1982 code 9 ("husband of head") and the 1983+ code 90 are not treated as spouses. Every wave has exactly one head per responding family. `married` = `spouse_present`.
- `year` is the survey year and `income_year` = year - 1. All amounts are nominal.
- **Sample** (from the head's ER30001): SRC < 3000, SEO 5001-6872, IMM9799 3001-3511, IMM1719 4001-4851, LATINO 7001-9308.
- **Weights:** `fam_weight` with `weight_series`. Latino families have weight 0 in the core weights (1990-1995). 2017 has 452 zero-weight families.
- **Individual weights (J366062)** are in the person file (`ind_wt_core`, `ind_wt_long`, `ind_wt_xs`) and, for the head, in the family file (`ind_wt_core_h`, `ind_wt_long_h`, `ind_wt_xs_h`). `ind_wt_core`: 1968-1989 core individual weight, 1990-1992 the updated 1989 core weight, 1993-1996 core longitudinal weight (Release 4 revision). `ind_wt_long` and `ind_wt_xs`: core/immigrant longitudinal and cross-sectional weights, 1997-2023 (the cross-sectional weights of 2023 sum to 319.5 million persons). 0 means not in that weight's sample (nonsample persons, Latino and immigrant samples in the core weights, people who joined after the interview). Values are as released, with no missing-data codes.
- **Education:** `educ_yrs_h` (0-17) takes the family-file years first, then the individual-file years for the head that wave (1968 and 1979+), then the bracket mapped to years (0-1→4, 2→7, 3→10, 4-5→12, 6→14, 7→16, 8→17). The source is in `educ_src_h`. Groups: `educ4_h` (<12, 12, 13-15, 16+) and `educ3_h`, CGM's groups (<12, 12-15, 16+). `educ_yrs_h_p` is a person-level value: the mode of the head's wave values at age 25+ (ties go to the higher value). It is useful because 2003-2007 have about 450 heads a year with education NA. The same fields exist for the spouse (`_sp`). Checks: in 1984 the family-file and individual-file years agree for 100% of heads, and in other years for 94-96%. Bracket codes line up with years (bracket 3 has a mean of 10.2 years and bracket 6 a mean of 13.9).
- **Employment status:** `emp_h` (raw), `emp_h8` (1976+ codes; in 1968-1975 code 4 = retired *or disabled*, `emp_scheme` says so), and `emp_h3` (working or temporarily laid off / unemployed / out of the labor force).
- **Occupation and industry:** `occ_h`, `indus_h` and `occ_w` with vintages `occ_vint`/`indus_vint`, and `occ_h_orig`/`indus_h_orig` with `occ_orig_vint`/`indus_orig_vint`. 0 (inapplicable) is set to NaN. 1968-1980 retrospective codes exist only for selected heads (about 70% have one).
- **Birth year:** `yob_h` is the modal reported year of birth (1988+ waves) or, failing that, survey year minus age (`yob_src_h`).
- **CGM labor income `cgm_inc`:** head + spouse labor income + unemployment + workers' comp + Social Security + SSI + other welfare + child support + help from relatives, using what each year has (`cgm_components`; gaps in `cgm_missing`; full table in `output/cgm_components.csv`):
  - 1968-1969: labor income + help from relatives (bracket midpoints) only.
  - 1970: head-only UC/WC, SS, welfare and child support.
  - 1971-1984: SS, SSI (from 1975) and welfare are head+wife; UC/WC and help are the head's.
  - 1985-1993 and 2005-2023: every component for head and wife.
  - **1994-2003:** labor income (consistent definition, below), family Social Security, and UC, WC, SSI, other welfare, child support and help from relatives annualized from the as-reported amounts (next section). ADC/AFDC/TANF is annualized too (`adc_h_ann`, `adc_w_ann`) but is not in `cgm_inc`: it is not in CGM's list and the extracts have no ADC item before 1994.
  - Labor income in `cgm_inc` is the consistent series (`labinc_h_cons + labinc_w_cons`). `cgm_inc_psiddef` is the same total with PSID's own labor income; the two differ only from 1994.
  - If any component is missing, `cgm_inc` is NaN. In 1994-2003 that hits 90-170 SRC/SEO heads per wave whose as-reported transfer amount is DK/NA (the generated items in other years are imputed by PSID), plus the Latino families of 1994-1995 and the 1997 immigrant families (business items not asked).

## Consistent labor income from 1994 (`labinc_h_cons`, `labinc_w_cons`)
From the 1994 survey PSID's head and wife labor income exclude farm income and the labor part of unincorporated business income; before, both were in. Both series are kept: `labinc_h`/`labinc_w` (PSID definition) and the consistent ones.
- `labinc_h_cons = labinc_h + farmlab_h + buslab_h` and `labinc_w_cons = labinc_w + buslab_w` (1994+). Before 1994 they equal the PSID series. `labinc_hw_cons` is the head+wife sum.
- `buslab_h`, `buslab_w`: PSID's labor part of business income (codebook: half of positive business income if the person worked in the business; 0 for a loss, no business, or an incorporated business).
- `farm_hw`: farm income as released (labor and asset parts; can be negative). `farmlab_h` = half of positive farm income, the same 50/50 rule PSID applies to business income; a loss gives 0. The codebook does not give a labor part for farm income, so the 50/50 split is our convention.
- **Attribution of farm income:** it is all given to the head. 1994-2013 the item is labelled "head" but the codebook says it is the head's and wife's farm income, split 50-50 when the farm-ownership item says joint; 2015+ it is labelled "head (reference person) and spouse", combined. The ownership/attribution items (e.g. ER3478 in 1994, ER11490 in 1997, ER60917 in 2015, ER66969 in 2017) are not in the extracts. Before 1994 farm income was counted in the head's labor income, so this keeps the series comparable. Farm income is rare: 4,568 nonzero family-years in 1994-2023 (121 in 2015+), 45 of them losses.
- Missing if a component is missing: the 1994-1995 Latino families (all items) and the 1997 immigrant families (business items coded "immigrant sample family").

## Annualizing the 1994-2003 as-reported transfers (`*_ann`, `*_full`)
In 1994-2003 PSID released UC, WC, SSI, ADC/AFDC, other welfare, child support and help from relatives only as an amount (`*_rep`) per time unit (`*_per`), for head and wife. The time-unit codes change across years and items, and were checked against the codebook and the data:
- 1994-1995, head ADC, SSI and other welfare: 1 month, 2 three months, 3 six months, 4 year, 7 other.
- 1994-1995, all other items: 1 week, 2 two weeks, 3 month, 4 year, 5 other.
- 1996-2003, all items: 3 week, 4 two weeks, 5 month, 6 year, 7 other.
- 8 DK and 9 NA are set to NaN; 0 is inapplicable (but a few positive amounts carry 0).

The codebook gives no annualization rule and the extracts have no months-received items for these years, so we use the usual PSID convention (amount × periods per year), with two documented changes:
- `*_full`: amount × 52, 26, 12, 4, 2 or 1.
- `*_ann` (the default, used in `cgm_inc`): the same, except **unemployment compensation**, which is paid for a spell, not all year: 16 weeks (= 8 two-week periods = 4 months; average UI duration in the 1990s was about 15-17 weeks). With full-year multipliers, UC per recipient head is about twice the PSID-generated annual amounts of 1993 and 2005 (e.g. 5,883 vs 3,331 and 3,199); with 16 weeks it is 2,977. Workers' comp stays full-year: most WC is reported per year or "other", and full-year fits the generated WC means better.
- A positive amount with unit "other", DK/NA or 0 is taken as an annual amount (951 cases in 1994-2003, flagged `k:unit_assumed_year` in `ann_flags`). A per-period amount whose full-year value exceeds $50,000 (e.g. $18,000 "per week" of help from relatives) is also taken as annual (53 cases, `k:unit_implausible_taken_as_year`). An amount DK/NA gives NaN.
- Check (`output/annualize_check.csv`, mean per recipient head, 1994-2003 average of yearly means vs generated 1993 and 2005): UC head 2,977 (3,331, 3,199); WC head 5,482 (4,973, 8,459); SSI head 4,827 (3,659, 5,436); other welfare head 4,061 (3,535, 2,621); child support head 3,926 (3,218, 4,464); help head 2,699 (2,039, 2,415). The annualized means lie between or near the two generated years, with no step at 1994 or 2005. Medians of WC and help are lower than in the generated years (the "other" units taken as annual are probably per-period amounts), and a few large as-reported amounts move single-year means (wife's SSI in 1995, wife's help in 1996-1997).

## Missing-data codes and top codes
- Codes are copied from the codebook value tables into `varmap.csv`: NA, DK, refused, "Wild code", and "Latino/Immigrant sample family" are set to NaN. Every set value is listed in the row's `na_flags` (concept names). Top and bottom codes are kept as values and flagged in `tc_flags`.
- Generated income amounts carry no NA codes ("all missing data were assigned", i.e. imputed by PSID). The exceptions are the Latino families in 1994-1995 (labor and family income, hours, taxable income all 9,999,999 → NaN; 2,106 and 1,834 heads) and the 1997 immigrant families' wages (441).
- **Top codes:** labor income and wages $99,999 (1970-1982 surveys), $999,999 (1983-1992), $9,999,999 after that. Only a handful of heads per year are top-coded (at most 16, in 1982). Family and taxable income had $99,999 top codes through the 1978-1979 surveys (at most 16 heads a year). Taxable income has bottom codes: -$9,999 in 1975-1978, hit by 9 heads in all; -$999,999 later, never hit. Transfers had $9,999 top codes in some 1970s years (rare).
- Bracket-only items: head wages 1968-1969 (`wages_h_bkt`), help from relatives 1968-1975 (`help_h_bkt`, midpoint in `help_h_bktmid`; code 8 = $10,000+ is set to 10,000), and the education brackets. Family income in 1972-1993 codes "$1 or less, including zero and negative" as 1.

## Validation highlights
- **Family counts** match PSID's published counts: 4,802 in 1968 (2,930 SRC + 1,872 SEO), 4,460 in 1969, 7,114 in 1989, 9,371 in 1990 (Latino added), 9,977 in 1993, 10,764 in 1994, 8,511 in 1996 (Latino dropped), 6,747 in 1997 (SEO cut, immigrant refresher added), 9,607 in 2017, and 9,152 in 2023.
- **CGM replication** (`output/cgm_sample_check.csv`): SRC male heads aged 20-65, surveys 1970-1992, excluding retired, housewives and students, positive `cgm_inc`, with a new unit when the education group changes. We get 1,139 / 2,919 / 1,134 units with T-bar 8.47 / 9.61 / 11.27 (no HS / HS / college). CGM report 1,104 / 2,816 / 1,110 and 8.58 / 9.57 / 11.06. Our share of zero-income observations dropped is 0.33% (CGM: 0.495%).
- **CPS check** (`output/cps_compare.csv`), male heads/householders aged 25-60, nominal means:
  - PSID/CPS mean ratio: 1.08-1.13 for income years 1987-1994, 0.96-1.04 for 1995-2003, 1.07-1.13 for 2004-2012, and 0.99-1.04 for 2014-2022.
  - Medians are within ±8% in all years (0.94-1.08).
  - Reasons the levels differ: the PSID head is always the husband in a couple, while the CPS householder can be the wife; and CPS raised its earnings top code in ASEC 1996, so CPS jumps +12% in income year 1995.
  - The share with positive earnings is 94-95% in PSID vs 93-94% in CPS for surveys 1988-1992 (93% in both in 1993), but 87-90% vs 90-93% for surveys 1994-2003. That gap is the 1994 change in the definition of labor income (business and farm labor income dropped); `labinc_h_cons` closes most of it (break check below).
- **Flagged jumps** (`output/jumps.csv`):
  - 1990 (+28% heads, Latino sample; mean age +1.2).
  - **1993→1994** (definition change; zero labor income among male heads 25-60 rises from 8.7% to 12.9% because self-employed heads lose farm and business labor income). See the next item.
- **1994 break check** (`output/break_1994_check.csv`, printed by `validate.py`): under the consistent definition the zero share among male heads 25-60 is 9.6% in 1994 (8.5% in 1995, 8.7% in 1996), against 8.7% in 1993, so the break closes to within 1 point (weighted: 7.4% in 1993; 12.9% PSID vs 8.6% consistent in 1994). Among male heads with positive hours, the zero share is 0.3-0.5% in 1989-1992 and 1.4% in 1993, then 6.4% (PSID) vs 2.8% (consistent) in 1994, falling to 0.3% by 2003 under the consistent definition. The leftover 1-2 points in 1993-1999 are full-time working heads with no wages and no farm or business labor part, already visible in 1993 (the first CAI wave), so they are not part of the 1994 definition change. The share with `cgm_inc` ≤ 0 goes from 1.9% (1993) to 2.0% (1994) consistent, against 2.8% with the PSID definition.
  - 1996 (Latino dropped; CPS top-code change).
  - 1997 (SEO cut by about half, immigrant sample added).
  - The biennial switch after 1997 is visible only as two-year gaps.
- **Imputation mass points:** the modal positive head labor income holds 5.8% of positive values in 1997 ($26,000), 6.2% in 1999 ($29,000), 5.2% in 2003 and 4.3% in 2005, against about 2% in other years. These look like assigned values for missing data; they matter for transitory-variance estimates, so consider dropping them or requesting the accuracy codes. In 1997 and 1999 head wages exceed head labor income for 470 and 207 heads, as released.

## Pension and annuity income (`build_pensions.py`)
- **Head:** 1968-1969 bracket only (midpoints, as for help from relatives). 1970-1983 is one item, "other retirement pay, pensions, annuities"; VA pensions are a separate item from 1984. 1993 adds annuities/IRAs and other retirement income. 1994-2003 are as-reported amounts with a time unit, annualized like the transfers: Month 12, Two weeks 26, Week 52, Year 1. A positive amount with unit Other or DK/NA is taken as annual, and so is a per-period amount whose full-year value exceeds $250,000 (a handful per year). Amount DK/NA gives NaN, for 42-63 heads per wave. From 2005 the series uses PSID's generated annual amounts, with IRAs separate from 2013. In 2003 the "other pension" item (ER22168) is zero for everyone, as released.
- **Spouse:** the series starts in the 1985 survey (VA plus other retirement, 1985-1992; pensions/annuities 1993-2011; VA, retirement, annuities, IRAs and other from 2013/2015). It is not available before 1985. `othtr_w` (wife's other transfer income, 1976-1983 except 1979) includes her pensions but also alimony and other items, so it is not counted.
- **Check** (`output/pensions_by_year.csv`): 9-11% of heads report pension income in 1969-1992 and 11-13% from 1996. The mean positive amount rises steadily from $1,700 (1968) to $8,400 (1992), $16,600 (2003) and $31,500 (2023). There is no step at 1993-1994 or at 2005.

## Caveats
- 1994-2003: the transfers in `cgm_inc` are annualized from as-reported amounts (assumed UC spell; see above), not PSID-generated annual amounts, and Social Security is a family total including other FU members.
- The consistent labor income uses our 50/50 labor share of farm income and gives all farm income to the head; the farm-ownership attribution items are not in the extracts. Business labor income is PSID's own split.
- Still missing: the farm attribution items (ER3478, ER11490, ER60917, ER66969 and their other-year equivalents); months-received items for 1994-2003 transfers (if they exist for some items, they would replace the assumed UC spell); head and wife Social Security separately for 1994-2003; PSID accuracy/imputation flags for labor income (for the 1997-2005 mass points).
- Weight series breaks: 1989 reweighting of the core sample (1990-1992 weights), 1993-1996 Release-4 revised longitudinal weights, and core/immigrant weights from 1997. The same breaks apply to the individual weights.
- Wife wages are separate only for 2015-2023. Taxable income is only head+wife combined. Individual employment status starts in 1979, individual education in 1968 (not 1969; 1970-1978 excludes heads and wives). Year of birth is in the extract only for 1988+ (not 1992).
- Occupation is missing for most non-workers from 1975 (CGM footnote 8). The retrospective 1968-1980 codes cover selected heads only.
- Latino families (1990-1995) have zero core weights and missing income in 1994-1995. Use `sample` to drop them.

## Rebuild worker_panel.csv from the repo
Works on any machine with GitHub and PSID access; nothing else is needed. Needs Python 3 with pandas, numpy and pyarrow (`pip install pandas numpy pyarrow`) and about 3 GB of RAM.

**1. Download the extracts from PSID.** Log in, go to *Data Center* → *Previous Carts*, and for each of the carts 366052, 366057, 366062 and 367939, plus 367983 for the odd years 2001-2021 (366067 is pensions, not needed) click **Select**, then check out with:
- Data Output Type: **ASCII Data With Stata Statements** (the default is SAS; the scripts read the `.txt` with the `.do`)
- tick **Create compressed file (.zip format)**
- All Individuals; subsetting criteria blank; codebook PDF is fine.

Each checkout gets a new job number; that is fine. Download the zips into one folder, all on the same day (PSID revises releases, and the extracts must line up row for row). If the saved carts are gone, build a new cart from *Data Center* → *Variable List* by pasting the matching file in `extract_varlists/` (one per original job).

**2. Run one command** from the repo root (`python` instead of `python3` on Windows):
```
python3 -I psid/scripts/rebuild_worker_panel.py ZIP_FOLDER OUT_FOLDER
```
It matches each zip to its role by its variable list (job numbers and file names don't matter), works in a new folder of its own, `OUT_FOLDER/.rebuild-<time>-<random>/`, which it deletes when it ends (it never deletes a folder by a fixed name, and refuses a `ZIP_FOLDER` inside its working folders), runs `build.py`, `build_spouse_industry.py` and `build_worker_panel.py`, and writes `OUT_FOLDER/worker_panel.csv`; with the 367983 zip it also runs `build_t2_earnings.py` and `build_worker_panel_odd.py` and writes `OUT_FOLDER/worker_panel_oddyears.csv`. Publishing is all-or-nothing: only after every build step has succeeded, the current release (all output files and `MANIFEST.json`) is moved aside into `OUT_FOLDER/.previous-<time>-<random>/` and the new files are moved in, manifest last. If any move fails (for example a file open in another program), every move is undone and `OUT_FOLDER` again holds the complete previous release; if even that fails, the error names the folder holding it. A run without the 367983 zip moves the older `worker_panel_oddyears.csv` aside with the rest, so both panels always come from the same run. The previous release stays in `.previous-*` until the next successful run. `OUT_FOLDER/MANIFEST.json` records the build time, repo commit, the zip behind each extract (job number, SHA-256) and the SHA-256 of every output. Takes about two minutes. Keep `OUT_FOLDER` outside the repo; the script refuses a folder inside it.

The variable map, industry crosswalk and CPI series are committed, so the Census crosswalk file, codebook PDFs and `varmap.py`/`industry_crosswalk.py` are not needed. Checked 2026-12-03: from the original four zips (renamed to new job numbers to mimic a fresh checkout) this reproduces `worker_panel.csv` byte for byte. A fresh download may differ slightly if PSID has revised the data; `build.py` prints a note if the number of individuals is no longer 85,536.

The step-by-step commands are in the next section; `build.py` and `build_spouse_industry.py` accept a folder holding a single `J*.txt`/`.do` pair with any job number.

## How to rerun
```
python3 -I psid/scripts/varmap.py /tmp/it_psid/raw2/J366057.do /tmp/it_psid/raw/J366052.do /tmp/it_psid/raw3/J366062.do \
    /tmp/it_psid/raw2/cb.txt /tmp/it_psid/raw/cb.txt /tmp/it_psid/raw3/cb.txt > psid/varmap.csv
python3 -I psid/scripts/build.py /tmp/it_psid/raw /tmp/it_psid/raw2 /tmp/it_psid/raw3   # writes /mnt/project-files/psid/*.parquet
python3 -I psid/scripts/validate.py                                           # writes psid/output/*.csv
python3 -I psid/scripts/build_pensions.py /tmp/it_psid/raw4                    # pensions (cb.txt = pdftotext -layout of J366067_codebook.pdf)
curl -sLO https://www2.census.gov/programs-surveys/demo/guidance/industry-occupation/industry-crosswalk-90-00-02-07-12.xls
python3 -I psid/scripts/build_spouse_industry.py /tmp/it_psid/raw5            # J367939 (tar.gz in /mnt/project-files/psid/raw_extracts/)
python3 -I psid/scripts/build_selfemp.py /tmp/it_psid/raw7                    # J368162 (zip in /mnt/project-files/psid/raw_extracts/)
python3 -I psid/scripts/industry_crosswalk.py industry-crosswalk-90-00-02-07-12.xls /mnt/project-files/psid/psid_family_year.parquet /mnt/project-files/psid/psid_spouse_industry_family_year.parquet
python3 -I psid/scripts/build_worker_panel.py                                 # worker panel (WORKER_PANEL.md)
python3 -I psid/scripts/build_t2_earnings.py /tmp/it_psid/raw6               # J367983, odd years 2001-2021
python3 -I psid/scripts/build_worker_panel_odd.py                             # worker_panel_oddyears.csv
```
`cb.txt` is `pdftotext -layout` of each `J3660xx_codebook.pdf`. Run the scripts from outside the raw directories.
