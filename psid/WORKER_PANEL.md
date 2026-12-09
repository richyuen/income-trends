# PSID worker panel (`worker_panel.csv`): codebook

One row per person per **earnings year**, for every PSID family head (reference person from 2017) and spouse/partner in a responding family, earnings years 1967-1996 (annual) and 1998-2022 (every other year). 500,212 rows, 45,139 people (320,456 head-years, 179,756 spouse-years).

- **Where:** `/mnt/project-files/psid/worker_panel.csv` (89 MB). It is person-level PSID data, so it stays out of this repo (PSID conditions of use).
- **Build:** `python3 -I psid/scripts/build_worker_panel.py` (about 15 seconds). It reads the family-year and person-year panels that `build.py` writes, `crosswalks/industry_crosswalk.csv` and `cpi/data/price_indexes_annual.csv`.
- **Checks:** `output/worker_panel_checks.csv` (by year: rows, coverage of each field, employed share, weighted mean real earnings and hours of employed male heads 25-60) and `output/worker_panel_industry_shares.csv` (weighted industry shares of employed heads, by year).

## Who is in it
PSID asks labor earnings, hours, occupation and industry only of the head and the spouse/partner, so other family members are not in the panel. The spouse is the family member with relationship 2, 20 or 22 (wife, husband, partner). Someone who is a spouse in some waves and a head in others (7,322 people, mostly after divorce or widowhood) keeps the same `person_id`, and `role` says which they were that wave. Persons in the Latino sample (1990-1995 surveys) are in the file but have zero weights and, for the 1994-1995 surveys, missing earnings.

## The requested fields
| Field | Definition |
|---|---|
| `person_id` | `ER30001 × 1000 + ER30002` (1968 interview number × 1000 + person number). These are PSID's permanent individual identifiers, the same in every wave. Checks: no person has two rows in a year, and no person has two sex codes. |
| `year` | Calendar year that earnings and hours refer to = survey year − 1. PSID asks about the previous calendar year. Interviews were annual to 1997 and every two years after, so earnings years are 1967-1996, then 1998, 2000, …, 2022. Odd years 2001-2021 are in a separate file, `worker_panel_oddyears.csv` (see below). |
| `labor_earnings` | Annual labor earnings in **2025 dollars** (CPI-U annual average, `cpi_u_2025` in `cpi/`, the deflator used elsewhere in this project), for the earnings year. It is PSID's labor income (wages and salaries, bonuses, overtime, tips, commissions, professional practice, market gardening, roomers and boarders) plus, from the 1994 survey on, the labor part of farm and business income, so the definition is the same in every year (`labinc_h_cons` / `labinc_w_cons`, see `README.md`). 0 means no earnings. Missing for the 1994-1995 Latino families and, for 1996 earnings, the 1997 immigrant families' business items. |
| `annual_hours` | Total annual hours worked on all jobs in the earnings year, including overtime (head: `hours_h`, spouse: `hours_w`). |
| `age` | Age reached during the earnings year = `year − birth_year`. `birth_year` is the person's most common value of (survey year − age at interview) across all their waves, so `age` rises by exactly one a year and does not jump when a reported age is inconsistent. It equals age at interview − 1 for 85% of rows and is within one year for 99%. The reported age is kept in `age_interview`. |
| `education_years` | Completed years of schooling, 0-17 (17 = graduate work), as reported that wave (family file for head and spouse; for 1968-1974 and 1985-1990 heads and some early spouses, PSID's bracket codes converted to years, see `README.md`). The 3.4% of rows with no value that wave take the person's nearest earlier wave (or, failing that, the nearest later wave); `educ_src` = `other_wave` marks them. |
| `industry_code` | **Harmonized industry** of the main job, 16 groups that mean the same thing in every year (table below; crosswalk in `crosswalks/industry_crosswalk.csv`). Heads and spouses. Spouse industry comes from extract 5 (J367939, `scripts/build_spouse_industry.py`). |
| `occupation_code` | Occupation of the main job, as coded by PSID (not harmonized): 1970 Census 3-digit codes for surveys 1968-2001 (1968-1980 retrospective codes, below), Census 2000 3-digit codes for 2003-2015, Census 2010 4-digit codes for 2017-2023. The vintage is in `occupation_vintage`. Heads and spouses. |
| `employed` | 1 if the person worked any hours in the earnings year (`annual_hours` > 0), 0 if they worked none. Where hours are missing, 1 if labor earnings were positive. This matches `year`; the status at interview is in `emp_status_interview`. |
| `person_weight` | PSID individual longitudinal weight of the interview wave: core individual weight for surveys 1968-1996 (`ind_wt_core`: 1968-1989 core weight, 1990-1992 updated 1989 core weight, 1993-1996 Release-4 core longitudinal weight) and the core/immigrant longitudinal weight from 1997 (`ind_wt_long`). The series is in `weight_series`. **Zero for 30% of rows**: nonsample persons (people who married into a PSID family, person number 170 and up), the Latino sample, and new immigrant-sample members before they get a weight. This is PSID's design; use `family_weight` if you need a weight for every head and spouse. |

## Extra fields
| Field | Definition |
|---|---|
| `survey_year` | PSID interview year (= `year` + 1). |
| `role` | `head` or `spouse` that wave. |
| `sex` | 1 male, 2 female (ER32000). |
| `birth_year`, `age_interview` | See `age`. |
| `pid68`, `pn`, `fid` | 1968 interview number, person number, and that wave's family interview number (to merge with the family-year panel on `survey_year` and `fid`). |
| `sample` | SRC, SEO, IMM9799, IMM1719, LATINO (from the 1968 ID). |
| `labor_earnings_nominal` | `labor_earnings` in current dollars. |
| `labor_earnings_psiddef_nominal` | PSID's own labor income in current dollars, which excludes farm and business labor income from the 1994 survey on. |
| `educ_src` | `family_file` or `other_wave`. |
| `industry_label` | Name of the harmonized group. |
| `bea_code`, `bea_title` | BEA fixed-asset industry (74 private industries, NAICS basis) of the job, from the original industry code (`crosswalks/industry_to_bea.csv`); GOV for government, HH for private households. Where the code spans several BEA industries (e.g. 1970 code 717 insurance = carriers + agencies, or a PSID 2-digit code), a mixed pseudo-industry such as `M70-717` (`M70`/`M00`/`M12` = 1970/2000/2012 Census code, `M2D` = PSID 2-digit code; members and weights in `crosswalks/bea_mix.csv`), whose intensity in `tech/tech_intensity_bea.csv` is the crosswalk-weighted mean of its BEA industries' values. Every row with the same code gets the same `bea_code`. Join key for the technology-intensity files in `tech/` (on `bea_code` and `year`). |
| `bea_split` | 1 if the industry code spans several BEA industries (`bea_code` is then a mixed `M..` pseudo-industry). |
| `industry_code23`, `industry_label23` | Finer version of `industry_code`: the 23 major industry groups of the 1990-basis Census scheme, numbered as the CPS ASEC major industry recode A-MJIND in the 1992-2002 files. Nests exactly in the 16 groups (`crosswalks/industry_groups_23_to_16.csv`). Blank where the source code straddles two of the 23 groups (see "23-group version" below). |
| `industry_code_orig` | The original PSID 3-digit (4-digit from 2017) Census industry code, to audit the mapping. |
| `industry_vintage` | `census1970`, `census2000` or `census2012`: the classification of `industry_code_orig`. |
| `industry_code_psid2d` | Original PSID 2-digit industry code, surveys 1971-1980 (heads and spouses). |
| `industry_src` | Where `industry_code` came from: `census1970`, `census2000`, `census2012`, or `psid_2d` (1971-1980 heads and spouses with no retrospective 3-digit code; 6-14% of employed heads in those years, about 2% of employed spouses). |
| `occupation_vintage` | `census1970_3d_retro`, `census1970_3d`, `census2000_3d`, `census2010_4d`. |
| `occupation_code_psid_orig`, `occupation_psid_orig_vintage` | Heads, surveys 1968-1980: PSID's original 1-digit (1968-1970) or 2-digit occupation codes (1974 is already a 1970 Census 3-digit code). |
| `emp_status_interview` | Employment status at the interview (first mention, 1976+ codes): 1 working, 2 temporarily laid off / sick or maternity leave, 3 unemployed, 4 retired, 5 disabled, 6 keeping house, 7 student, 8 other. Missing for heads before the 1976 survey (different codes) and spouses before 1976 and in 1977-1978. |
| `working_at_interview` | 1 if `emp_status_interview` is 1 or 2. |
| `weight_series`, `family_weight` | See `person_weight`. `family_weight` is the family weight of that wave (`fam_weight` in the family panel). |
| `self_employment` | Main job at the interview (survey year): 1 works for someone else only, 2 both someone else and self, 3 self-employed only. PSID "Do you work for someone else, yourself, or what?". Heads every wave 1968-2023; spouses 1976 and 1979-2023 (not asked 1968-1975, 1977-1978). From extract 7 (J368162, `scripts/build_selfemp.py`). DK/NA and inapplicable (not working, no main job) are blank. Blank in `worker_panel_oddyears.csv`. |
| `self_employment_src` | `current` (main job now, surveys to 2001), `last_job` (1984-2001: last main job of someone not working now, asked of the unemployed), `current_or_recent` (2003 on: current or most recent main job of anyone who worked for money in the last two years). In 1994-1996 people with two main jobs answer a follow-up for "that main job", which replaces a "both" answer. |
| `incorporated` | For the self-employed: 1 unincorporated business, 2 corporation. Heads 1975-1976 and 1985-2023, spouses 2003-2023. |

## Harmonized industry
The scheme is the 1990 Census industry classification (SIC-based) collapsed to 16 groups. The 1970 Census codes PSID used for surveys 1968-2001 map into it directly, and the Census 2000 and 2012 codes map through the Census Bureau's official crosswalk, which gives the 1990 code each 2000/2012 category came from.

| Code | Group |
|---|---|
| 1 | Agriculture, forestry, and fisheries |
| 2 | Mining |
| 3 | Construction |
| 4 | Manufacturing, durable goods |
| 5 | Manufacturing, nondurable goods |
| 6 | Transportation, communications, and utilities |
| 7 | Wholesale trade |
| 8 | Retail trade (incl. eating and drinking places) |
| 9 | Finance, insurance, and real estate |
| 10 | Business and repair services |
| 11 | Personal services (incl. private households, hotels) |
| 12 | Entertainment and recreation services |
| 13 | Health services |
| 14 | Educational services |
| 15 | Other professional and social services (legal, engineering, accounting, research, management, social services, religious and membership organizations, museums) |
| 16 | Public administration (incl. active duty military) |

### 23-group version (`industry_code23`)
The 16 groups merge some of the Census major groups because they are thin in PSID; nothing in the codes forces it. `industry_code23` keeps them separate, in the numbering of the CPS ASEC major industry recode A-MJIND before 2003 (CPS March 2002 technical documentation): 1 agriculture, 2 mining, 3 construction, 4 durable and 5 nondurable manufacturing, 6 transportation, 7 communications, 8 utilities and sanitary services, 9 wholesale, 10 retail, 11 FIRE, 12 private households, 13 business and repair, 14 personal services except private households, 15 entertainment and recreation, 16 hospitals, 17 medical except hospitals, 18 educational, 19 social services, 20 other professional, 21 forestry and fisheries, 22 public administration, 23 armed forces.
- **Crosswalk between the two columns:** `crosswalks/industry_groups_23_to_16.csv` (one row per 23-group: its 16-group, and the matching CPS codes: A-MJIND and the 14-group longest-job recode WEMIND, 1992-2002). The 16 groups merge 1+21, 6+7+8, 12+14, 16+17, 19+20 and 22+23.
- **Mapping:** the same rules as the 16 groups, one level finer (columns `harm23` in `crosswalks/industry_crosswalk.csv`). The 1990-code ranges reproduce Census's own recode: applied to the CPS ASEC 1996 and 2002 longest-job codes, they give Census's detailed recode group (WEIND) for every worker except armed forces, which WEIND puts with public administration.
- **Blank, though `industry_code` is set** (1,595 rows, 0.5% of rows with an industry): PSID 2-digit codes 83 (personal services, may include private households), 86 (all health, hospitals or not) and 88 (professional services, social or other), the 1971-1980 fallback for people without a retrospective code; and one invalid 1970 code.
- **Thin groups:** per year, employed heads and spouses number a median of 10 in forestry and fisheries, 47 in mining, 73 in entertainment, 83 in social services, and 114-126 in communications, private households and utilities; armed forces exist only from the 2002 earnings year (military codes start with the 2003 survey). Use the 16 groups for estimation by industry.

**How each PSID vintage is mapped** (`scripts/industry_crosswalk.py`; every code, its rule and its PSID count are in `crosswalks/industry_crosswalk.csv`):
- **1970 Census 3-digit** (surveys 1968-2001): by the ranges of the 1970 Census code list. Four codes are moved to where the 1980/1990 scheme put them: postal service 907 to transportation (1990 code 412), commercial research labs 729 and management consulting 738 from business services to professional services (1990 codes 891, 892), and "not specified manufacturing" 398 to durable goods (as 1990 code 392 and 2000 code 399).
- **Census 2000 3-digit** (surveys 2003-2015) and **Census 2012 4-digit** (2017-2023): each code goes to the 1990 code the Census crosswalk lists (the first one where a category was split), then to its group. This moves the NAICS reshuffles back to the SIC basis: newspaper and other publishing to nondurable manufacturing, restaurants and bars to retail, software publishing, data processing and computer design to business services, veterinarians and landscaping to agriculture, waste management to utilities, video rental to entertainment, travel agencies to transportation. The few 2000/2012 categories with no 1990 equivalent are assigned by hand: support activities for mining and "not specified mining" to mining; management of companies to group 15 (with 1990 code 892, management services); internet publishing to business services; internet service providers to communications; electronic markets and mail-order to wholesale and retail.
- **PSID 2-digit codes** (surveys 1971-1980, only for people without a retrospective code): mapped by their labels. Code 49 (manufacturing, NA which) goes to durable; 85 (printing and publishing) to nondurable; 69 (trade, NA wholesale or retail) and 99 (NA) stay missing.
- **Military** is folded into public administration because the 1970 Census industry scheme has no armed-forces industry: before the 2003 survey PSID coded military heads to public administration, and the separate military codes appear only from 2003. With the fold, public administration is 7.2% of employed heads in 2000 and 7.0% in 2002.
- Invalid codes (PSID's "wild codes", NA/DK) stay missing: 10 head-years and 10 spouse-years with a wild code.

**Breaks to know about** (`output/worker_panel_industry_shares.csv`, weighted shares of employed heads and of employed spouses, by year). For heads:
- **1980 to 1981 earnings** (1970 codes throughout): no visible break.
- **2000 to 2002 earnings** (1970 → 2000 codes): retail rises from 11.2% to 13.7% and stays at 12.3-13.9% afterwards, while both manufacturing groups fall by about 1 point each. Part of the manufacturing drop is the 2001 recession, but the retail step is mostly the classification change: a code-to-code crosswalk cannot split categories that were divided between groups. The same step shows among heads working at the interview (11.2% to 13.1%), so it is not the wider 2003+ coverage (next point).
- **2014 to 2016 earnings** (2000 → 2012 codes): no visible break.
- **Coverage:** for surveys 1981-2001 PSID coded industry only for people working (or temporarily laid off) at the interview; from 2003 it codes the current or most recent main job. So 85-93% of heads employed in the earnings year have an industry code for earnings years 1980-2000, against 97.7-99.8% from 2002. In 1967-1969 coverage is 81-90% (retrospective codes only; the original PSID codes for 1968-1970 are not in the extract); 1970-1979 is 97-98% with the 2-digit fallback.

For spouses:
- **1979 to 1980 earnings:** before the 1981 survey, spouse industry exists only as PSID's retrospective codes, which were assigned to a selected group (original-sample wives who reported jobs in at least three waves, or who had died by 1992), plus a few original 2-digit codes. Among those coded, retail is 16.6-17.6% of employed spouses in 1975-1979 and 13.3% in 1980, while education (15.1% to 18.2%) and health (12.5% to 14.6%) rise. The selected group differs from all working wives, so treat 1967-1979 spouse industry levels with caution and compare trends from 1980 on.
- **2000 to 2002 earnings** (1970 → 2000 codes): education falls from 19.2% to 17.0% and other professional and social services rise from 7.9% to 9.9%, most likely child day care, which the 1970 scheme put partly under educational services and the 1990 scheme under social services. Retail does not step for spouses (12.8% to 13.0%).
- **2014 to 2016 earnings:** no visible break.
- **Coverage of employed spouses:** 72-79% in 1967-1969, 99% in 1970-1977, 91% in 1978-1979, 75-89% in 1980-2000, and 98-99.7% from 2002.

**Timing:** industry and occupation describe the main job at the interview (spring to fall of `year` + 1), not necessarily the job held during `year`. For people who changed jobs between the two, the code is the new job. This is how PSID collects it; the alternative of using the interview in `year` is impossible after 1997, when there is no interview in even years.

## What is missing, and the PSID variables to request
- **Spouse industry** was added from extract 5 (J367939, downloaded 2026-12-02; the variable list is in `scripts/build_spouse_industry.py` and `/mnt/project-files/notes/psid-extract5-guide.md`). The raw bundle is kept at `/mnt/project-files/psid/raw_extracts/J367939_spouse_industry.tar.gz`.
- **1997 and 1999 earnings:** not available. The 1999 survey asks only total family income for 1997, and the 2001 survey asks nothing about 1999.

## Odd years 2001-2021: `worker_panel_oddyears.csv`
Since 2003, every survey asks head and spouse a short block about the calendar year two years before the interview: whether they worked for money, weeks worked, usual hours per week, and "about how much did you earn altogether" from all work including self-employment, with a time unit. These come from extract 6 (J367983, 181 variables, downloaded 2026-12-03; list in `extract_varlists/`), processed by `scripts/build_t2_earnings.py` and `scripts/build_worker_panel_odd.py`.

`worker_panel_oddyears.csv` has the same columns as `worker_panel.csv`, one row per head or spouse of surveys 2003-2023 for `year` = survey year − 2 (148,149 rows), plus:
| Field | Description |
|---|---|
| `earnings_source` | `t2_report` for every row (the even-year file has no such column; it is the regular income section). |
| `t2_unit` | Time unit of the reported amount: 6 year (most), 5 month, 4 two weeks, 3 week, 2 day, 1 hour. |
| `t2_imputed` | PSID imputed the amount (almost never). |

Concatenate with `worker_panel.csv` for an annual panel 1967-2022 without 1997 and 1999.

**How rows are built.** Each odd-year row copies the person's row for `year` + 1 from the same survey (identity, role, sex, birth year, education, weights, family id); `age` = `year` − birth year. The person is whoever was head or spouse at the interview, two years after the earnings year. Industry and occupation are blank: they are not asked about that year.
- `labor_earnings`: the amount annualized by its unit (month × weeks/52 × 12; two weeks × weeks/2; week × weeks; day × 5 × weeks; hour × hours/week × weeks), in 2025 CPI-U dollars. Did not work for money → 0. Don't know or refused → missing (5-11% of employed male heads, against 0% in the even years, where PSID imputes). Losses stay negative.
- `annual_hours` = weeks worked × usual hours per week; `employed` = worked for money that year.

**How it compares with the regular even-year reports** (male heads 25-60, weighted; `checks/worker_panel_oddyears_checks.csv`):
- Medians line up with the neighboring even years (2001: $76.4k against $74.8k in 2000 and $71.6k in 2002; 2021: $71.3k against $72.1k and $71.5k, 2025 dollars). The person-level mean of log odd-year earnings minus the average of the two neighbors is between −0.03 and +0.04.
- The 10th percentile is higher in odd years ($19.5-29.4k against $17.9-28.7k): a single "earned altogether" question with DK left missing gives fewer very low values than the detailed even-year income section.
- Hours are 2-7% higher (usual hours × weeks rather than the even years' annual hours).
- A person's log odd-year earnings correlate 0.70-0.86 with the neighboring even years, against 0.64-0.77 between the two even years themselves, so the odd years are consistent with the person's history. 2021 is the weakest (0.62 and 0.70) and has the most missing amounts (11%); 2019 and 2021 also have more amounts given per hour or month (6-10% against 1-2% earlier), which are annualized and noisier.
- Use the odd years for annual changes and timing with care: the definition differs from the even years (one question, no imputation, usual rather than actual hours), so a one-year change across sources mixes years and measures. Two-year changes within each source (odd to odd, even to even) are clean.

## Other caveats
- Imputation mass points in head labor income in the 1997-2005 surveys (see `README.md`) carry over to `labor_earnings`.
- Top codes are kept as values ($99,999 in the 1970-1982 surveys, $999,999 in 1983-1992; 66 head and spouse rows in all are at or above the top code, see `README.md`).
- Weight series breaks at the 1990, 1993 and 1997 surveys (see `README.md`). Use `weight_series` when pooling.
- Age at interview is inconsistent across waves for some people (4.3% of people have a reported-age-implied birth year that spans more than two years); `age` uses the modal birth year.

## Check against CPS ASEC industry shares
`scripts/compare_cps_industry.py` puts the CPS ASEC through the same 16 groups and compares weighted shares by earnings year, 1987-2022 (`output/cps_industry_compare.csv`; era averages in `output/cps_industry_compare_summary.csv`).
- **Who is compared:** in PSID, employed heads and spouses with a positive person weight. In the CPS, people 18+ who worked last year and are householders, spouses, unmarried partners or other non-relatives (the people who would be PSID heads or spouses), weighted by `marsupwt`. CPS industry is the longest job last year, coded in Census 1980 codes to ASEC 2002 and in Census 2002, 2007, 2012, 2017 and 2022 codes after that. These are mapped to 1990 codes through the Census crosswalks (2017 and 2022 codes through `2022-Census-Industry-Code-List-with-Crosswalk.xlsx`), and armed forces go to public administration, as in PSID. Every CPS worker with an industry code gets a group.
- **Overall fit:** the share of workers who would have to change group to make the two distributions equal (the dissimilarity index) is 3.9-6.5% in every year, with no trend.
- **Largest gaps** (PSID minus CPS, percentage points, 1987-2000 / 2002-2022 averages): retail −1.9 / −1.6; business and repair services −1.4 / −0.6 (PSID catches up from the late 1990s); education +2.0 / +0.1; durable manufacturing +0.8 / +0.8; agriculture +0.1 / +1.0. Every other group is within ±0.8 points in both eras.
- **The 2000→2002 retail step** in PSID (11.7% to 13.5%) also appears in the CPS (14.0% to 15.1%) when the CPS codes go through the same crosswalk, so it is mostly the 1990s-to-NAICS classification change, not a PSID problem.
- **Trends match:** durable manufacturing falls from 12.7% to 7.8% in PSID and from 11.2% to 6.5% in the CPS (1987-2022); business services rise from 4.2% to 8.2% and from 6.0% to 8.3%; education converges to about 10% in both.
- **Why they still differ:** PSID codes the job at the interview, the CPS the longest job of the year; the CPS group includes unrelated adults who share a home, while PSID covers only family heads and spouses; and PSID has fewer post-1968 immigrants before the 1997 and 2017 refresher samples.

## Extract 8 (J368180, 2026-12-09): job-ending reasons, employer tenure, own union coverage

`psid/scripts/build_jobreasons.py RAW_DIR8 [OUT_DIR]` writes `psid_jobreasons_family_year.parquet` (one row per survey year and family interview number, heads only): why_unemp, why_prev (1988-2001), why_job2-4 (2003-2023), displaced (folded/moved or laid off/fired), quit, job_ended, tenure_years with present employer, union_cov (main job covered by a union contract), union_mem. Merge to the worker panel on (survey_year, fid) for rows with role == head. Raw zip: /mnt/project-files/psid/raw_extracts/J368180_jobreasons_tenure_union.zip. Variable list in the script docstring.
