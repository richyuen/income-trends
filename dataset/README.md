# Parameter dataset for the life cycle model

Step 4 deliverable. Built by `python3 -I dataset/build_dataset.py` from `extend/output/parameters.csv` (PSID; CGM household income: head and spouse labor income plus transfers, thousands of 1992 dollars, CPI-U; SRC male heads aged 20-65, 22-65 with a college degree; incomes under $2,000 in 1992 dollars dropped).

Model (CGM 2005):

    log Y = const + married*m + hhcomp*h + f(age) + v + e,   f(age) = c0 + c1*age + c2*age^2/10 + c3*age^3/100
    v_t = v_{t-1} + u,   Var(u) = s2_perm,   Var(e) = s2_trans
    retirement income = lambda * exp(const + married*mean_married + hhcomp*mean_hhcomp + f(65))

| File | What |
|---|---|
| `income_process_model.json` | Ready-to-use sets, each for all households pooled (`all`, ages 20-65, no education or cohort split) and by education: `baseline_1969_2022` (recommended), `recent_2007_2022`, `cgm_window_1969_1991`; each with the profile cubic, constant, controls and their means, shock variances with bootstrap SEs, estimated replacement rate and fitted income at 65, and an `ar1_alternative` block (rho, s2_init, s2_innov, s2_me with SEs, start age) to use instead of the random walk if the model wants persistent but not permanent shocks (Choukhmane and de Silva 2026 specification; see `extend/README.md` section 5). `replacement_rate_default` holds the project's choice, 0.87 / 0.78 / 0.68, and 0.69 for the pooled set (same definition). |
| `income_process_parameters.csv` | Long format: one row per period x cut x group x parameter, with value, SE (shock variances), unit and description; `ar1_*` parameters for periods full, cgm and p4, cuts all and education. Cuts: all, education, industry, income_q (lifetime rank), income_q_init (initial rank; use for variances), cohort (all years only). Periods: cgm 1969-1991, full 1969-2022, p1 1969-1980, p2 1981-1992, p3 1993-2006, p4 2007-2022 (income years). |
| `age_profiles.csv` | Fitted income at each age for every period x cut x group: log level, thousands of 1992 dollars and of 2024 dollars (CPI-U factor 2.236), with marital status and household size at sample means. |
| `tech_jump_scenario.json` | Optional displacement jump to add to the household income process for workers whose industry has a large software rise (from the AI change report, `tech_risk/scripts/ai_review.py` and `ai_jump.py`): extra jump probability per large rise, share of worker-years exposed, household-income depth by years 1-2, 3-4, 5-6 (log points), what happens after six years (test recovered and permanent), the ordinary large-loss path for comparison. Point estimates with wide intervals; a scenario, not a structural estimate. **Main case:** `extra_jump_probability_per_large_rise` is the PSID estimate with worker controls (occupation, state, industry union coverage, plus age, education, industry and year). The matched CPS and the SIPP do not reproduce it (both weaker designs for this question; see the report's reconciliation part). **Low case:** `low_case` scales the probability by how much of the PSID effect survives when the three surveys are pooled on a common one-year footing, a sensitivity with the same depth and recovery path; `status` gives the current numbers. |

Notes: profiles include each period's aggregate real growth (no year effects), as in CGM. Variances are in log points squared. Period-specific replacement rates are noisy; the project uses 0.87 / 0.78 / 0.68. The report (`report/income_process_report.html`, built by `report/build.py`) explains every number; method and caveats are in `extend/README.md`.
