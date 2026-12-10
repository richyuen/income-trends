# Technology intensity and earnings risk

Does working in a more technology-intensive industry change average earnings growth, earnings dispersion, downside risk and permanent/transitory shock variances? PSID worker panel (men aged 25-60, SRC sample, earnings at least $2,000 of 1992; women as a robustness run), 1967-2022, merged with the BEA-based intensity measures in `psid/tech/`.

- `scripts/tech_risk.py` estimates everything (about 1 minute; reads `/mnt/project-files/psid/worker_panel.csv`, writes aggregate tables only to `output/`). Method notes are in its docstring.
- Published report: https://claude.ai/artifact/EN1WVTjUEhpHxCGyw6WAkk
- `scripts/lags_c.py` reruns spec C with intensity at t+2, t, t-2, t-5, t-10, t-15 and 5/10-year changes (`output/regressions_c_lags.csv`, about 20 seconds). No timing shows lower risk with higher within-industry intensity.
- `scripts/extensions.py` (about 1 minute): upside risk (30+/50+ log point gains, P5-P95 by tercile), unconditional quantile (RIF) regressions, persistent worker traits (E: earnings history before the window; D: person fixed effects; Ds: stayers; Dr: D + starting level), heterogeneity (earnings tercile at t-2, industry switchers, college, age), and every analysis with the 10-year change in intensity instead of the level. Outputs `output/ext_*.csv`.
- `scripts/oddyears.py` (about 1 minute): adds the odd earnings years 2001-2021 from `/mnt/project-files/psid/worker_panel_oddyears.csv` (single total-earnings question asked two years later; industry from the interview in the odd year). Two-year moments, shocks and regressions for even windows, odd windows and both, plus one-year growth and one-year shock variances 1968-1995 vs 2001-2021. Outputs `output/odd_*.csv`.
- `scripts/build_report.py` + `scripts/report_template.html` build `tech_risk_report.html` (self-contained page, charts drawn from embedded data).

## Method in brief
- Intensity: two lead measures, R&D / gross output (R&D/sales, innovation) and software investment / gross output (software/sales, technology use); R&D share of the fixed-asset net stock and ICT share as robustness checks. Industries ranked within each year among sample workers (mid-point percentile), terciles of that rank; government and private households kept as a reference group.
- Two-year changes everywhere (annual PSID to 1996, biennial after). Origin industry for growth t to t+2 is the row of t-2 (job at the interview in t-1).
- Residual log earnings: log earnings minus a year-specific cubic in age.
- Downside risk: shares with a residual two-year loss of 30+ (and 50+) log points, share whose earnings halve including exits, P10/P50/P90, Kelley skewness, kurtosis.
- Shocks: two-year moment estimator (transitory = -Cov(d1, d2), annual permanent = (Var(d) + 2 Cov) / 2) by origin tercile, and Carroll-Samwick (`extend/scripts/incproc.cs_variances`) by the person's modal tercile.
- Regressions: outcomes on the within-year rank, clustered by person; with year/age/education controls (A), plus 16 industry groups (B), BEA-industry fixed effects with the intensity level (C), both measures together (J), by period (P).

## Main findings (men)
- High R&D tercile: 30+ log point loss in 2 years 12.9% vs 15.7% low; earnings halve 7.4% vs 9.9%; transitory variance 0.067 vs 0.099; permanent variance 0.029 vs 0.035 (lower only in 1967-1985).
- Within 16 industry groups the loss effect halves; within BEA industries over time it is zero. It is a between-industry correlation, not an effect of rising intensity.
- No consistent growth premium; high R&D grew 1.2% a year slower than peers in 1986-1999.
- Cross-sectional dispersion in high R&D industries was far lower in the 1970s and has caught up; their P90-P50 rose from 0.52 to 0.89.
- ICT: a weaker version that fades after 2000. Women: smaller gradients.

## AI change report: current build
Standalone report on rising software/sales and men's earnings risk (PSID primary, worker controls in every regression; CPS, SIPP and public LEHD as external validation). Published at https://claude.ai/artifact/EVq9RkLUDiJjP4QFtWa4G9; copy in `/mnt/project-files/tech-risk/ai_change_report.html`. Structure: 1 Summary, 2 Research design and data, 3 Empirical findings, 4 Mechanisms and persistence, 5 External validation, 6 Implications for AI, 7 Life-cycle model, appendix.

Environment: Python 3.13 with `requirements.txt` (`pip install -r tech_risk/requirements.txt`). `make -C tech_risk report` rebuilds in dependency order; `make -C tech_risk test` runs the unit tests.

| Script | Blocks (`ONLY=`) | Output |
|---|---|---|
| `scripts/ai_changes.py` | bea, main, dose, lev, checks, persist, who, hours, timing, rif, pt, size, alt, women, level, industry, scenario, extra, ... | `output/ai_est_<block>.csv` |
| `scripts/ai_review.py` | cut, recov, sizeq, cycle, sample, swtype, holdout, returns, occ, hh, selfemp, bargain, rev, work, gaps, ctl, dollars | `output/ai_est_<block>.csv` |
| `scripts/ai_review2.py` | ident (trends, prior conditions, surprise, real and per-hour exposures), infer (sector clusters, Webb weights, test-inversion intervals, industry-year cells), wave (leave-one-wave-out), mom (raw vs centred second moment), decomp (employer/pay/hours/self-employment), mix (moment-matched loss mixture) | `output/ai_est_<block>.csv` |
| `scripts/ai_common.py` | PSID, SIPP and CPS on common years, cells and composition | `output/ai_est_common.csv` |
| `scripts/ai_cps.py`, `ai_sipp.py`, `ai_reconcile.py`, `ai_stable.py`, `ai_lehd.py` | survey comparisons | `output/ai_est_{cps,sipp,recon_*,stable,lehd}.csv` |
| `scripts/ai_jump.py` | life-cycle model: scenarios, probability x persistence grid, deterministic vs mean-preserving jump, return-dependent jump, grid convergence (`ALPHA_STEP`) | `output/ai_est_jump.csv`, `output/ai_jump_spec.json` (the jump part of the scenario file) |
| `scripts/ai_gauss.py` | normal-shock alternative to the jump (same mean and variance; quantile-calibrated), same model with several shock types | `output/ai_est_gauss.csv` |
| `scripts/ai_cgm_equiv.py` | CGM-equivalent extra permanent/transitory variances and mean drops for the jump, and welfare scale factors. `--nojson` runs the model only; `--json` is the single writer of `dataset/tech_jump_scenario.json` (jump part from `output/ai_jump_spec.json` + `cgm_equivalent` with its own provenance; schema `dataset/tech_jump_scenario.schema.json`, checked by the tests); `--means` refreshes the mean paths only | `output/ai_est_cgmeq.csv`, `dataset/tech_jump_scenario.json` |
| `scripts/build_ai_report.py` (+ `build_ai_review2.py`, `ai_report_template.html`) | fills `{v:key}` tokens from every `ai_est_*.csv`, numbers sections/tables/figures | `ai_change_report.html` |

Provenance: each block run records time, script, git commit, bootstrap draws and panel build in `output/ai_blocks.json`. The build refuses to write the report if a token is unresolved, a value is `nan`, a derived block (dollars, jump) is older than its inputs, or the dollar and model probabilities disagree with their sources.

Life-cycle solver: saving by the endogenous grid method (`ai_jump.egm_state`, shared by `ai_gauss.py` and `ai_cgm_equiv.py`), stock share on a 1-point grid; welfare costs are stable across the cash grids tested (test). Until 2026-12-10 saving was a grid search, which made costs of a few tenths of a percent depend on the grid, risk aversion 10 most.

Conventions: a band is `lo <= rise < hi` (flat = `-0.1 <= rise < 0.1`); the "large rise" coefficient compares 0.3+ rises with all other windows; RIF quantiles and densities come from the post-1990 reference windows; jump probabilities in the model are per year while no jump is active.

Earlier work on both reports, in date order, is in `CHANGELOG.md`.
