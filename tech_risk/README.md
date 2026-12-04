# Technology intensity and earnings risk

Does working in a more technology-intensive industry change average earnings growth, earnings dispersion, downside risk and permanent/transitory shock variances? PSID worker panel (men aged 25-60, SRC sample, earnings at least $2,000 of 1992; women as a robustness run), 1967-2022, merged with the BEA-based intensity measures in `psid/tech/`.

- `scripts/tech_risk.py` estimates everything (about 1 minute; reads `/mnt/project-files/psid/worker_panel.csv`, writes aggregate tables only to `output/`). Method notes are in its docstring.
- Published report: https://claude.ai/artifact/EN1WVTjUEhpHxCGyw6WAkk
- `scripts/lags_c.py` reruns spec C with intensity at t+2, t, t-2, t-5, t-10, t-15 and 5/10-year changes (`output/regressions_c_lags.csv`, about 20 seconds). No timing shows lower risk with higher within-industry intensity.
- `scripts/extensions.py` (about 1 minute): upside risk (30+/50+ log point gains, P5-P95 by tercile), unconditional quantile (RIF) regressions, persistent worker traits (E: earnings history before the window; D: person fixed effects; Ds: stayers; Dr: D + starting level), heterogeneity (earnings tercile at t-2, industry switchers, college, age), and every analysis with the 10-year change in intensity instead of the level. Outputs `output/ext_*.csv`.
- `scripts/oddyears.py` (about 1 minute): adds the odd earnings years 2001-2021 from `/mnt/project-files/psid/worker_panel_oddyears.csv` (single total-earnings question asked two years later; industry from the interview in the odd year). Two-year moments, shocks and regressions for even windows, odd windows and both, plus one-year growth and one-year shock variances 1968-1995 vs 2001-2021. Outputs `output/odd_*.csv`.
- `scripts/build_report.py` + `scripts/report_template.html` build `tech_risk_report.html` (self-contained page, charts drawn from embedded data).

## Method in brief
- Intensity: R&D share of the industry's fixed-asset net stock (main), ICT share, and R&D / gross output (robustness). Industries ranked within each year among sample workers (mid-point percentile), terciles of that rank; government and private households kept as a reference group.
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

## Extensions (2026-12-03)
- Upside: high R&D tercile also has fewer large gains (30+ log points: 11.9% vs 16.1% low); P95 +56 vs +77. Raw differences compress both tails.
- Quantile (RIF) regressions, R&D rank 0 to 1: P5 +23, P10 +19, median 0, P90 -20, P95 -31 log points (A). With earnings-history controls (E) the bottom tail stays (+25, +21) and the top shrinks to about -5.
- Persistent traits: E strengthens the loss effect (-5.5 points) and makes growth positive (+2.5% a year). Person fixed effects (D) flip the sign (losses +3.7); adding the starting earnings level (Dr) removes it (+0.4), so D's flip is within-person mean reversion.
- Heterogeneity: effects concentrated among non-college men and the bottom earnings third; stayers more than switchers; top earners in high R&D grow 1.1% a year faster.
- Intensity changes: industries whose R&D rose most are no safer than those where it fell; within industries and persons, rising R&D goes with slightly more large losses. ICT changes: a cross-industry link to fewer losses that vanishes within industry groups.

## Odd years 2001-2021 (2026-12-04)
- Odd-to-odd windows (one source) are less volatile than even windows (large losses 13.1% vs 15.9%), but the R&D gradient is the same: high vs low third losses -1.6 vs -2.2 points, gains -2.6 in both, transitory variance 35% vs 20% lower. Permanent variance similar across thirds.
- Pooling raises post-2000 two-year changes from 22,381 to 41,417; spec A loss coefficient -2.9 (0.79) vs -3.0 (0.92). 1967-2022 spec A -4.2 vs -4.7; B smaller, C near zero, E larger, as before.
- One-year moments: transitory variance about 40% lower in the high R&D third in both 1968-95 (0.038 vs 0.066) and 2001-21 (0.057 vs 0.089); permanent 30% lower before 1996 (0.038 vs 0.054), equal after 2000 (0.053 vs 0.056). ICT gradient present before 1996, gone after 2000.
- Caveat: every post-2000 one-year change crosses the two earnings sources, inflating transitory variance; compare thirds within an era, not levels across eras. 1997 and 1999 unavailable.

## Standard errors and overlapping windows (2026-12-04)
- `scripts/clustering.py` (about 25 seconds) reruns specs A, B, C, E with SEs clustered by person, origin BEA industry (78), industry-year, and two-way person+industry; all windows and even-year windows only. Output `output/se_clustering.csv`.
- Industry clustering raises cross-industry SEs about fourfold (R&D large losses, A: t -7.5 by person, -1.95 by industry; E -2.2; gains A -2.05; halving A -2.4). Two-way equals industry; industry-year is close to person. Spec E growth effect stays significant (t 3.3). Tercile bootstrap intervals (resampling men) are too narrow in the same way.
- Even-year windows only (non-overlapping; 42,262 vs 60,464 windows): same coefficients, person SEs about 5% larger.
- Report: new section "How precise are these estimates?", floating R&D/ICT switch.
- 2026-12-04, Richard's choice: all regressions now use two-way clustering by person and origin industry (`tech_risk.ols_cluster` / `cluster_vcov` with `tech_risk.clusters(D)`), and all tercile bootstraps use a two-way pigeonhole Poisson bootstrap (person x industry weights; government/households resample men only). Carroll-Samwick SEs still resample men. Headline cross-industry effects now sit at t about 2 (e.g. R&D large losses A -4.7, t -1.95; E -5.5, t -2.2; halving A t -2.4).
- 20-log-point thresholds added (loss20, gain20): same absolute gap as at 30 (losses 18.3 vs 20.9%, gains 18.3 vs 22.4%), so the relative gap grows with the threshold; spec A -4.6 (t -1.8) for losses.
- 2026-12-04: R&D / sales (`rdgo`) is now a full third measure in every script and on the report switch (except intensity changes). It gives a cleaner, monotonic gradient (large losses 16.8/15.6/12.3%, transitory 0.113/0.078/0.063), survives B (t -3.1) and E (-7.3, t -2.9), and holds after 2000 with odd years (t -2.1); C still wrong-signed (+0.46, t 2.5). Report section "R&D measured by spending relative to sales".
- 2026-12-04: R&D / sales is now the **main measure** (chosen on conceptual grounds: current R&D effort relative to output, not dependent on how capital-heavy an industry is). The report opens on it, the headline figures and all section text use it, and the switch order is R&D/sales, R&D stock share, ICT. The R&D stock share (the original main measure) is the robustness check, in the section "The original measure: R&D share of capital". Spec J now also runs R&D/sales + ICT (`regressions.csv`: measure `rdgo` term `rank`; ICT term `rank_with_rdgo`). Intensity changes remain stock share / ICT only.
- 2026-12-04: checks from the macro practitioner review (report sections after "Intensity changes"):
  - `macro_checks.py` (set `UNRATE_CSV` to FRED UNRATE monthly csv): cyclicality (rank x change in unemployment over the window; tails in rising-unemployment windows) -> `cyc_*.csv`; confounders (manufacturing, union density, leave-one-out industry wage premium) -> `conf_*.csv`; one-year growth moments 1968-95 -> `oneyear_moments.csv`. Findings: the large-loss gap does not move with the cycle (interaction +0.17, t 0.6); left skew rises in downturns in every third; R&D/sales large-loss effect survives all three confounders (-5.2, t -2.05; within manufacturing -7.5), the stock share's mostly does not.
  - `union_density.py UNION_DIR`: union membership density by BEA industry and year 1983-2024 from unionstats.com industry files (Hirsch, Macpherson and Even; cite) -> `union_density_bea.csv`. Raw xlsx not committed.
  - `shiftshare.py`: within/between decomposition of the rise in risk, 1967-85 to later periods, fixed R&D/sales thirds and 75 industries -> `shiftshare*.csv`. Between = about a quarter (thirds) or a tenth (industries) of the rise in large losses, under a tenth for volatility and halving.
  - `welfare.py`: life-cycle consumption-savings model (EGM) giving consumption-equivalent costs of each third's variances -> `welfare.csv`; `build_report.py` writes `model_ready.csv` (variances, skewness, kurtosis, tails, welfare by third). Also `welfare_household.csv`: the same model on the project household process (dataset baseline 1969-2022, CS) scaled by each third's variance relative to the private-third mean.
  - `intensity_changes.py`: four-year changes (t-2 to t+2) in R&D/sales and software investment/sales (BEA, % of gross output) with BEA-industry and year dummies -> `ic_*.csv`: rises vs falls, before/from 1990, timing of two-year changes, groups, event study of the 20 largest surges, scale, and a sales-growth check (`SALES_ONLY=1` runs only that). Findings: a 1-point rise in R&D/sales goes with +1.2 points of large losses (t 2.6), falls with nothing; about half remains with sales growth held fixed (t 1.5); software/sales from 1990 +1.4 (t 2.7, unchanged with sales fixed); effects concentrated in non-college men, bottom earners and industry switchers.
  - `change_terciles.py`: tercile tables by the four-year change in R&D/sales and software/sales (raw, within level third, within industry) -> `ic_terciles.csv`. Raw change terciles re-sort industries by level; within level or industry the thirds differ by under a point in large losses (effect too small for thirds; see report).
