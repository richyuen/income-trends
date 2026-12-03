# Technology intensity and earnings risk

Does working in a more technology-intensive industry change average earnings growth, earnings dispersion, downside risk and permanent/transitory shock variances? PSID worker panel (men aged 25-60, SRC sample, earnings at least $2,000 of 1992; women as a robustness run), 1967-2022, merged with the BEA-based intensity measures in `psid/tech/`.

- `scripts/tech_risk.py` estimates everything (about 1 minute; reads `/mnt/project-files/psid/worker_panel.csv`, writes aggregate tables only to `output/`). Method notes are in its docstring.
- Published report: https://claude.ai/artifact/EN1WVTjUEhpHxCGyw6WAkk
- `scripts/lags_c.py` reruns spec C with intensity at t+2, t, t-2, t-5, t-10, t-15 and 5/10-year changes (`output/regressions_c_lags.csv`, about 20 seconds). No timing shows lower risk with higher within-industry intensity.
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
