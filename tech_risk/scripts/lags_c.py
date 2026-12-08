"""Spec C (within-BEA-industry) with the intensity measured at different times relative to the earnings window.

Richard, 2026-12-03: is the within-industry result (spec C in tech_risk.py: no effect of an industry's own intensity
changes) just a timing issue? Here the outcome is unchanged (growth from t to t+2, origin industry = job at the
interview of t-1, the row of earnings year t-2), and the origin industry's intensity is taken at year
  t+2 (end of the window), t (start), t-2 (baseline, as in the report), t-5, t-10, t-15,
and, separately, the change in intensity over the 5 and 10 years up to t-2 (level(t-2) - level(t-7), level(t-2) -
level(t-12)). Each regression has BEA-industry, year, 5-year age band and education dummies, clustered by person.

Levels are standardized with the baseline level's mean and SD over private worker-years (as spec C), so every lag is
per one SD of the same scale; changes are per one SD of the change. The sample is held fixed across timings: R&D and
ICT stock shares exist from 1947 (psid/tech/bea_tech_intensity.csv), so all rows qualify; R&D / gross output starts in 1963, so its runs use windows
starting 1980 or later (t-15 >= 1965).

Usage: python3 -I tech_risk/scripts/lags_c.py [PANEL_CSV]   -> tech_risk/output/regressions_c_lags.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tech_risk as tr  # noqa: E402

TIMINGS = [("lead2", 2), ("lag0", 0), ("lag2", -2), ("lag5", -5), ("lag10", -10), ("lag15", -15)]
CHANGES = [("chg5", -2, -7), ("chg10", -2, -12)]
OUTCOMES = {"loss30": 100, "drop_half": 100, "sq": 1, "g_ann": 1}


def main():
    W, _ = tr.load(1)
    W = tr.residualize(W)
    W = tr.add_bins(W)
    G = tr.growth_panel(W)
    H = G[G["bin_rd_m2"].isin(tr.BINS)].copy()
    H["g_ann"] = H["g"] / 2 * 100
    # the full 1947-2025 BEA file (same values as tech_intensity_bea.csv, which is cut to 1967-2022), so lags reach
    # back before 1967
    T = pd.read_csv(os.path.join(os.path.dirname(tr.TECH), "bea_tech_intensity.csv"), usecols=["bea_code", "year"] + list(tr.MEASURES.values()))
    T = tr.add_mix(T, list(tr.MEASURES.values())).set_index(["bea_code", "year"])
    rows = []
    for m, var in tr.MEASURES.items():
        lv = T[var]
        get = lambda k: pd.Series(list(zip(H["bea_code_m2"], H["t"] + k)), index=H.index).map(lv)
        X = {name: get(k) for name, k in TIMINGS}
        for name, a, b in CHANGES:
            X[name] = get(a) - get(b)
        ok = pd.concat(X, axis=1).notna().all(axis=1) & H["bea_code_m2"].notna()
        if m in ("rdgo", "swgo"):
            ok &= H["t"] >= 1980
        D = H[ok]
        base = W[W["ok"] & ~W["gov"]][var]
        mu, sd = base.mean(), base.std()
        ctrl = pd.concat([tr.dummies(D["t"], "yr"), tr.dummies(D["age_band"], "age"), tr.dummies(D["educ4_m2"], "ed"),
                          tr.dummies(D["bea_code_m2"], "bea")], axis=1).to_numpy()
        for oc, sc in OUTCOMES.items():
            y = D[oc].to_numpy(float) * sc
            for name in [n for n, _ in TIMINGS] + [n for n, _, _ in CHANGES]:
                x = X[name][ok].to_numpy(float)
                s = sd if name.startswith(("lag", "lead")) else np.nanstd(x)
                z = (x - (mu if name.startswith(("lag", "lead")) else 0)) / s
                # within-industry SD of the regressor (the variation spec C uses), in units of the regressor
                wsd = pd.Series(x).groupby(D["bea_code_m2"].to_numpy()).transform(lambda v: v - v.mean()).std()
                b, se, n, ng = tr.ols_cluster(y, np.column_stack([np.ones(len(D)), z, ctrl]), tr.clusters(D))
                rows.append(dict(measure=m, outcome=oc, timing=name, coef=b[1], se=se[1], n_obs=n, n_persons=ng,
                                 mean_y=np.nanmean(y), scale_sd=s, within_sd=wsd, first_t=int(D["t"].min())))
        print(f"  {m} done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(tr.OUT, "regressions_c_lags.csv"), index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
