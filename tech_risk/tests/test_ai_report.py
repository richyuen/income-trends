"""Checks that need no restricted microdata (review 2026-12-09). Run: python3 -m pytest tech_risk/tests -q
(or python3 tech_risk/tests/test_ai_report.py). Synthetic data only; the PSID is never read."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
sys.path.insert(0, SCRIPTS)
ROOT = os.path.dirname(os.path.dirname(HERE))


def test_band_convention():
    import ai_changes as A
    dx = np.array([-0.2, -0.1, -0.05, -0.03, 0.0, 0.03, 0.05, 0.1, 0.29, 0.3, 0.5])
    member = np.vstack([A.inband(dx, lo, hi) for lo, hi, _ in A.BANDS])
    assert (member.sum(axis=0) == 1).all(), "every change in exactly one band"
    big = A.inband(dx, *[(lo, hi) for lo, hi, nm in A.BANDS if nm == "rise30"][0])
    assert (big == (dx >= A.BIG)).all(), "large-rise band = 0.3 or more"


def test_rif_reference_sample():
    import ai_changes as A
    rng = np.random.default_rng(0)
    g = np.r_[rng.normal(0, 0.3, 5000), rng.normal(0, 0.6, 5000)]
    ref = np.r_[np.zeros(5000, bool), np.ones(5000, bool)]
    r, q, f = A.rif_ref(g, 0.1, ref)
    assert abs(q - np.quantile(g[ref], 0.1)) < 1e-12
    assert abs(r[ref].mean() - q) < 0.02, "RIF averages to the quantile on the reference sample"


def test_mixture_recovers_parameters():
    import ai_review2 as R2
    rng = np.random.default_rng(1)
    F0 = {2: np.sort(rng.normal(0, 40, 200000))}
    pi, d = 0.05, 50.0
    cdf = lambda v: np.searchsorted(F0[2], v, side="right") / len(F0[2])
    mom = {(2, c): pi * (cdf(-c + d) - cdf(-c)) * 100 for c in (20, 30, 50, 70, 100)}
    mom[(2, "mean")] = -pi * d
    se = {k: 0.1 for k in mom}
    th, ses, chi, df, _ = R2._fit_mix(F0, mom, se, [20, 30, 50, 70, 100], [2])
    assert abs(th[0] - pi) < 0.005 and abs(th[1] - d) < 3


def test_jump_factor_and_retirement():
    import ai_jump as J
    nW = J.AR - J.A0
    lam = np.zeros(nW)
    lam[-2] = 1.0                      # a sure jump at 63: still under way at retirement
    f = J.jump_factor(lam, (50, 30, 20, 20), n=2000)
    assert abs(f[-1] - np.exp(-0.2)) < 1e-9, "lasting part of a jump under way at 64 enters the pension"
    lam = np.zeros(nW)
    f = J.jump_factor(lam, (50, 30, 20, 20), n=1000)
    assert np.allclose(f, 1.0)


def test_jump_moments_zero_without_jumps():
    import ai_jump as J
    t, p = J.jump_log_moments(np.zeros(J.AR - J.A0), (50, 30, 20, 20), n=1000)
    assert abs(t) < 1e-12 and abs(p) < 1e-12


def test_multi_type_solver_matches_jump():
    """ai_gauss.solve_multi with one jump type reproduces ai_jump.solve (coarse stock grid for speed)."""
    import ai_jump as J
    import ai_gauss as G
    keep = J.ALPHAS
    J.ALPHAS = np.round(np.arange(0, 1 + 1e-9, 0.25), 4)
    try:
        lam = np.zeros(J.AR - J.A0)
        lam[15] = 0.05
        d = (50, 20, 5, 5)
        _, W1 = J.solve(5, 0.015, 0.09, lam, d)
        _, W2 = G.solve_multi(5, 0.015, 0.09, lam, [d], [1.0])
        assert np.allclose(W1[0], W2[0])
    finally:
        J.ALPHAS = keep


def test_welfare_cost_does_not_depend_on_asset_grid():
    """The endogenous-grid solver gives the same welfare cost on a coarse and a much wider, finer cash grid."""
    import ai_jump as J
    keep = (J.ALPHAS, J.XG, J.AG)
    J.ALPHAS = np.round(np.arange(0, 1 + 1e-9, 0.25), 4)
    nW, T = J.AR - J.A0, J.AD - J.A0
    lam = np.zeros(nW)
    lam[15] = 0.05
    costs = []
    try:
        for lo, top, n in ((1e-3, 80, 120), (1e-4, 800, 220)):
            J.XG = np.concatenate([[1e-6], np.geomspace(lo, top, n)])
            J.AG = np.concatenate([[0.0], np.geomspace(lo, top, n - 10)])
            v0 = J.value25(J.solve(10, 0.015, 0.09, np.zeros(nW), (0, 0, 0, 0))[1], 0.09, 10)
            v1 = J.value25(J.solve(10, 0.015, 0.09, lam, (50, 30, 25, 25))[1], 0.09, 10)
            costs.append((1 - (v1 / v0) ** (1 / (1 - 10))) * 100)
    finally:
        J.ALPHAS, J.XG, J.AG = keep
    assert abs(costs[0] - costs[1]) < 0.02 * max(abs(costs[1]), 0.05), costs


def test_scenario_json_fields():
    J = json.load(open(os.path.join(ROOT, "dataset", "tech_jump_scenario.json")))
    for k in ("extra_jump_probability_per_large_rise", "comparison_baseline", "target_population", "earnings_horizon",
              "alternative_probabilities", "intended_use", "depth_identification", "scenario_grid", "source_commit",
              "low_case", "household_income_depth_log_points"):
        assert k in J, k
    sch = json.load(open(os.path.join(ROOT, "dataset", "tech_jump_scenario.schema.json")))
    for k in sch["required"]:
        assert k in J, k
    assert 0 <= J["extra_jump_probability_per_large_rise"] <= 0.2
    try:
        import jsonschema
    except ImportError:
        jsonschema = None
    if jsonschema is not None:
        jsonschema.validate(J, sch)
    C = J["cgm_equivalent"]                           # checked without jsonschema too
    for grp in ("average_exposure", "high_exposure_career"):
        for path, v in C[grp].items():
            m = v["age_specific_means"]
            assert len(m["permanent_log_drift"]) == len(m["transitory_log_mean"]) == 39, (grp, path)
            assert "transitory_mean_drop_pct" not in v and "welfare_scale_factor" in v, (grp, path)


def test_cgm_json_matches_estimates():
    """The exported CGM block agrees with output/ai_est_cgmeq.csv and its age-specific means sum to the summaries."""
    import pandas as pd
    J = json.load(open(os.path.join(ROOT, "dataset", "tech_jump_scenario.json")))["cgm_equivalent"]
    E = pd.read_csv(os.path.join(ROOT, "tech_risk", "output", "ai_est_cgmeq.csv")).set_index("key")["coef"]
    lab = {"rec": "regained_after_six_years", "last": "psid_path_lasting", "ord": "ordinary_loss_path"}
    for kind, grp in (("avg", "average_exposure"), ("high", "high_exposure_career")):
        for nm, path in lab.items():
            v = J[grp][path]
            assert abs(v["extra_transitory_variance_per_year"] - E[f"cgmeq.{kind}.{nm}.dvt"]) < 1e-6
            assert abs(v["welfare_scale_factor"]["risk_aversion_5"] - E[f"cgmeq.g5.{kind}.{nm}.scale"]) < 0.006
            cum = -sum(v["age_specific_means"]["permanent_log_drift"]) * 100
            assert abs(cum - v["cumulative_permanent_drop_by_64_log_points"]) < 2e-3, (grp, path, cum)
    for nm, path in lab.items():
        assert abs(J["one_rise"][path]["welfare_scale_factor"]["risk_aversion_10"] - E[f"cgmeq.g10.once.{nm}.scale"]) < 0.006


if __name__ == "__main__":
    for nm, fn in list(globals().items()):
        if nm.startswith("test_"):
            fn()
            print("ok", nm)
